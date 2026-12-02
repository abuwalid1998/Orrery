"""Knowledge bases for retrieval-augmented generation (RAG).

Lifecycle (mirrors datasets → models):

    documents ──build──▶ version (immutable: chunks + embeddings + config) ──validate──▶ gate ──activate──▶ served
                                        └──publish──▶ vector store (builtin | Qdrant | pgvector)

* Builds run in a durable, leader-elected control-plane loop (status survives restarts).
* Every version is validated: extraction, duplicates, chunk sizes, PII, embedding health, index consistency and a
  self-retrieval test. PASS / PASS_WITH_WARNINGS / FAIL like the dataset gate; FAIL needs an audited override.
* Search modes: vector, keyword (BM25) and hybrid (reciprocal rank fusion).
* LLMs connect through the gateway as ``rag`` routes: retrieve → grounded prompt with numbered sources → any LLM route
  → answer + citations, with the route's guardrails, limits and usage tracking.
* Evaluations: retrieval (hit@k, MRR) and answers (correctness, faithfulness, citations, unanswerable handling,
  optional LLM judge) with quality gates.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import random
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .. import audit
from ..db import session_scope
from ..models import KBDocument, KBEvaluation, KBVersion, KnowledgeBase, LLMConnection, utcnow
from ..rag import chunking, extract
from ..rag.embeddings import make_embedder
from ..rag.index import LocalIndex, rrf, tokens
from ..rag.stores import STORE_TYPES, StoreError, make_store
from ..storage import get_store, sha256_bytes
from .notify import notify

log = logging.getLogger("orrery.knowledge")
EVAL_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="orrery-kb-eval")
PASS, WARN, FAIL = "PASS", "PASS_WITH_WARNINGS", "FAIL"
SEARCH_MODES = ("hybrid", "vector", "keyword")
DEFAULT_VALIDATION = {"min_self_retrieval": 0.8, "fail_self_retrieval": 0.5, "max_duplicate_chunk_share": 0.1,
                      "max_tiny_chunk_share": 0.25, "auto_activate": True}
RAG_SYSTEM = ("You are a helpful assistant that answers using ONLY the numbered sources below. "
              "Cite the sources you use as [1], [2]. If the sources do not contain the answer, say you don't know "
              "instead of guessing.")
NO_ANSWER = re.compile(r"\b(i\s+(do\s+not|don't|dont)\s+know|not\s+(?:in|found\s+in|covered\s+by|mentioned\s+in)\s+the\s+"
                       r"(?:sources|context|documents)|no\s+(?:relevant\s+)?information|cannot\s+find|can't\s+find|"
                       r"unable\s+to\s+(?:find|answer))\b", re.I)


class KnowledgeError(Exception):
    pass


# ------------------------------------------------------------------------------------------ configuration


def normalize_config(embedding: dict | None, chunk: dict | None, store: dict | None) -> tuple[dict, dict, dict]:
    e = {"provider": "builtin", **(embedding or {})}
    if e["provider"] == "builtin":
        e.setdefault("dims", 2048)
        if not 64 <= int(e["dims"]) <= 8192:
            raise KnowledgeError("builtin embedding dims must be between 64 and 8192")
    elif e["provider"] == "transformers":
        e.setdefault("model", "sentence-transformers/all-MiniLM-L6-v2")
    elif e["provider"] == "connection":
        if not e.get("connection"):
            raise KnowledgeError("embedding.connection must name an LLM connection that offers embeddings")
    else:
        raise KnowledgeError("embedding.provider must be builtin, transformers or connection")
    c = {**chunking.DEFAULTS, "redact_pii": False, **(chunk or {})}
    if c["strategy"] not in ("recursive", "markdown", "fixed"):
        raise KnowledgeError("chunking.strategy must be recursive, markdown or fixed")
    if not 50 <= int(c["chunk_size"]) <= 20000 or not 0 <= int(c["overlap"]) < int(c["chunk_size"]):
        raise KnowledgeError("chunking.chunk_size must be 50–20000 and overlap smaller than chunk_size")
    s = {"type": "builtin", **(store or {})}
    if s["type"] not in STORE_TYPES:
        raise KnowledgeError(f"store.type must be one of {list(STORE_TYPES)}")
    if s["type"] == "qdrant" and (not s.get("url") or not s.get("collection")):
        raise KnowledgeError("qdrant needs store.url and store.collection")
    if s["type"] == "pgvector" and not s.get("secret_ref"):
        raise KnowledgeError("pgvector needs store.secret_ref pointing at a secret holding the PostgreSQL DSN")
    if s.get("secret_ref") and not str(s["secret_ref"]).startswith("secret://"):
        raise KnowledgeError("store credentials must be stored as a secret and referenced as secret://<name>")
    return e, c, s


def _secret(db: Session, ref: str | None, project_id: str | None) -> str | None:
    from ..secrets_store import resolve_secret

    try:
        return resolve_secret(db, ref, project_id)
    except (KeyError, ValueError) as e:
        raise KnowledgeError(str(e)) from e


def embedder_for(db: Session, kb_project: str, cfg: dict[str, Any]):
    """Read what the embedder needs from the database; returns a factory to call *after* the transaction ends
    (loading embedding libraries/models can take seconds and must not hold the write lock)."""
    fn = None
    if cfg.get("provider") == "connection":
        from ..llm_gateway import GatewayError, _openai_style

        conn = db.execute(select(LLMConnection).where(LLMConnection.name == cfg["connection"])).scalar_one_or_none()
        if conn is None:
            raise KnowledgeError(f"no LLM connection named '{cfg['connection']}' for embeddings")
        if conn.provider not in ("openai", "azure_openai", "openai_compatible"):
            raise KnowledgeError(f"connection '{conn.name}' ({conn.provider}) does not offer an embeddings API")
        key = _secret(db, conn.secret_ref, conn.project_id)
        snapshot = LLMConnection(name=conn.name, provider=conn.provider, model=cfg.get("model") or conn.model,
                                 base_url=conn.base_url, api_version=conn.api_version, defaults=dict(conn.defaults or {}))

        def fn(texts: list[str]) -> list[list[float]]:
            try:
                data = _openai_style(snapshot, key, {"input": texts}, path="embeddings")
            except GatewayError as e:
                raise KnowledgeError(f"embeddings via '{snapshot.name}' failed: {e.message}") from e
            return [d["embedding"] for d in sorted(data.get("data", []), key=lambda d: d.get("index", 0))]
    def factory():
        try:
            return make_embedder(cfg, fn)
        except ImportError as e:
            raise KnowledgeError(f"embedding provider '{cfg.get('provider')}' needs extra libraries: pip install "
                                 f"\"orrery[llm]\" ({e})") from e
    return factory


# ------------------------------------------------------------------------------------------ documents


def _doc_key(kb: KnowledgeBase, digest: str, name: str) -> str:
    ext = PurePath(name).suffix.lower() or ".txt"
    return f"knowledge/{kb.project_id}/{kb.id}/docs/{digest.replace(':', '-')}{ext}"


def add_document(db: Session, actor: audit.Actor, kb: KnowledgeBase, name: str, data: bytes, *, source: str = "upload",
                 meta: dict[str, Any] | None = None) -> KBDocument:
    name = PurePath(name).name or "document.txt"
    ext = PurePath(name).suffix.lower()
    if ext not in extract.SUPPORTED:
        raise KnowledgeError(f"'{name}': unsupported type; supported: {', '.join(sorted(extract.SUPPORTED))}")
    if len(data) > 100 * 1024 * 1024:
        raise KnowledgeError(f"'{name}' exceeds the 100 MB per-document limit")
    digest = sha256_bytes(data)
    dup = db.execute(select(KBDocument).where(KBDocument.kb_id == kb.id, KBDocument.digest == digest,
                                              KBDocument.status != "removed")).scalars().first()
    uri = dup.uri if dup else get_store().put_bytes(_doc_key(kb, digest, name), data, overwrite=True)
    doc = KBDocument(kb_id=kb.id, name=name, source=source, uri=uri, digest=digest, size_bytes=len(data),
                     mime=ext.lstrip("."), meta=meta or {}, created_by=actor.id,
                     status="duplicate" if dup else "pending", error=f"identical to '{dup.name}'" if dup else None)
    db.add(doc)
    db.flush()
    return doc


def add_from_dataset(db: Session, actor: audit.Actor, kb: KnowledgeBase, dataset, text_column: str,
                     title_column: str | None = None, metadata_columns: list[str] | None = None,
                     limit: int = 50_000) -> list[KBDocument]:
    from .data import load_frame

    df = load_frame(dataset)
    if text_column not in df.columns:
        raise KnowledgeError(f"column '{text_column}' is not in dataset {dataset.name}")
    for c in [title_column, *(metadata_columns or [])]:
        if c and c not in df.columns:
            raise KnowledgeError(f"column '{c}' is not in dataset {dataset.name}")
    docs = []
    for i, row in enumerate(df.head(limit).to_dict(orient="records")):
        text = row.get(text_column)
        if not isinstance(text, str) or not text.strip():
            continue
        title = str(row.get(title_column)) if title_column and row.get(title_column) is not None else f"{dataset.name}#{i}"
        meta = {c: (None if pd.isna(row.get(c)) else row.get(c)) for c in (metadata_columns or [])}
        meta |= {"dataset": f"{dataset.name}:v{dataset.version}", "row": i}
        name = re.sub(r"[^\w.\- ]", "_", title)[:180] + ".txt"
        docs.append(add_document(db, actor, kb, name, text.encode(), source="dataset", meta=json.loads(json.dumps(meta, default=str))))
    if not docs:
        raise KnowledgeError(f"no non-empty text found in column '{text_column}'")
    return docs


# ------------------------------------------------------------------------------------------ build


def start_build(db: Session, actor: audit.Actor, kb: KnowledgeBase) -> KBVersion:
    docs = db.execute(select(KBDocument).where(KBDocument.kb_id == kb.id, KBDocument.status.in_(["pending", "indexed", "failed"]))
                      ).scalars().all()
    if not docs:
        raise KnowledgeError("add at least one document before building the knowledge base")
    busy = db.execute(select(KBVersion).where(KBVersion.kb_id == kb.id, KBVersion.status.in_(["queued", "building"]))
                      ).scalars().first()
    if busy:
        raise KnowledgeError(f"version {busy.version} is still {busy.status}")
    n = int(db.execute(select(func.max(KBVersion.version)).where(KBVersion.kb_id == kb.id)).scalar() or 0) + 1
    v = KBVersion(kb_id=kb.id, version=n, status="queued", document_ids=[d.id for d in docs], created_by=actor.id,
                  config={"embedding": kb.embedding, "chunking": kb.chunking, "store": kb.store,
                          "validation": {**DEFAULT_VALIDATION, **(kb.validation or {})}})
    db.add(v)
    db.flush()
    audit.record(db, actor, "knowledge_base.build_started", "knowledge_base", kb.id, project_id=kb.project_id,
                 details={"version": n, "documents": len(docs), "embedding": kb.embedding, "store": kb.store.get("type")})
    return v


def _progress(vid: str, **p) -> None:
    with session_scope() as db:
        v = db.get(KBVersion, vid)
        if v is not None:
            v.progress = {**(v.progress or {}), **p, "ts": time.time()}


def _log(vid: str, text: str) -> None:
    with session_scope() as db:
        v = db.get(KBVersion, vid)
        if v is not None:
            v.logs = ((v.logs or "") + text.rstrip("\n") + "\n")[-200_000:]


def builder_tick(db: Session) -> None:
    """Leader-elected loop: requeue stalled builds, then build the oldest queued version."""
    now = time.time()
    for v in db.execute(select(KBVersion).where(KBVersion.status == "building")).scalars():
        if now - float((v.progress or {}).get("ts", 0)) > 900:
            v.status, v.logs = "queued", (v.logs or "") + "build stalled (no progress for 15 min) — re-queued\n"
    v = db.execute(select(KBVersion).where(KBVersion.status == "queued").order_by(KBVersion.created_at).limit(1)
                   .with_for_update(skip_locked=True)).scalars().first()
    if v is None:
        return
    v.status, v.started_at, v.progress = "building", utcnow(), {"stage": "starting", "ts": now}
    vid = v.id
    db.commit()  # release the database before the long-running work
    try:
        build(vid)
    except Exception as e:  # noqa: BLE001
        log.exception("knowledge base build %s failed", vid)
        with session_scope() as s:
            ver = s.get(KBVersion, vid)
            ver.status, ver.error, ver.finished_at = "failed", f"{type(e).__name__}: {e}", utcnow()
            ver.logs = (ver.logs or "") + f"ERROR: {e}\n"
            kb = s.get(KnowledgeBase, ver.kb_id)
            notify(s, kb.project_id, "knowledge_base.build_failed", f"Knowledge base {kb.name} v{ver.version} failed",
                   str(e)[:500], severity="warning", link=f"/knowledge/{kb.id}")


def build(vid: str) -> None:
    t0 = time.time()
    with session_scope() as db:
        v = db.get(KBVersion, vid)
        kb = db.get(KnowledgeBase, v.kb_id)
        cfg = v.config
        docs = [(d.id, d.name, d.uri, d.meta or {}) for d in
                db.execute(select(KBDocument).where(KBDocument.id.in_(v.document_ids))).scalars()]
        make_emb = embedder_for(db, kb.project_id, cfg["embedding"])
        store_secret = _secret(db, cfg["store"].get("secret_ref"), kb.project_id)
        kb_id, project_id, version = kb.id, kb.project_id, v.version
    _log(vid, f"building v{version}: {len(docs)} documents · embedding={cfg['embedding'].get('provider')}"
              f"{':' + str(cfg['embedding'].get('model') or cfg['embedding'].get('connection') or '') if cfg['embedding'].get('provider') != 'builtin' else ''}"
              f" · chunking={cfg['chunking']['strategy']}/{cfg['chunking']['chunk_size']} · store={cfg['store']['type']}")
    embedder = make_emb()
    from ..llm_gateway import redact

    rows: list[dict[str, Any]] = []
    doc_results: dict[str, dict[str, Any]] = {}
    for i, (doc_id, name, uri, meta) in enumerate(docs):
        try:
            ex = extract.extract(name, get_store().read_bytes(uri))
            pieces = chunking.chunk_text(ex.text, cfg["chunking"], pages=ex.pages or None)
            redactions = 0
            for c in pieces:
                text = c.text
                if cfg["chunking"].get("redact_pii"):
                    text, n = redact(text)
                    redactions += n
                rows.append({"chunk_id": f"{doc_id}:{c.index}", "doc_id": doc_id, "doc_name": name, "chunk_index": c.index,
                             "text": text, "section": c.section, "page": c.page, "chars": len(text),
                             "meta": json.dumps({**meta, **ex.meta}, default=str)})
            doc_results[doc_id] = {"status": "indexed" if pieces else "failed", "chunks": len(pieces), "chars": len(ex.text),
                                   "error": None if pieces else "no text extracted", "redactions": redactions,
                                   "garbled": _garbled(ex.text)}
        except Exception as e:  # noqa: BLE001
            doc_results[doc_id] = {"status": "failed", "chunks": 0, "chars": 0, "error": f"{type(e).__name__}: {e}"}
            _log(vid, f"  ✕ {name}: {e}")
        if i % 10 == 0 or i == len(docs) - 1:
            _progress(vid, stage="extract", done=i + 1, total=len(docs))
    from ..rag.injection import scan

    quarantined: list[dict[str, Any]] = []
    for r in rows:
        v = scan(r["text"])
        if v.flagged:
            r["injection"] = v.findings
            quarantined.append({"doc_name": r["doc_name"], "chunk_id": r["chunk_id"], "score": v.score, "findings": v.findings,
                                "excerpt": r["text"][:200]})
    if cfg["chunking"].get("quarantine_injection") and quarantined:
        rows = [r for r in rows if "injection" not in r]
        _log(vid, f"quarantined {len(quarantined)} chunk(s) that look like prompt injection")
    for r in rows:
        r.pop("injection", None)
    chunks = pd.DataFrame(rows, columns=["chunk_id", "doc_id", "doc_name", "chunk_index", "text", "section", "page",
                                         "chars", "meta"])
    _log(vid, f"extracted {sum(1 for r in doc_results.values() if r['status'] == 'indexed')}/{len(docs)} documents → "
              f"{len(chunks)} chunks")
    vectors = np.zeros((0, 0), dtype=np.float32)
    texts = chunks["text"].tolist()
    if texts:
        parts = []
        for i in range(0, len(texts), 128):
            parts.append(embedder.embed_documents(texts[i:i + 128]))
            _progress(vid, stage="embed", done=min(i + 128, len(texts)), total=len(texts))
        vectors = np.vstack(parts).astype(np.float32)
    _log(vid, f"embedded {len(texts)} chunks → {vectors.shape[1] if vectors.size else 0}-d vectors")
    # immutable artifact
    store = get_store()
    buf_c, buf_v = io.BytesIO(), io.BytesIO()
    chunks.to_parquet(buf_c, index=False)
    np.save(buf_v, vectors)
    prefix = f"knowledge/{project_id}/{kb_id}/v{version}"
    chunks_uri = store.put_bytes(f"{prefix}/chunks.parquet", buf_c.getvalue(), overwrite=True)
    vectors_uri = store.put_bytes(f"{prefix}/vectors.npy", buf_v.getvalue(), overwrite=True)
    digest = "sha256:" + hashlib.sha256(buf_c.getvalue() + buf_v.getvalue()).hexdigest()
    key = f"{kb_id}:v{version}"
    _INDEX_CACHE[key] = LocalIndex(chunks=chunks, vectors=vectors)
    _progress(vid, stage="publish")
    vs = make_store(cfg["store"], store_secret, lambda k: load_index_by_key(k))
    payloads = json.loads(chunks.drop(columns=["meta"]).to_json(orient="records")) if len(chunks) else []
    published = vs.publish(key, chunks["chunk_id"].tolist(), vectors, payloads) if len(chunks) else 0
    _log(vid, f"published {published} vectors to {cfg['store']['type']}")
    _progress(vid, stage="validate")
    stats = _stats(chunks, vectors, doc_results, cfg)
    stats["injection"] = {"flagged": len(quarantined), "quarantined": bool(cfg["chunking"].get("quarantine_injection")),
                          "chunks": quarantined[:50]}
    stats |= {"chunks_uri": chunks_uri, "vectors_uri": vectors_uri, "store_count": vs.count(key) if len(chunks) else 0,
              "duration_s": round(time.time() - t0, 2)}
    validation = validate(cfg, chunks, vectors, stats, lambda q, k: _search_index(key, cfg, vs, embedder, q, k, "hybrid"))
    with session_scope() as db:
        v = db.get(KBVersion, vid)
        kb = db.get(KnowledgeBase, kb_id)
        for d in db.execute(select(KBDocument).where(KBDocument.id.in_(list(doc_results)))).scalars():
            r = doc_results[d.id]
            d.status, d.chunks, d.chars, d.error = r["status"], r["chunks"], r["chars"], r["error"]
        v.status, v.finished_at, v.digest, v.artifact_uri = "ready", utcnow(), digest, chunks_uri
        v.stats, v.validation, v.validation_status = stats, validation, validation["status"]
        v.progress = {"stage": "done", "ts": time.time()}
        v.logs = (v.logs or "") + f"validation: {validation['status']} — {validation['summary']}\n"
        activated = False
        if validation["status"] != FAIL and cfg["validation"].get("auto_activate", True):
            kb.active_version, activated = version, True
        kb.updated_at = utcnow()
        audit.record(db, audit.SYSTEM, "knowledge_base.built", "knowledge_base", kb.id, project_id=project_id,
                     details={"version": version, "digest": digest, "chunks": len(chunks), "validation": validation["status"],
                              "activated": activated})
        notify(db, project_id, "knowledge_base.built", f"Knowledge base {kb.name} v{version}: {validation['status']}",
               f"{len(chunks)} chunks from {stats['documents_indexed']} documents. {validation['summary']}"
               + (" Activated." if activated else ""), severity="info" if validation["status"] != FAIL else "warning",
               link=f"/knowledge/{kb.id}")


def _garbled(text: str) -> float:
    if not text:
        return 0.0
    bad = sum(1 for ch in text if (ord(ch) < 32 and ch not in "\n\t\r") or ch == "�")
    return bad / len(text)


def _stats(chunks: pd.DataFrame, vectors: np.ndarray, docs: dict[str, dict[str, Any]], cfg: dict) -> dict[str, Any]:
    sizes = chunks["chars"].to_numpy() if len(chunks) else np.zeros(0)
    norm_texts = chunks["text"].str.lower().str.replace(r"\s+", " ", regex=True) if len(chunks) else pd.Series(dtype=str)
    return {
        "documents": len(docs), "documents_indexed": sum(1 for d in docs.values() if d["status"] == "indexed"),
        "documents_failed": sum(1 for d in docs.values() if d["status"] == "failed"),
        "failed": [{"doc_id": k, "error": v["error"]} for k, v in docs.items() if v["status"] == "failed"][:50],
        "chunks": int(len(chunks)), "dims": int(vectors.shape[1]) if vectors.size else 0,
        "chars_total": int(sizes.sum()) if len(sizes) else 0,
        "chunk_chars": {q: int(np.percentile(sizes, p)) for q, p in (("p5", 5), ("p50", 50), ("p95", 95))} if len(sizes) else {},
        "duplicate_chunks": int(norm_texts.duplicated().sum()) if len(chunks) else 0,
        "redactions": sum(d.get("redactions", 0) for d in docs.values()),
        "garbled_documents": sum(1 for d in docs.values() if d.get("garbled", 0) > 0.02),
        "short_documents": sum(1 for d in docs.values() if d["status"] == "indexed" and d["chars"] < 100),
    }


def _check(cid: str, title: str, status: str, detail: str, remediation: str | None = None, **data) -> dict[str, Any]:
    return {"id": cid, "title": title, "status": status, "detail": detail, "remediation": remediation, **({"data": data} if data else {})}


def validate(cfg: dict, chunks: pd.DataFrame, vectors: np.ndarray, stats: dict, search) -> dict[str, Any]:
    from ..llm_gateway import PII

    th = cfg["validation"]
    checks: list[dict[str, Any]] = []
    n_docs, ok_docs = stats["documents"], stats["documents_indexed"]
    if ok_docs == 0:
        checks.append(_check("extraction", "documents extracted", "fail", f"none of {n_docs} documents produced text",
                             "check the file types and that PDFs contain text (scanned PDFs need OCR)"))
    elif stats["documents_failed"]:
        checks.append(_check("extraction", "documents extracted", "warn",
                             f"{stats['documents_failed']} of {n_docs} documents failed: "
                             + "; ".join(str(f['error'])[:80] for f in stats["failed"][:3]),
                             "fix or remove the failing documents, then rebuild"))
    else:
        checks.append(_check("extraction", "documents extracted", "pass", f"all {n_docs} documents produced text"))
    if stats["garbled_documents"]:
        checks.append(_check("encoding", "text quality", "warn", f"{stats['garbled_documents']} document(s) contain "
                             "control characters or replacement glyphs (bad encoding or broken PDF text layer)",
                             "re-export the documents as UTF-8 text or a text-based PDF"))
    if stats["short_documents"]:
        checks.append(_check("short_docs", "very short documents", "warn",
                             f"{stats['short_documents']} document(s) have under 100 characters of text",
                             "check that extraction captured the content"))
    n = stats["chunks"]
    if n:
        dup = stats["duplicate_chunks"] / n
        checks.append(_check("duplicates", "duplicate chunks", "warn" if dup > th["max_duplicate_chunk_share"] else "pass",
                             f"{stats['duplicate_chunks']} of {n} chunks are exact duplicates ({dup:.0%})",
                             "remove repeated boilerplate (headers, footers, disclaimers) or duplicate files"
                             if dup > th["max_duplicate_chunk_share"] else None))
        tiny = float((chunks["chars"] < max(50, int(cfg["chunking"]["chunk_size"]) * 0.2)).mean())
        checks.append(_check("chunk_size", "chunk sizes", "warn" if tiny > th["max_tiny_chunk_share"] else "pass",
                             f"median {stats['chunk_chars'].get('p50')} chars (p5 {stats['chunk_chars'].get('p5')}, "
                             f"p95 {stats['chunk_chars'].get('p95')}); {tiny:.0%} are very small",
                             "use the markdown strategy or a smaller chunk_size for list-like content" if tiny > th["max_tiny_chunk_share"] else None))
        max_chars = cfg["embedding"].get("max_length", 512) * 4 if cfg["embedding"].get("provider") == "transformers" else None
        if max_chars and stats["chunk_chars"].get("p95", 0) > max_chars:
            checks.append(_check("truncation", "embedding truncation", "warn",
                                 f"many chunks exceed the embedding model's ~{max_chars} character window and will be truncated",
                                 "lower chunking.chunk_size"))
        inj = stats.get("injection") or {}
        if inj.get("flagged"):
            docs_ = sorted({c["doc_name"] for c in inj.get("chunks", [])})
            checks.append(_check("prompt_injection", "prompt injection", "pass" if inj.get("quarantined") else "warn",
                                 f"{inj['flagged']} chunk(s) contain text that tries to instruct the model "
                                 f"({', '.join(docs_[:4])}{'…' if len(docs_) > 4 else ''})"
                                 + (" — quarantined, not indexed" if inj.get("quarantined") else ""),
                                 None if inj.get("quarantined") else "review these documents; enable chunking.quarantine_injection to "
                                 "keep such passages out of the index (RAG routes also strip them at answer time by default)",
                                 chunks=inj.get("chunks", [])[:10]))
        else:
            checks.append(_check("prompt_injection", "prompt injection", "pass", "no passages look like instructions to the model"))
        pii = int(sum(1 for t in chunks["text"] if any(p.search(t) for p in PII.values())))
        checks.append(_check("pii", "personal data", "warn" if pii else "pass",
                             f"{pii} chunk(s) contain e-mails, phone, card or IBAN numbers" if pii else "no personal data patterns found",
                             "enable chunking.redact_pii, or make sure only authorised users can query this knowledge base" if pii else None))
        bad = int(np.isnan(vectors).any(axis=1).sum()) if vectors.size else 0
        zero = int((np.abs(vectors).sum(axis=1) == 0).sum()) if vectors.size else 0
        checks.append(_check("embeddings", "embedding health", "fail" if bad else ("warn" if zero else "pass"),
                             f"{vectors.shape[1]}-d; {bad} NaN and {zero} empty vectors",
                             "chunks with no recognisable words embed to zero vectors; check the text" if (bad or zero) else None))
        consistent = stats["store_count"] == n
        checks.append(_check("index", "vector store consistency", "pass" if consistent else "fail",
                             f"{stats['store_count']} vectors in the {cfg['store']['type']} store for {n} chunks",
                             None if consistent else "rebuild; another process may have modified the collection"))
        sample = _self_retrieval(chunks, search)
        hr = sample["hit_rate"]
        status = "pass" if hr >= th["min_self_retrieval"] else ("warn" if hr >= th["fail_self_retrieval"] else "fail")
        checks.append(_check("self_retrieval", "self-retrieval test", status,
                             f"a passage from a chunk retrieves that chunk in the top 5 for {hr:.0%} of {sample['n']} samples "
                             f"(MRR {sample['mrr']:.2f}, right document {sample['doc_hit_rate']:.0%})",
                             None if status == "pass" else "chunks may be too similar or too large; try a neural embedding model, "
                             "smaller chunks or removing boilerplate", **sample))
    else:
        checks.append(_check("chunks", "chunks", "fail", "the build produced no chunks", "add documents with text"))
    status = FAIL if any(c["status"] == "fail" for c in checks) else WARN if any(c["status"] == "warn" for c in checks) else PASS
    counts = {s: sum(1 for c in checks if c["status"] == s) for s in ("pass", "warn", "fail")}
    return {"status": status, "checks": checks, "summary": f"{counts['pass']} passed, {counts['warn']} warnings, "
            f"{counts['fail']} failed", "counts": counts}


def _self_retrieval(chunks: pd.DataFrame, search, n: int = 50) -> dict[str, Any]:
    rng = random.Random(7)
    candidates = [r for r in chunks.to_dict(orient="records") if len(tokens(r["text"])) >= 12]
    sample = rng.sample(candidates, min(n, len(candidates)))
    hits = doc_hits = 0
    rr = 0.0
    for r in sample:
        words = r["text"].split()
        mid = max(0, len(words) // 2 - 6)
        query = " ".join(words[mid:mid + 12])
        res = search(query, 5)
        ids = [h["chunk_id"] for h in res]
        if r["chunk_id"] in ids:
            hits += 1
            rr += 1 / (ids.index(r["chunk_id"]) + 1)
        if any(h["doc_id"] == r["doc_id"] for h in res):
            doc_hits += 1
    k = max(1, len(sample))
    return {"n": len(sample), "hit_rate": hits / k if sample else 1.0, "mrr": rr / k if sample else 1.0,
            "doc_hit_rate": doc_hits / k if sample else 1.0}


def activate(db: Session, actor: audit.Actor, kb: KnowledgeBase, version: int, override_reason: str | None = None) -> None:
    v = db.execute(select(KBVersion).where(KBVersion.kb_id == kb.id, KBVersion.version == version)).scalar_one_or_none()
    if v is None or v.status != "ready":
        raise KnowledgeError(f"version {version} is not ready")
    if v.validation_status == FAIL:
        if not override_reason:
            raise KnowledgeError(f"version {version} failed validation; activating it requires an override reason "
                                 "(recorded in the audit trail)")
        audit.record(db, actor, "knowledge_base.validation_override", "knowledge_base", kb.id, project_id=kb.project_id,
                     reason=override_reason, details={"version": version})
    previous = kb.active_version
    kb.active_version, kb.updated_at = version, utcnow()
    audit.record(db, actor, "knowledge_base.activated", "knowledge_base", kb.id, project_id=kb.project_id,
                 details={"version": version, "previous": previous, "digest": v.digest})


# ------------------------------------------------------------------------------------------ search

_INDEX_CACHE: dict[str, LocalIndex] = {}
_CACHE_LOCK = threading.Lock()


def load_index_by_key(key: str) -> LocalIndex:
    with _CACHE_LOCK:
        if key in _INDEX_CACHE:
            return _INDEX_CACHE[key]
    kb_id, v = key.rsplit(":v", 1)
    with session_scope() as db:
        ver = db.execute(select(KBVersion).where(KBVersion.kb_id == kb_id, KBVersion.version == int(v))).scalar_one_or_none()
        if ver is None or ver.status != "ready":
            raise KnowledgeError(f"knowledge base version {key} is not ready")
        cu, vu = ver.stats["chunks_uri"], ver.stats["vectors_uri"]
    store = get_store()
    with tempfile.TemporaryDirectory() as d:
        chunks = pd.read_parquet(store.get_file(cu, Path(d) / "chunks.parquet"))
        vectors = np.load(store.get_file(vu, Path(d) / "vectors.npy"))
    idx = LocalIndex(chunks=chunks, vectors=vectors)
    with _CACHE_LOCK:
        if len(_INDEX_CACHE) > 32:
            _INDEX_CACHE.pop(next(iter(_INDEX_CACHE)))
        _INDEX_CACHE[key] = idx
    return idx


def _search_index(key: str, cfg: dict, vs, embedder, query: str, k: int, mode: str,
                  min_score: float | None = None) -> list[dict[str, Any]]:
    idx = load_index_by_key(key)
    pool = max(k * 4, 20)
    vec_hits: list[tuple[str, float, dict]] = []
    if mode in ("vector", "hybrid"):
        vec_hits = vs.search(key, embedder.embed_query(query), pool)
        if min_score is not None:
            vec_hits = [h for h in vec_hits if h[1] >= min_score]
    kw: list[tuple[str, float]] = []
    if mode in ("keyword", "hybrid") and len(idx.ids):
        scores = idx.bm25().scores(query)
        top = np.argsort(-scores)[:pool]
        kw = [(idx.ids[i], float(scores[i])) for i in top if scores[i] > 0]
    vscore = {cid: s for cid, s, _ in vec_hits}
    kscore = dict(kw)
    payloads = {cid: p for cid, _, p in vec_hits}
    if mode == "vector":
        order = [cid for cid, _, _ in vec_hits]
        final = {cid: vscore[cid] for cid in order}
    elif mode == "keyword":
        order = [cid for cid, _ in kw]
        final = dict(kw)
    else:
        if min_score is not None and not vec_hits:
            return []  # nothing semantically close enough: let the LLM say it does not know
        fused = rrf([[cid for cid, _, _ in vec_hits], [cid for cid, _ in kw]])
        order = sorted(fused, key=lambda c: -fused[c])
        final = fused
    pos = {cid: i for i, cid in enumerate(idx.ids)}
    out = []
    for rank, cid in enumerate(order[:k]):
        p = payloads.get(cid) or (idx.payload(pos[cid]) if cid in pos else {})
        out.append({"rank": rank + 1, "chunk_id": cid, "doc_id": p.get("doc_id"), "doc_name": p.get("doc_name"),
                    "section": p.get("section"), "page": p.get("page"), "text": p.get("text", ""),
                    "score": round(float(final[cid]), 6),
                    "vector_score": round(vscore[cid], 6) if cid in vscore else None,
                    "keyword_score": round(kscore[cid], 4) if cid in kscore else None})
    return out


def resolve_version(db: Session, kb: KnowledgeBase, version: int | None = None) -> KBVersion:
    n = version or kb.active_version
    if not n:
        raise KnowledgeError(f"knowledge base '{kb.name}' has no active version yet; build it first")
    v = db.execute(select(KBVersion).where(KBVersion.kb_id == kb.id, KBVersion.version == int(n))).scalar_one_or_none()
    if v is None or v.status != "ready":
        raise KnowledgeError(f"version {n} of '{kb.name}' is not ready")
    return v


def search(db: Session, kb: KnowledgeBase, query: str, *, top_k: int = 5, mode: str = "hybrid",
           version: int | None = None, min_score: float | None = None) -> dict[str, Any]:
    if mode not in SEARCH_MODES:
        raise KnowledgeError(f"mode must be one of {SEARCH_MODES}")
    if not query or not query.strip():
        raise KnowledgeError("query is empty")
    v = resolve_version(db, kb, version)
    cfg = v.config
    make_emb = embedder_for(db, kb.project_id, cfg["embedding"])
    secret = _secret(db, cfg["store"].get("secret_ref"), kb.project_id)
    db.commit()  # no transaction held across vector-store / embedding calls
    embedder = make_emb()
    vs = make_store(cfg["store"], secret, load_index_by_key)
    t0 = time.perf_counter()
    try:
        hits = _search_index(f"{kb.id}:v{v.version}", cfg, vs, embedder, query, int(top_k), mode, min_score)
    except StoreError as e:
        raise KnowledgeError(str(e)) from e
    return {"knowledge_base": kb.name, "version": v.version, "mode": mode, "query": query, "results": hits,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}


# ------------------------------------------------------------------------------------------ RAG answering


def kb_for_route(db: Session, conn: LLMConnection) -> KnowledgeBase:
    kb = db.get(KnowledgeBase, conn.model)
    if kb is None:
        raise KnowledgeError(f"RAG route '{conn.name}' points at a knowledge base that no longer exists")
    return kb


def format_context(hits: list[dict[str, Any]], max_chars: int) -> str:
    parts, used = [], 0
    for i, h in enumerate(hits, start=1):
        where = h["doc_name"] + (f" — {h['section']}" if h.get("section") else "") + (f" (page {h['page']})" if h.get("page") else "")
        block = f"[{i}] {where}\n{h['text'].strip()}"
        if used + len(block) > max_chars and parts:
            break
        parts.append(block[: max_chars - used] if not parts else block)
        used += len(block)
    return "\n\n".join(parts)


@dataclass
class RagPlan:
    target: LLMConnection
    grounded: list[dict[str, Any]]
    hits: list[dict[str, Any]]
    retrieval: dict[str, Any]
    context: str
    body: dict[str, Any]


def rag_prepare(db: Session, conn: LLMConnection, msgs: list[dict[str, Any]], body: dict[str, Any]) -> RagPlan:
    """Retrieve, screen passages for prompt injection, and build the grounded prompt."""
    from ..llm_gateway import GatewayError, apply_guardrails, content_text, resolve_target
    from ..rag.injection import SPOTLIGHT, scan

    d = conn.defaults or {}
    kb = kb_for_route(db, conn)
    question = next((content_text(m.get("content")) for m in reversed(msgs) if m["role"] == "user"), "")
    if not question:
        raise GatewayError(400, "invalid_request", "a user message is required")
    llm_name = d.get("llm")
    target = resolve_target(db, llm_name) if llm_name else None
    if target is None or not target.enabled or target.provider == "rag":
        raise GatewayError(500, "misconfigured", f"RAG route '{conn.name}' needs an enabled LLM route in defaults.llm")
    t0 = time.perf_counter()
    try:
        res = search(db, kb, question, top_k=int(d.get("top_k", 5)), mode=d.get("mode", "hybrid"),
                     version=d.get("version"), min_score=d.get("min_score"))
    except KnowledgeError as e:
        raise GatewayError(503, "knowledge_unavailable", str(e)) from e
    retrieval_ms = (time.perf_counter() - t0) * 1000
    hits = res["results"]
    policy = d.get("injection", "strip")  # strip | flag | off
    flagged: list[dict[str, Any]] = []
    if policy != "off":
        for h in hits:
            v = scan(h["text"])
            if v.flagged:
                flagged.append({"doc_name": h["doc_name"], "chunk_id": h["chunk_id"], "score": v.score, "findings": v.findings})
                h["injection"] = v.findings
        if policy == "strip" and flagged:
            hits = [h for h in hits if "injection" not in h]
    context = format_context(hits, int(d.get("max_context_chars", 12000))) if hits else "(no relevant sources were found)"
    system = (d.get("prompt") or RAG_SYSTEM) + " " + SPOTLIGHT + "\n\nSources:\n" + context
    history = [m for m in msgs if m["role"] != "system"]
    own_system = [content_text(m.get("content")) for m in msgs if m["role"] == "system"]
    grounded = [{"role": "system", "content": "\n\n".join([*own_system, system])}, *history]
    # the RAG route's PII redaction also covers retrieved passages, not only the user's question
    g = {**(target.guardrails or {})}
    if (conn.guardrails or {}).get("redact_pii"):
        g["redact_pii"] = True
    g.pop("max_input_chars", None)  # sources are bounded by max_context_chars instead
    g.pop("detect_injection", None)  # the user's question was screened by the RAG route itself
    grounded, context_redactions = apply_guardrails(grounded, g)
    retrieval = {"knowledge_base": kb.name, "version": res["version"], "mode": res["mode"],
                 "latency_ms": round(retrieval_ms, 2), "llm": target.name, "context_redactions": context_redactions,
                 "injection": {"policy": policy, "flagged": len(flagged), "stripped": len(flagged) if policy == "strip" else 0,
                               "passages": flagged}}
    return RagPlan(target, grounded, hits, retrieval, "\n".join(h["text"] for h in hits),
                   {k: v for k, v in body.items() if k not in ("model", "messages")})


def rag_finish(plan: RagPlan, answer: str) -> dict[str, Any]:
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    citations = [{"n": i, "cited": i in cited, "doc_id": h["doc_id"], "doc_name": h["doc_name"],
                  "section": h.get("section"), "page": h.get("page"), "chunk_id": h["chunk_id"],
                  "score": h["score"], "snippet": h["text"][:300], **({"injection": h["injection"]} if h.get("injection") else {})}
                 for i, h in enumerate(plan.hits, start=1)]
    said_unknown = bool(NO_ANSWER.search(answer))
    f = faithfulness(answer, plan.context) if plan.hits and not said_unknown else None
    quality = {"sources": len(plan.hits), "cited": bool(cited), "said_unknown": said_unknown,
               "injection_flagged": plan.retrieval["injection"]["flagged"]}
    if f is not None:
        quality["faithfulness"] = round(f, 3)
    return {"citations": citations, "retrieval": plan.retrieval, "quality": quality}


def rag_call(db: Session, conn: LLMConnection, msgs: list[dict[str, Any]], body: dict[str, Any]) -> dict[str, Any]:
    """Retrieve, ground and answer through another gateway route. Returns an OpenAI chat.completion + citations."""
    from ..llm_gateway import _call, _cost, content_text

    plan = rag_prepare(db, conn, msgs, body)
    data = _call(db, plan.target, plan.grounded, plan.body)
    answer = content_text(((data.get("choices") or [{}])[0].get("message") or {}).get("content"))
    data.update(rag_finish(plan, answer))
    data["_cost"] = _cost(plan.target, data.get("usage") or {})
    return data


def rag_stream(db: Session, conn: LLMConnection, msgs: list[dict[str, Any]], body: dict[str, Any]):
    """Streaming variant: chunks from the answering route, then citations/retrieval/quality in a final chunk."""
    from ..llm_gateway import _cost, _estimate_tokens, stream_target

    plan = rag_prepare(db, conn, msgs, body)
    parts: list[str] = []
    usage: dict[str, Any] = {}
    for chunk in stream_target(db, plan.target, plan.grounded, plan.body):
        usage = chunk.get("usage") or usage
        for ch in chunk.get("choices") or []:
            if (ch.get("delta") or {}).get("content"):
                parts.append(ch["delta"]["content"])
        yield chunk
    answer = "".join(parts)
    if not usage:
        usage = {"prompt_tokens": _estimate_tokens(" ".join(str(m.get("content")) for m in plan.grounded)),
                 "completion_tokens": _estimate_tokens(answer)}
    yield {"choices": [], "orrery": {**rag_finish(plan, answer), "_cost": _cost(plan.target, usage)}}


# ------------------------------------------------------------------------------------------ evaluation


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def token_f1(a: str, b: str) -> float:
    ta, tb = _norm(a).split(), _norm(b).split()
    if not ta or not tb:
        return float(ta == tb)
    common = sum(min(ta.count(w), tb.count(w)) for w in set(ta))
    if not common:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


STOP = set("the a an of to in and or is are was were be been for on at by with as it this that from which what who how "
           "when where why do does did not no yes can could should would will may might your you we our their".split())


def faithfulness(answer: str, context: str) -> float | None:
    """Share of answer sentences whose content words mostly (≥60%) appear in the retrieved sources."""
    ctx = set(tokens(context))
    sents = [s for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\[\d+\]", "", answer)) if len(tokens(s)) >= 3]
    if not sents:
        return None
    ok = 0
    for s in sents:
        words = [w for w in tokens(s) if w not in STOP]
        if not words or sum(w in ctx for w in words) / len(words) >= 0.6:
            ok += 1
    return ok / len(sents)


def _source_match(expected: list[str], hit: dict[str, Any]) -> bool:
    names = {hit.get("doc_id"), hit.get("doc_name"), PurePath(hit.get("doc_name") or "").stem}
    return any(e in names for e in expected)


def generate_questions(db: Session, kb: KnowledgeBase, n: int, route: str | None) -> list[dict[str, Any]]:
    v = resolve_version(db, kb)
    db.commit()
    idx = load_index_by_key(f"{kb.id}:v{v.version}")
    rows = [r for r in idx.chunks.to_dict(orient="records") if len(tokens(r["text"])) >= 20]
    rng = random.Random(11)
    picks = rng.sample(rows, min(n, len(rows)))
    out = []
    if route:
        from ..llm_gateway import GatewayError, _call, resolve_target

        target = resolve_target(db, route)
        if target is None:
            raise KnowledgeError(f"no LLM route named '{route}'")
        for r in picks:
            prompt = ("Write one specific question that can be answered from the passage alone, and its short answer. "
                      'Reply with JSON only: {"question": "...", "answer": "..."}\n\nPassage:\n' + r["text"][:3000])
            try:
                data = _call(db, target, [{"role": "user", "content": prompt}], {"max_tokens": 300})
                txt = data["choices"][0]["message"]["content"]
                obj = json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
                out.append({"question": obj["question"], "expected_answer": obj.get("answer"),
                            "expected_sources": [r["doc_name"]], "generated": True})
            except (GatewayError, ValueError, KeyError, TypeError):
                continue
    else:  # retrieval-only synthetic queries: a distinctive sentence from the chunk
        for r in picks:
            sents = [s for s in re.split(r"(?<=[.!?])\s+", r["text"]) if 6 <= len(tokens(s)) <= 40]
            q = max(sents, key=lambda s: len(set(tokens(s)) - STOP), default=" ".join(r["text"].split()[:20]))
            out.append({"question": q, "expected_sources": [r["doc_name"]], "generated": True})
    return out


def start_evaluation(db: Session, actor: audit.Actor, kb: KnowledgeBase, *, questions: list[dict[str, Any]],
                     rag_route: str | None, judge_route: str | None, top_k: int, mode: str, gates: list[dict[str, Any]],
                     name: str | None = None, version: int | None = None) -> KBEvaluation:
    v = resolve_version(db, kb, version)
    if not questions:
        raise KnowledgeError("provide questions, a dataset of questions, or generate:{n}")
    if len(questions) > 1000:
        raise KnowledgeError("at most 1000 questions per evaluation")
    for q in questions:
        if not isinstance(q, dict) or not str(q.get("question", "")).strip():
            raise KnowledgeError("each question needs a non-empty 'question'")
    if rag_route:
        conn = db.execute(select(LLMConnection).where(LLMConnection.name == rag_route)).scalar_one_or_none()
        if conn is None or conn.provider != "rag":
            raise KnowledgeError(f"'{rag_route}' is not a RAG route")
    ev = KBEvaluation(kb_id=kb.id, version=v.version, name=name, rag_route=rag_route, judge_route=judge_route,
                      config={"top_k": top_k, "mode": mode}, questions=questions, gates=gates or [], created_by=actor.id)
    db.add(ev)
    db.flush()
    audit.record(db, actor, "knowledge_base.evaluation_started", "knowledge_base", kb.id, project_id=kb.project_id,
                 details={"evaluation_id": ev.id, "version": v.version, "questions": len(questions), "rag_route": rag_route})
    eid = ev.id

    def _go():
        time.sleep(0.2)  # let the creating request commit first
        try:
            run_evaluation(eid)
        except Exception as e:  # noqa: BLE001
            log.exception("evaluation %s failed", eid)
            with session_scope() as s:
                e2 = s.get(KBEvaluation, eid)
                e2.status, e2.error, e2.finished_at = "error", f"{type(e).__name__}: {e}", utcnow()
    EVAL_POOL.submit(_go)
    return ev


def _judge(db: Session, route: str, question: str, answer: str, context: str, expected: str | None) -> dict[str, float]:
    from ..llm_gateway import GatewayError, _call, resolve_target

    target = resolve_target(db, route)
    if target is None:
        return {}
    prompt = ("You are grading a retrieval-augmented answer. Score each from 1 (bad) to 5 (excellent).\n"
              "faithfulness: every claim is supported by the sources; relevance: it answers the question"
              + ("; correctness: it agrees with the reference answer" if expected else "")
              + '.\nReply with JSON only, e.g. {"faithfulness": 4, "relevance": 5' + (', "correctness": 3' if expected else "") + "}\n\n"
              f"Question: {question}\n\nSources:\n{context[:6000]}\n\nAnswer: {answer}"
              + (f"\n\nReference answer: {expected}" if expected else ""))
    try:
        data = _call(db, target, [{"role": "user", "content": prompt}], {"max_tokens": 200})
        txt = data["choices"][0]["message"]["content"]
        obj = json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
        return {f"judge_{k}": max(0.0, min(1.0, (float(v) - 1) / 4)) for k, v in obj.items()
                if k in ("faithfulness", "relevance", "correctness")}
    except (GatewayError, ValueError, KeyError, TypeError):
        return {}


def run_evaluation(eid: str) -> None:
    from ..ml.metrics import apply_gates

    with session_scope() as db:
        ev = db.get(KBEvaluation, eid)
        ev.status = "running"
        kb_id, version, questions = ev.kb_id, ev.version, list(ev.questions)
        cfg, rag_route, judge_route, gates = dict(ev.config), ev.rag_route, ev.judge_route, list(ev.gates or [])
    results = []
    for q in questions:
        r: dict[str, Any] = {"question": q["question"]}
        expected_sources = [s for s in (q.get("expected_sources") or []) if s]
        with session_scope() as db:
            kb = db.get(KnowledgeBase, kb_id)
            hits = search(db, kb, q["question"], top_k=int(cfg.get("top_k", 5)), mode=cfg.get("mode", "hybrid"),
                          version=version)["results"]
        r["retrieved"] = [{"doc_name": h["doc_name"], "score": h["score"], "chunk_id": h["chunk_id"]} for h in hits]
        if expected_sources:
            ranks = [i for i, h in enumerate(hits) if _source_match(expected_sources, h)]
            r["hit"] = bool(ranks)
            r["reciprocal_rank"] = 1 / (ranks[0] + 1) if ranks else 0.0
        if rag_route:
            from ..llm_gateway import GatewayError

            t0 = time.perf_counter()
            try:
                with session_scope() as db:
                    conn = db.execute(select(LLMConnection).where(LLMConnection.name == rag_route)).scalar_one()
                    data = rag_call(db, conn, [{"role": "user", "content": q["question"]}], {})
                answer = data["choices"][0]["message"]["content"] or ""
                r["answer"] = answer
                r["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                r["tokens"] = (data.get("usage") or {}).get("total_tokens", 0)
                r["cost_usd"] = data.get("_cost", 0.0)
                context = "\n".join(c["snippet"] for c in data["citations"])
                full_ctx = "\n".join(h["text"] for h in hits) if hits else ""
                r["cited"] = bool(re.search(r"\[\d+\]", answer))
                r["said_unknown"] = bool(NO_ANSWER.search(answer))
                if q.get("unanswerable"):
                    r["correct"] = r["said_unknown"]
                elif q.get("expected_answer"):
                    exp = str(q["expected_answer"])
                    r["f1"] = token_f1(answer, exp)
                    r["correct"] = _norm(exp) in _norm(answer) or r["f1"] >= 0.5
                f = faithfulness(answer, full_ctx or context)
                if f is not None and not r["said_unknown"]:
                    r["faithfulness"] = f
                if judge_route:
                    with session_scope() as db:
                        r.update(_judge(db, judge_route, q["question"], answer, full_ctx, q.get("expected_answer")))
            except GatewayError as e:
                r["error"] = e.message
        results.append(r)
        with session_scope() as db:
            db.get(KBEvaluation, eid).results = list(results)

    def mean(key, pred=lambda r: True):
        vals = [float(r[key]) for r in results if key in r and pred(r)]
        return sum(vals) / len(vals) if vals else None

    lat = sorted(r["latency_ms"] for r in results if "latency_ms" in r)
    metrics = {
        "questions": len(results), "hit_rate": mean("hit"), "mrr": mean("reciprocal_rank"),
        "answer_accuracy": None,
        "answer_f1": mean("f1"), "faithfulness": mean("faithfulness"), "citation_rate": mean("cited", lambda r: "answer" in r),
        "unanswerable_accuracy": None, "errors": sum(1 for r in results if r.get("error")),
        "latency_p50_ms": lat[len(lat) // 2] if lat else None, "latency_p95_ms": lat[min(len(lat) - 1, int(len(lat) * 0.95))] if lat else None,
        "tokens": sum(r.get("tokens", 0) for r in results), "cost_usd": round(sum(r.get("cost_usd", 0.0) for r in results), 6),
    }
    un = [r for r, q in zip(results, questions, strict=True) if q.get("unanswerable") and "correct" in r]
    answerable = [r for r, q in zip(results, questions, strict=True) if not q.get("unanswerable") and "correct" in r]
    if un:
        metrics["unanswerable_accuracy"] = sum(r["correct"] for r in un) / len(un)
    if answerable:
        metrics["answer_accuracy"] = sum(r["correct"] for r in answerable) / len(answerable)
    for k in ("judge_faithfulness", "judge_relevance", "judge_correctness"):
        metrics[k] = mean(k)
    metrics = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items() if v is not None}
    passed, gate_results = apply_gates(metrics, gates) if gates else (metrics.get("errors", 0) == 0, [])
    with session_scope() as db:
        ev = db.get(KBEvaluation, eid)
        ev.results, ev.metrics, ev.gate_results = results, metrics, gate_results
        ev.status, ev.finished_at = ("passed" if passed else "failed"), utcnow()
        kb = db.get(KnowledgeBase, kb_id)
        audit.record(db, audit.SYSTEM, "knowledge_base.evaluated", "knowledge_base", kb_id, project_id=kb.project_id,
                     details={"evaluation_id": eid, "status": ev.status, "metrics": metrics})
