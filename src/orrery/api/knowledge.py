"""Knowledge bases (RAG): documents, versioned builds with validation, search, evaluation, LLM connection."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, File, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import audit
from ..db import get_db
from ..models import (
    Dataset,
    KBDocument,
    KBEvaluation,
    KBVersion,
    KnowledgeBase,
    LLMConnection,
    Project,
    utcnow,
)
from ..rag.extract import SUPPORTED
from ..rag.stores import STORE_TYPES, StoreError, make_store
from ..services import knowledge as svc
from .common import ApiError, current_actor, fetch, project_for, serialize

router = APIRouter(tags=["knowledge"])

EMBEDDING_PROVIDERS = [
    {"name": "builtin", "title": "Built-in (offline, lexical)", "params": ["dims"],
     "note": "Hashed word n-grams. No download, deterministic; matches words rather than meaning."},
    {"name": "transformers", "title": "Hugging Face model (local)", "params": ["model", "max_length", "query_prefix", "doc_prefix"],
     "note": "e.g. sentence-transformers/all-MiniLM-L6-v2, BAAI/bge-small-en-v1.5, intfloat/multilingual-e5-small. "
             "Needs orrery[llm]; runs on the control plane."},
    {"name": "connection", "title": "Embeddings API (LLM connection)", "params": ["connection", "model"],
     "note": "OpenAI, Azure OpenAI or any OpenAI-compatible server (Ollama, vLLM, TEI) through an LLM connection."},
]


class KBIn(BaseModel):
    project_id: str
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,119}$")
    description: str | None = None
    embedding: dict[str, Any] = Field(default_factory=dict)
    chunking: dict[str, Any] = Field(default_factory=dict)
    store: dict[str, Any] = Field(default_factory=dict)
    validation: dict[str, Any] = Field(default_factory=dict)


class KBPatch(BaseModel):
    description: str | None = None
    embedding: dict[str, Any] | None = None
    chunking: dict[str, Any] | None = None
    store: dict[str, Any] | None = None
    validation: dict[str, Any] | None = None


def _kb(db: Session, actor, kb_id: str, need: str | None = None) -> KnowledgeBase:
    kb = fetch(db, KnowledgeBase, kb_id, "knowledge base")
    project_for(db, actor, kb.project_id, need)
    return kb


def _summary(db: Session, kb: KnowledgeBase) -> dict[str, Any]:
    docs = db.execute(select(KBDocument).where(KBDocument.kb_id == kb.id, KBDocument.status != "removed")).scalars().all()
    latest = db.execute(select(KBVersion).where(KBVersion.kb_id == kb.id).order_by(KBVersion.version.desc()).limit(1)).scalars().first()
    active = db.execute(select(KBVersion).where(KBVersion.kb_id == kb.id, KBVersion.version == kb.active_version)).scalars().first() \
        if kb.active_version else None
    routes = db.execute(select(LLMConnection).where(LLMConnection.provider == "rag", LLMConnection.model == kb.id)).scalars().all()
    return serialize(kb) | {
        "documents": len(docs), "pending_documents": sum(1 for d in docs if d.status == "pending"),
        "latest_version": serialize(latest, {"logs"}) if latest else None,
        "active": {"version": active.version, "chunks": active.stats.get("chunks"), "validation_status": active.validation_status,
                   "digest": active.digest} if active else None,
        "rag_routes": [r.name for r in routes],
    }


@router.get("/vector-stores")
def vector_stores(actor=Depends(current_actor)):
    return [{"name": k, **v} for k, v in STORE_TYPES.items()]


@router.get("/embedding-providers")
def embedding_providers(actor=Depends(current_actor)):
    return EMBEDDING_PROVIDERS


@router.get("/knowledge-bases")
def list_kbs(project_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, project_id)
    kbs = db.execute(select(KnowledgeBase).where(KnowledgeBase.project_id == project_id).order_by(KnowledgeBase.created_at.desc())).scalars()
    return [_summary(db, kb) for kb in kbs]


@router.post("/knowledge-bases", status_code=201)
def create_kb(body: KBIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, body.project_id)
    if db.execute(select(KnowledgeBase).where(KnowledgeBase.project_id == body.project_id,
                                              KnowledgeBase.name == body.name)).scalar_one_or_none():
        raise ApiError(409, "conflict", f"a knowledge base named '{body.name}' already exists in this project")
    e, c, s = svc.normalize_config(body.embedding, body.chunking, body.store)
    kb = KnowledgeBase(project_id=body.project_id, name=body.name, description=body.description, embedding=e, chunking=c,
                       store=s, validation={**svc.DEFAULT_VALIDATION, **body.validation}, created_by=actor.id)
    db.add(kb)
    db.flush()
    audit.record(db, actor, "knowledge_base.created", "knowledge_base", kb.id, project_id=kb.project_id,
                 details={"name": kb.name, "embedding": e, "chunking": c, "store": s})
    return _summary(db, kb)


@router.get("/knowledge-bases/{kb_id}")
def get_kb(kb_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    return _summary(db, _kb(db, actor, kb_id))


@router.patch("/knowledge-bases/{kb_id}")
def update_kb(kb_id: str, body: KBPatch, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    kb = _kb(db, actor, kb_id)
    ch = body.model_dump(exclude_unset=True)
    e, c, s = svc.normalize_config(ch.get("embedding", kb.embedding), ch.get("chunking", kb.chunking), ch.get("store", kb.store))
    kb.embedding, kb.chunking, kb.store = e, c, s
    if "validation" in ch:
        kb.validation = {**svc.DEFAULT_VALIDATION, **(ch["validation"] or {})}
    if "description" in ch:
        kb.description = ch["description"]
    kb.updated_at = utcnow()
    audit.record(db, actor, "knowledge_base.updated", "knowledge_base", kb.id, project_id=kb.project_id, details=ch)
    return _summary(db, kb) | {"note": "configuration changes apply to the next build"}


@router.delete("/knowledge-bases/{kb_id}")
def delete_kb(kb_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    kb = _kb(db, actor, kb_id)
    routes = db.execute(select(LLMConnection).where(LLMConnection.provider == "rag", LLMConnection.model == kb.id)).scalars().all()
    if routes:
        raise ApiError(409, "in_use", f"delete the RAG route(s) {[r.name for r in routes]} first")
    from ..models import KBSource

    for m in (KBEvaluation, KBVersion, KBDocument, KBSource):
        for row in db.execute(select(m).where(m.kb_id == kb.id)).scalars():
            db.delete(row)
    db.delete(kb)
    audit.record(db, actor, "knowledge_base.deleted", "knowledge_base", kb_id, project_id=kb.project_id, details={"name": kb.name})
    return {"deleted": True}


@router.post("/knowledge-bases/{kb_id}/test-store")
def test_store(kb_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    kb = _kb(db, actor, kb_id, "read")
    secret = svc._secret(db, kb.store.get("secret_ref"), kb.project_id)
    db.commit()
    try:
        return {"ok": True, **make_store(kb.store, secret, svc.load_index_by_key).ping(), "type": kb.store["type"]}
    except StoreError as e:
        return {"ok": False, "error": str(e), "type": kb.store["type"]}


# ------------------------------------------------------------------------------------------ documents


@router.post("/knowledge-bases/{kb_id}/documents", status_code=201)
def upload_documents(kb_id: str, files: list[UploadFile] = File(...), actor=Depends(current_actor),
                           db: Session = Depends(get_db, scope="function")):
    kb = _kb(db, actor, kb_id)
    added, rejected = [], []
    for f in files:
        try:
            added.append(svc.add_document(db, actor, kb, f.filename or "document.txt", f.file.read()))
        except svc.KnowledgeError as e:
            rejected.append({"name": f.filename, "error": str(e)})
    audit.record(db, actor, "knowledge_base.documents_added", "knowledge_base", kb.id, project_id=kb.project_id,
                 details={"added": [d.name for d in added], "rejected": rejected})
    return {"added": [serialize(d) for d in added], "rejected": rejected, "supported": sorted(SUPPORTED)}


class TextDocIn(BaseModel):
    name: str
    text: str = Field(min_length=1)
    meta: dict[str, Any] = Field(default_factory=dict)


@router.post("/knowledge-bases/{kb_id}/documents/text", status_code=201)
def add_text(kb_id: str, body: TextDocIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    kb = _kb(db, actor, kb_id)
    name = body.name if "." in body.name else body.name + ".md"
    d = svc.add_document(db, actor, kb, name, body.text.encode(), source="text", meta=body.meta)
    audit.record(db, actor, "knowledge_base.documents_added", "knowledge_base", kb.id, project_id=kb.project_id,
                 details={"added": [d.name]})
    return serialize(d)


class FromDatasetIn(BaseModel):
    dataset_id: str
    text_column: str
    title_column: str | None = None
    metadata_columns: list[str] = Field(default_factory=list)
    limit: int = Field(50_000, ge=1, le=200_000)


@router.post("/knowledge-bases/{kb_id}/documents/from-dataset", status_code=201)
def add_from_dataset(kb_id: str, body: FromDatasetIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    kb = _kb(db, actor, kb_id)
    ds = fetch(db, Dataset, body.dataset_id, "dataset")
    if ds.project_id != kb.project_id:
        raise ApiError(400, "cross_project", "dataset belongs to another project")
    docs = svc.add_from_dataset(db, actor, kb, ds, body.text_column, body.title_column, body.metadata_columns, body.limit)
    audit.record(db, actor, "knowledge_base.documents_added", "knowledge_base", kb.id, project_id=kb.project_id,
                 details={"dataset": f"{ds.name}:v{ds.version}", "documents": len(docs)})
    return {"added": len(docs), "duplicates": sum(1 for d in docs if d.status == "duplicate")}


@router.get("/knowledge-bases/{kb_id}/documents")
def list_documents(kb_id: str, include_removed: bool = False, actor=Depends(current_actor),
                   db: Session = Depends(get_db, scope="function")):
    kb = _kb(db, actor, kb_id)
    q = select(KBDocument).where(KBDocument.kb_id == kb.id)
    if not include_removed:
        q = q.where(KBDocument.status != "removed")
    return [serialize(d) for d in db.execute(q.order_by(KBDocument.created_at.desc()).limit(5000)).scalars()]


@router.delete("/knowledge-bases/{kb_id}/documents/{doc_id}")
def remove_document(kb_id: str, doc_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    kb = _kb(db, actor, kb_id)
    d = fetch(db, KBDocument, doc_id, "document")
    if d.kb_id != kb.id:
        raise ApiError(404, "not_found", "document not found")
    d.status = "removed"
    audit.record(db, actor, "knowledge_base.document_removed", "knowledge_base", kb.id, project_id=kb.project_id,
                 details={"document": d.name})
    return {"removed": True, "note": "rebuild to drop it from the served index"}


@router.get("/knowledge-bases/{kb_id}/documents/{doc_id}/chunks")
def document_chunks(kb_id: str, doc_id: str, version: int | None = None, actor=Depends(current_actor),
                    db: Session = Depends(get_db, scope="function")):
    kb = _kb(db, actor, kb_id)
    v = svc.resolve_version(db, kb, version)
    db.commit()
    idx = svc.load_index_by_key(f"{kb.id}:v{v.version}")
    rows = idx.chunks[idx.chunks["doc_id"] == doc_id]
    return {"version": v.version, "chunks": [idx.payload(int(i)) for i in rows.index]}


# ------------------------------------------------------------------------------------------ versions


@router.post("/knowledge-bases/{kb_id}/build", status_code=202)
def build(kb_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    kb = _kb(db, actor, kb_id)
    v = svc.start_build(db, actor, kb)
    return serialize(v, {"logs"}) | {"status_url": f"/api/v1/knowledge-bases/{kb.id}/versions/{v.version}"}


@router.get("/knowledge-bases/{kb_id}/versions")
def versions(kb_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    kb = _kb(db, actor, kb_id)
    rows = db.execute(select(KBVersion).where(KBVersion.kb_id == kb.id).order_by(KBVersion.version.desc())).scalars()
    return [serialize(v, {"logs", "document_ids"}) | {"active": v.version == kb.active_version} for v in rows]


@router.get("/knowledge-bases/{kb_id}/versions/{version}")
def get_version(kb_id: str, version: int, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    kb = _kb(db, actor, kb_id)
    v = db.execute(select(KBVersion).where(KBVersion.kb_id == kb.id, KBVersion.version == version)).scalar_one_or_none()
    if v is None:
        raise ApiError(404, "not_found", "version not found")
    return serialize(v, {"document_ids"}) | {"active": v.version == kb.active_version}


class ActivateIn(BaseModel):
    override_reason: str | None = None


@router.post("/knowledge-bases/{kb_id}/versions/{version}/activate")
def activate(kb_id: str, version: int, body: ActivateIn | None = None, actor=Depends(current_actor),
             db: Session = Depends(get_db, scope="function")):
    from ..services.approvals import policy
    from .approvals import gate

    kb = _kb(db, actor, kb_id)
    reason = (body or ActivateIn()).override_reason
    v = db.execute(select(KBVersion).where(KBVersion.kb_id == kb.id, KBVersion.version == version)).scalar_one_or_none()
    project = db.get(Project, kb.project_id)
    if v is not None and v.validation_status == "FAIL" and reason:
        pending = gate(db, actor, project, needed=policy(project)["knowledge_override"], kind="kb_activate",
                       resource_type="knowledge_base", resource_id=kb.id,
                       summary=f"Activate {kb.name} v{version}, which failed validation",
                       payload={"kb_id": kb.id, "version": version, "override_reason": reason}, reason=reason)
        if pending:
            return pending
    svc.activate(db, actor, kb, version, reason)
    return _summary(db, kb)


# ------------------------------------------------------------------------------------------ search & evaluation


class SearchIn(BaseModel):
    query: str
    top_k: int = Field(5, ge=1, le=50)
    mode: str = "hybrid"
    version: int | None = None
    min_score: float | None = None


@router.post("/knowledge-bases/{kb_id}/search")
def search(kb_id: str, body: SearchIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    kb = _kb(db, actor, kb_id, "read")
    return svc.search(db, kb, body.query, top_k=body.top_k, mode=body.mode, version=body.version, min_score=body.min_score)


class EvalIn(BaseModel):
    name: str | None = None
    questions: list[dict[str, Any]] = Field(default_factory=list, description="[{question, expected_answer?, "
                                            "expected_sources?: [document name], unanswerable?: bool}]")
    dataset_id: str | None = Field(None, description="or a dataset with columns question[, expected_answer, expected_source]")
    generate: dict[str, Any] | None = Field(None, description="{n, route?}: synthesise questions from the knowledge base")
    rag_route: str | None = Field(None, description="also generate and score answers through this RAG route")
    judge_route: str | None = Field(None, description="LLM route that grades faithfulness/relevance/correctness")
    top_k: int = Field(5, ge=1, le=50)
    mode: str = "hybrid"
    version: int | None = None
    gates: list[dict[str, Any]] = Field(default_factory=list)


@router.post("/knowledge-bases/{kb_id}/evaluations", status_code=202)
def evaluate(kb_id: str, body: EvalIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    kb = _kb(db, actor, kb_id)
    questions = list(body.questions)
    if body.dataset_id:
        from ..services.data import load_frame

        ds = fetch(db, Dataset, body.dataset_id, "dataset")
        df = load_frame(ds)
        if "question" not in df.columns:
            raise ApiError(400, "invalid_dataset", "the dataset needs a 'question' column")
        for r in df.to_dict(orient="records"):
            q: dict[str, Any] = {"question": str(r["question"])}
            if isinstance(r.get("expected_answer"), str) and r["expected_answer"].strip():
                q["expected_answer"] = r["expected_answer"]
            if isinstance(r.get("expected_source"), str) and r["expected_source"].strip():
                q["expected_sources"] = [s.strip() for s in r["expected_source"].split("|")]
            if str(r.get("unanswerable", "")).lower() in ("true", "1", "yes"):
                q["unanswerable"] = True
            questions.append(q)
    if body.generate:
        questions += svc.generate_questions(db, kb, int(body.generate.get("n", 20)), body.generate.get("route"))
    ev = svc.start_evaluation(db, actor, kb, questions=questions, rag_route=body.rag_route, judge_route=body.judge_route,
                              top_k=body.top_k, mode=body.mode, gates=body.gates, name=body.name, version=body.version)
    return serialize(ev, {"results"}) | {"status_url": f"/api/v1/kb-evaluations/{ev.id}"}


@router.get("/knowledge-bases/{kb_id}/evaluations")
def list_evaluations(kb_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    kb = _kb(db, actor, kb_id)
    rows = db.execute(select(KBEvaluation).where(KBEvaluation.kb_id == kb.id).order_by(KBEvaluation.created_at.desc()).limit(100)).scalars()
    return [serialize(e, {"results", "questions"}) | {"question_count": len(e.questions or [])} for e in rows]


@router.get("/kb-evaluations/{eval_id}")
def get_evaluation(eval_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    ev = fetch(db, KBEvaluation, eval_id, "evaluation")
    _kb(db, actor, ev.kb_id)
    return serialize(ev)


class SourceIn(BaseModel):
    type: str = Field(description="urls | sitemap | s3 | sharepoint")
    name: str
    config: dict[str, Any] = Field(default_factory=dict)
    secret_ref: str | None = Field(None, description="secret:// reference (S3 secret key, SharePoint client secret)")
    enabled: bool = True


@router.get("/knowledge-source-types")
def source_types(actor=Depends(current_actor)):
    from ..services.kb_sources import SOURCE_TYPES

    return [{"name": k, **v} for k, v in SOURCE_TYPES.items()]


@router.get("/knowledge-bases/{kb_id}/sources")
def list_sources(kb_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    from ..models import KBSource
    from ..services.kb_sources import describe

    kb = _kb(db, actor, kb_id)
    return [describe(s) for s in db.execute(select(KBSource).where(KBSource.kb_id == kb.id).order_by(KBSource.created_at)).scalars()]


@router.post("/knowledge-bases/{kb_id}/sources", status_code=201)
def add_source(kb_id: str, body: SourceIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    from ..models import KBSource
    from ..services.kb_sources import SOURCE_TYPES, SourceError, check_url, describe

    kb = _kb(db, actor, kb_id)
    if body.type not in SOURCE_TYPES:
        raise ApiError(400, "invalid_source", f"type must be one of {list(SOURCE_TYPES)}")
    if body.secret_ref and not body.secret_ref.startswith("secret://"):
        raise ApiError(400, "secret_in_config", "store credentials as a secret and reference them as secret://<name>")
    try:
        for u in (body.config.get("urls") or []) + ([body.config["url"]] if body.config.get("url") else []):
            check_url(str(u))
    except SourceError as e:
        raise ApiError(400, "invalid_source", str(e)) from e
    s = KBSource(kb_id=kb.id, type=body.type, name=body.name, config=body.config, secret_ref=body.secret_ref,
                 enabled=body.enabled, created_by=actor.id)
    db.add(s)
    db.flush()
    audit.record(db, actor, "knowledge_base.source_added", "knowledge_base", kb.id, project_id=kb.project_id,
                 details={"source_id": s.id, "type": s.type, "name": s.name, "config": s.config})
    return describe(s)


@router.delete("/knowledge-bases/{kb_id}/sources/{source_id}")
def delete_source(kb_id: str, source_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    from ..models import KBSource

    kb = _kb(db, actor, kb_id)
    s = fetch(db, KBSource, source_id, "source")
    if s.kb_id != kb.id:
        raise ApiError(404, "not_found", "source not found")
    db.delete(s)
    audit.record(db, actor, "knowledge_base.source_removed", "knowledge_base", kb.id, project_id=kb.project_id,
                 details={"source_id": source_id, "name": s.name})
    return {"deleted": True, "note": "documents already synced stay until you remove them or rebuild"}


@router.post("/knowledge-bases/{kb_id}/sources/{source_id}/test")
def test_source(kb_id: str, source_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    from ..models import KBSource
    from ..services.kb_sources import SourceError, _secret, connector

    kb = _kb(db, actor, kb_id, "read")
    s = fetch(db, KBSource, source_id, "source")
    try:
        conn = connector(s, _secret(db, s, kb.project_id))
        db.commit()
        items = conn.items()
        return {"ok": True, "items": len(items), "sample": [i.name or i.key for i in items[:10]]}
    except SourceError as e:
        return {"ok": False, "error": str(e)}


class RefreshIn(BaseModel):
    source_ids: list[str] | None = None
    build: bool = True


@router.post("/knowledge-bases/{kb_id}/refresh", status_code=202)
def refresh(kb_id: str, body: RefreshIn | None = None, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    """Sync sources in the background; when anything changed, build a new version (validation gate applies)."""
    from ..services.kb_sources import refresh_async

    kb = _kb(db, actor, kb_id)
    b = body or RefreshIn()
    refresh_async(kb.id, source_ids=b.source_ids, build=b.build, actor_name=actor.name or "user")
    audit.record(db, actor, "knowledge_base.refresh_requested", "knowledge_base", kb.id, project_id=kb.project_id,
                 details={"source_ids": b.source_ids, "build": b.build})
    return {"queued": True}


class ConnectIn(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,119}$")
    llm: str = Field(description="LLM route or text-generation deployment that writes the answer")
    top_k: int = Field(5, ge=1, le=50)
    mode: str = "hybrid"
    min_score: float | None = Field(None, description="drop vector matches below this cosine similarity")
    max_context_chars: int = Field(12000, ge=500, le=200_000)
    prompt: str | None = Field(None, description="system prompt (sources are appended)")
    version: int | None = Field(None, description="pin a version; default follows the active version")
    injection: str = Field("strip", pattern="^(strip|flag|off)$",
                           description="retrieved passages that look like prompt injection: strip (default), flag, or off")
    guardrails: dict[str, Any] = Field(default_factory=dict)
    rate_limit_rpm: int | None = None
    description: str | None = None


@router.post("/knowledge-bases/{kb_id}/connect", status_code=201)
def connect_llm(kb_id: str, body: ConnectIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    """Create a RAG route: callers send `model: <name>` to /llm/v1/chat/completions and get grounded, cited answers."""
    from .llm import ConnectionIn, create_connection

    kb = _kb(db, actor, kb_id)
    defaults = {"llm": body.llm, "top_k": body.top_k, "mode": body.mode, "max_context_chars": body.max_context_chars,
                "injection": body.injection}
    for k in ("min_score", "prompt", "version"):
        if getattr(body, k) is not None:
            defaults[k] = getattr(body, k)
    return create_connection(ConnectionIn(name=body.name, provider="rag", model=kb.id, project_id=kb.project_id,
                                          description=body.description or f"RAG over knowledge base '{kb.name}'",
                                          defaults=defaults, guardrails=body.guardrails, rate_limit_rpm=body.rate_limit_rpm),
                             actor=actor, db=db)


@router.get("/knowledge-base-limits")
def limits(actor=Depends(current_actor)):
    return {"max_document_mb": 100, "supported_types": sorted(SUPPORTED), "search_modes": list(svc.SEARCH_MODES)}
