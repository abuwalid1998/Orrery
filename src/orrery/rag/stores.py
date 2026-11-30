"""Vector store connectors.

type
    builtin    vectors live in the knowledge-base version artifact (Parquet + NumPy) in Orrery's own storage, searched
               exactly in memory. No extra service; good up to a few hundred thousand chunks.
    qdrant     Qdrant over its REST API (self-hosted or Qdrant Cloud). ``url``, ``collection``, optional API key.
    pgvector   PostgreSQL with the pgvector extension. ``dsn`` (in a secret), ``table``.

Each knowledge-base version is written under its own key (``<kb_id>:v<n>``), so activating, comparing or rolling back
versions never mixes vectors, and old versions can be dropped independently.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

import numpy as np

from .. import net

STORE_TYPES = {
    "builtin": {"title": "Built-in (Orrery storage)", "needs": [],
                "note": "Exact search in memory; no service to run. Good up to a few hundred thousand chunks."},
    "qdrant": {"title": "Qdrant", "needs": ["url", "collection"],
               "note": "Self-hosted or Qdrant Cloud via REST. API key optional (secret)."},
    "pgvector": {"title": "PostgreSQL + pgvector", "needs": ["secret_ref (DSN)", "table"],
                 "note": "DSN like postgresql+psycopg://user:pass@host:5432/db stored as a secret. Needs psycopg."},
}


class StoreError(Exception):
    pass


class VectorStore:
    type = "base"

    def ping(self) -> dict[str, Any]:
        return {"ok": True}

    def publish(self, key: str, ids: list[str], vectors: np.ndarray, payloads: list[dict[str, Any]]) -> int:
        return len(ids)

    def search(self, key: str, vector: np.ndarray, k: int) -> list[tuple[str, float, dict[str, Any]]]:
        raise NotImplementedError

    def count(self, key: str) -> int:
        raise NotImplementedError

    def drop(self, key: str) -> None:
        return None


class BuiltinStore(VectorStore):
    """Searches the version's own embedding matrix (loaded by rag.index)."""

    type = "builtin"

    def __init__(self, index_loader):
        self.load = index_loader

    def search(self, key, vector, k):
        idx = self.load(key)
        if not len(idx.ids):
            return []
        scores = idx.vectors @ np.asarray(vector, dtype=np.float32)
        top = np.argsort(-scores)[:k]
        return [(idx.ids[i], float(scores[i]), idx.payload(i)) for i in top]

    def count(self, key):
        return len(self.load(key).ids)


class QdrantStore(VectorStore):
    type = "qdrant"

    def __init__(self, url: str, collection: str, api_key: str | None = None, timeout: float = 30):
        if not url or not collection:
            raise StoreError("qdrant needs url and collection")
        self.url, self.collection, self.timeout = url.rstrip("/"), collection, timeout
        self.headers = {"api-key": api_key} if api_key else {}

    def _req(self, method: str, path: str, **kw):
        try:
            r = net.request(method, f"{self.url}{path}", headers=self.headers, timeout=self.timeout, **kw)
        except Exception as e:  # noqa: BLE001
            raise StoreError(f"cannot reach Qdrant at {self.url}: {type(e).__name__}") from e
        return r

    @staticmethod
    def _filter(key: str) -> dict[str, Any]:
        return {"must": [{"key": "orrery_version", "match": {"value": key}}]}

    def ping(self):
        r = self._req("GET", "/collections")
        if r.status_code >= 400:
            raise StoreError(f"Qdrant returned {r.status_code}: {r.text[:200]}")
        names = [c.get("name") for c in (r.json().get("result") or {}).get("collections", [])]
        return {"ok": True, "collections": names, "collection_exists": self.collection in names}

    def _ensure(self, dims: int) -> None:
        r = self._req("GET", f"/collections/{self.collection}")
        if r.status_code == 200:
            cfg = (((r.json().get("result") or {}).get("config") or {}).get("params") or {}).get("vectors") or {}
            size = cfg.get("size") if isinstance(cfg, dict) else None
            if size and int(size) != dims:
                raise StoreError(f"collection '{self.collection}' holds {size}-d vectors but the embeddings are {dims}-d; "
                                 "use another collection or the same embedding model")
            return
        r = self._req("PUT", f"/collections/{self.collection}", json={"vectors": {"size": dims, "distance": "Cosine"}})
        if r.status_code >= 400:
            raise StoreError(f"could not create collection: {r.status_code} {r.text[:200]}")
        self._req("PUT", f"/collections/{self.collection}/index",
                  json={"field_name": "orrery_version", "field_schema": "keyword"})

    def publish(self, key, ids, vectors, payloads):
        if not ids:
            return 0
        self._ensure(int(vectors.shape[1]))
        self.drop(key)
        for i in range(0, len(ids), 256):
            points = [{"id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{key}:{cid}")), "vector": vectors[j].tolist(),
                       "payload": {**payloads[j], "orrery_version": key, "chunk_id": cid}}
                      for j, cid in enumerate(ids[i:i + 256], start=i)]
            r = self._req("PUT", f"/collections/{self.collection}/points", params={"wait": "true"}, json={"points": points})
            if r.status_code >= 400:
                raise StoreError(f"upsert failed: {r.status_code} {r.text[:200]}")
        return len(ids)

    def search(self, key, vector, k):
        r = self._req("POST", f"/collections/{self.collection}/points/search",
                      json={"vector": np.asarray(vector).tolist(), "limit": int(k), "with_payload": True,
                            "filter": self._filter(key)})
        if r.status_code >= 400:
            raise StoreError(f"search failed: {r.status_code} {r.text[:200]}")
        return [(p["payload"].get("chunk_id", str(p["id"])), float(p["score"]), p["payload"]) for p in r.json().get("result", [])]

    def count(self, key):
        r = self._req("POST", f"/collections/{self.collection}/points/count", json={"filter": self._filter(key), "exact": True})
        if r.status_code == 404:
            return 0
        if r.status_code >= 400:
            raise StoreError(f"count failed: {r.status_code} {r.text[:200]}")
        return int((r.json().get("result") or {}).get("count", 0))

    def drop(self, key):
        r = self._req("POST", f"/collections/{self.collection}/points/delete", params={"wait": "true"},
                      json={"filter": self._filter(key)})
        if r.status_code not in (200, 404):
            raise StoreError(f"delete failed: {r.status_code} {r.text[:200]}")


_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")
_ENGINES: dict[str, Any] = {}


class PgVectorStore(VectorStore):
    type = "pgvector"

    def __init__(self, dsn: str, table: str = "orrery_chunks"):
        if not dsn:
            raise StoreError("pgvector needs a DSN stored as a secret (secret_ref)")
        if not _IDENT.match(table):
            raise StoreError("table must be a plain SQL identifier (letters, digits, underscore)")
        self.dsn, self.table = dsn, table

    def _engine(self):
        from sqlalchemy import create_engine

        if self.dsn not in _ENGINES:
            _ENGINES[self.dsn] = create_engine(self.dsn, pool_pre_ping=True, pool_size=5)
        return _ENGINES[self.dsn]

    def _exec(self, sql: str, params: dict | list | None = None, fetch: bool = False):
        from sqlalchemy import text

        try:
            with self._engine().begin() as c:
                r = c.execute(text(sql), params or {})
                return r.fetchall() if fetch else None
        except Exception as e:  # noqa: BLE001
            raise StoreError(f"pgvector: {type(e).__name__}: {str(e)[:300]}") from e

    def ping(self):
        rows = self._exec("SELECT extversion FROM pg_extension WHERE extname = 'vector'", fetch=True)
        return {"ok": True, "pgvector": rows[0][0] if rows else None,
                "note": None if rows else "the vector extension is not installed yet (created on first publish)"}

    def publish(self, key, ids, vectors, payloads):
        if not ids:
            return 0
        d, t = int(vectors.shape[1]), self.table
        self._exec("CREATE EXTENSION IF NOT EXISTS vector")
        self._exec(f"CREATE TABLE IF NOT EXISTS {t} (id text PRIMARY KEY, orrery_version text NOT NULL, "
                   f"embedding vector({d}) NOT NULL, payload jsonb NOT NULL)")
        self._exec(f"CREATE INDEX IF NOT EXISTS {t}_version_idx ON {t} (orrery_version)")
        self.drop(key)
        rows = [{"id": f"{key}:{cid}", "v": key, "e": "[" + ",".join(f"{x:.7g}" for x in vectors[j]) + "]",
                 "p": json.dumps({**payloads[j], "chunk_id": cid})} for j, cid in enumerate(ids)]
        for i in range(0, len(rows), 500):
            self._exec(f"INSERT INTO {t} (id, orrery_version, embedding, payload) "
                       "VALUES (:id, :v, CAST(:e AS vector), CAST(:p AS jsonb))", rows[i:i + 500])
        return len(ids)

    def search(self, key, vector, k):
        q = "[" + ",".join(f"{x:.7g}" for x in np.asarray(vector)) + "]"
        rows = self._exec(f"SELECT payload, 1 - (embedding <=> CAST(:q AS vector)) AS score FROM {self.table} "
                          "WHERE orrery_version = :v ORDER BY embedding <=> CAST(:q AS vector) LIMIT :k",
                          {"q": q, "v": key, "k": int(k)}, fetch=True)
        out = []
        for payload, score in rows:
            p = payload if isinstance(payload, dict) else json.loads(payload)
            out.append((p.get("chunk_id"), float(score), p))
        return out

    def count(self, key):
        try:
            return int(self._exec(f"SELECT count(*) FROM {self.table} WHERE orrery_version = :v", {"v": key}, fetch=True)[0][0])
        except StoreError:
            return 0

    def drop(self, key):
        try:
            self._exec(f"DELETE FROM {self.table} WHERE orrery_version = :v", {"v": key})
        except StoreError as e:
            if "does not exist" not in str(e):
                raise


def make_store(cfg: dict[str, Any], secret: str | None, index_loader) -> VectorStore:
    t = cfg.get("type", "builtin")
    if t == "builtin":
        return BuiltinStore(index_loader)
    if t == "qdrant":
        return QdrantStore(cfg.get("url", ""), cfg.get("collection", ""), secret, float(cfg.get("timeout_s", 30)))
    if t == "pgvector":
        return PgVectorStore(secret or cfg.get("dsn", ""), cfg.get("table", "orrery_chunks"))
    raise StoreError(f"unknown vector store '{t}' ({' | '.join(STORE_TYPES)})")
