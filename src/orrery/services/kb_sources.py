"""Keep knowledge bases in sync with where documents live.

source types
    urls        a list of web pages or files (http/https)
    sitemap     every page listed in a sitemap.xml (same host; optional include pattern; nested sitemap indexes)
    s3          objects under a bucket prefix (AWS S3, MinIO, Ceph…; needs boto3)
    sharepoint  a SharePoint document library folder through Microsoft Graph (app registration with
                Sites.Read.All / Files.Read.All application permission; client secret in the vault)

A sync adds new documents, replaces changed ones (by ETag or content digest) and retires documents that disappeared.
When anything changed it starts a new build; the validation gate (and approval policy) decide whether it goes live.
Syncs run in the background — never inside a database transaction — and can be scheduled with the ``kb_refresh``
automation action.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any
from urllib.parse import quote, urlparse

import httpx
from sqlalchemy import select

from .. import audit, net
from ..db import session_scope
from ..models import KBDocument, KBSource, KnowledgeBase, utcnow
from ..rag.extract import SUPPORTED

log = logging.getLogger("orrery.kb_sources")
POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="orrery-kb-sync")
MAX_BYTES = 100 * 1024 * 1024
SOURCE_TYPES = {
    "urls": {"title": "Web pages / files", "config": ["urls"]},
    "sitemap": {"title": "Website sitemap", "config": ["url", "include", "max_pages"]},
    "s3": {"title": "S3 / MinIO bucket", "config": ["bucket", "prefix", "endpoint_url", "region", "access_key_id"],
           "secret": "secret access key"},
    "sharepoint": {"title": "SharePoint (Microsoft Graph)", "config": ["tenant_id", "client_id", "site", "drive", "folder"],
                   "secret": "client secret"},
}
CONTENT_EXT = {"text/html": ".html", "application/xhtml+xml": ".html", "application/pdf": ".pdf", "text/plain": ".txt",
               "text/markdown": ".md", "text/csv": ".csv", "application/json": ".json",
               "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx"}


class SourceError(Exception):
    pass


@dataclass
class Item:
    key: str  # stable identity at the source (URL, object key, Graph item id)
    name: str  # document name in Orrery (with extension)
    etag: str | None = None
    ref: Any = None  # whatever fetch() needs


# ------------------------------------------------------------------------------------------ safety


def check_url(url: str) -> None:
    """Only http(s); never cloud metadata or link-local addresses (SSRF guard)."""
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise SourceError(f"only http(s) URLs can be synced: {url}")
    if u.hostname in ("metadata.google.internal", "metadata", "169.254.169.254"):
        raise SourceError("cloud metadata endpoints cannot be used as sources")
    try:
        addrs = {i[4][0] for i in socket.getaddrinfo(u.hostname, None)}
    except OSError:
        return  # resolution happens again (through the proxy) at fetch time
    for a in addrs:
        ip = ipaddress.ip_address(a.split("%")[0])
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
            raise SourceError(f"{u.hostname} resolves to a link-local/reserved address and cannot be used as a source")


def _name_for(url: str, content_type: str) -> str:
    u = urlparse(url)
    ext = CONTENT_EXT.get((content_type or "").split(";")[0].strip().lower())
    path = u.path.rstrip("/")
    stem = PurePath(path).name or u.hostname or "page"
    if PurePath(stem).suffix.lower() in SUPPORTED:
        base = f"{u.hostname}{path}"
    else:
        base = f"{u.hostname}{path or ''}" + (ext or ".html")
    return re.sub(r"[^\w.\-]+", "_", base)[:180]


def _get(url: str, headers: dict[str, str] | None = None) -> httpx.Response:
    check_url(url)
    try:
        r = net.get(url, headers={"User-Agent": "Orrery-KB-Sync/1.0", **(headers or {})}, timeout=30, follow_redirects=True)
    except httpx.HTTPError as e:
        raise SourceError(f"could not fetch {url}: {type(e).__name__}") from e
    if r.status_code >= 400:
        raise SourceError(f"{url} returned HTTP {r.status_code}")
    if len(r.content) > MAX_BYTES:
        raise SourceError(f"{url} is larger than 100 MB")
    return r


# ------------------------------------------------------------------------------------------ source types


class Connector:
    def __init__(self, cfg: dict[str, Any], secret: str | None):
        self.cfg, self.secret = cfg or {}, secret

    def items(self) -> list[Item]:  # pragma: no cover - interface
        raise NotImplementedError

    def fetch(self, item: Item) -> bytes:  # pragma: no cover - interface
        raise NotImplementedError

    def ping(self) -> dict[str, Any]:
        n = len(self.items())
        return {"ok": True, "items": n}


class UrlConnector(Connector):
    def items(self):
        urls = [u.strip() for u in (self.cfg.get("urls") or []) if str(u).strip()]
        if not urls:
            raise SourceError("add at least one URL")
        for u in urls:
            check_url(u)
        return [Item(key=u, name="", ref=u) for u in urls]

    def fetch(self, item):
        r = _get(item.ref)
        item.name = _name_for(item.ref, r.headers.get("content-type", ""))
        item.etag = r.headers.get("etag")
        return r.content


class SitemapConnector(UrlConnector):
    def items(self):
        root = self.cfg.get("url")
        if not root:
            raise SourceError("sitemap sources need url (…/sitemap.xml)")
        host = urlparse(root).hostname
        include = re.compile(self.cfg["include"]) if self.cfg.get("include") else None
        limit = int(self.cfg.get("max_pages", 200))
        seen, pages, queue = set(), [], [root]
        while queue and len(seen) < 20:
            sm = queue.pop(0)
            if sm in seen:
                continue
            seen.add(sm)
            try:
                tree = ET.fromstring(_get(sm).content)
            except ET.ParseError as e:
                raise SourceError(f"{sm} is not a valid sitemap: {e}") from e
            tag = tree.tag.split("}")[-1]
            locs = [e.text.strip() for e in tree.iter() if e.tag.split("}")[-1] == "loc" and e.text]
            if tag == "sitemapindex":
                queue.extend(locs)
                continue
            for loc in locs:
                if urlparse(loc).hostname != host or (include and not include.search(loc)):
                    continue
                pages.append(loc)
                if len(pages) >= limit:
                    break
        return [Item(key=u, name="", ref=u) for u in dict.fromkeys(pages)]


class S3SourceConnector(Connector):
    def _client(self):
        try:
            import boto3
        except ImportError as e:
            raise SourceError("S3 sources need boto3: pip install \"orrery[s3]\"") from e
        return boto3.client("s3", endpoint_url=self.cfg.get("endpoint_url") or None, region_name=self.cfg.get("region") or None,
                            aws_access_key_id=self.cfg.get("access_key_id") or None, aws_secret_access_key=self.secret or None)

    def items(self):
        bucket, prefix = self.cfg.get("bucket"), self.cfg.get("prefix", "")
        if not bucket:
            raise SourceError("s3 sources need bucket")
        out = []
        try:
            for page in self._client().get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
                for o in page.get("Contents", []):
                    key = o["Key"]
                    if key.endswith("/") or PurePath(key).suffix.lower() not in SUPPORTED or o.get("Size", 0) > MAX_BYTES:
                        continue
                    out.append(Item(key=key, name=re.sub(r"[^\w.\-]+", "_", key)[-180:], etag=str(o.get("ETag", "")).strip('"'),
                                    ref=key))
        except Exception as e:  # noqa: BLE001 - botocore errors
            raise SourceError(f"S3 listing failed: {type(e).__name__}: {e}") from e
        return out

    def fetch(self, item):
        try:
            return self._client().get_object(Bucket=self.cfg["bucket"], Key=item.ref)["Body"].read()
        except Exception as e:  # noqa: BLE001
            raise SourceError(f"S3 download of {item.ref} failed: {type(e).__name__}") from e


class SharePointConnector(Connector):
    """Microsoft Graph: client-credentials token → site → drive → folder (recursive) → files."""

    def __init__(self, cfg, secret):
        super().__init__(cfg, secret)
        self.graph = (self.cfg.get("graph_base") or "https://graph.microsoft.com/v1.0").rstrip("/")
        self.login = (self.cfg.get("login_base") or "https://login.microsoftonline.com").rstrip("/")
        self._token: str | None = None

    def _auth(self) -> dict[str, str]:
        if self._token is None:
            for k in ("tenant_id", "client_id", "site"):
                if not self.cfg.get(k):
                    raise SourceError(f"sharepoint sources need {k}")
            if not self.secret:
                raise SourceError("sharepoint sources need the app's client secret (secret_ref)")
            scope = self.cfg.get("scope") or "https://graph.microsoft.com/.default"
            url = f"{self.login}/{self.cfg['tenant_id']}/oauth2/v2.0/token"
            check_url(url)
            try:
                r = net.post(url, data={"grant_type": "client_credentials", "client_id": self.cfg["client_id"],
                                        "client_secret": self.secret, "scope": scope}, timeout=30)
            except httpx.HTTPError as e:
                raise SourceError(f"cannot reach Microsoft Entra ID: {type(e).__name__}") from e
            if r.status_code != 200:
                raise SourceError(f"token request failed: {r.json().get('error_description', r.text[:200]) if r.text else r.status_code}")
            self._token = r.json()["access_token"]
        return {"Authorization": f"Bearer {self._token}"}

    def _json(self, url: str) -> dict[str, Any]:
        return _get(url, self._auth()).json()

    def _drive(self) -> str:
        site = self._json(f"{self.graph}/sites/{self.cfg['site']}")
        drives = self._json(f"{self.graph}/sites/{site['id']}/drives").get("value", [])
        want = self.cfg.get("drive") or "Documents"
        d = next((x for x in drives if x.get("name") == want), None) or (drives[0] if drives and not self.cfg.get("drive") else None)
        if d is None:
            raise SourceError(f"document library '{want}' not found (have: {[x.get('name') for x in drives]})")
        return d["id"]

    def items(self):
        drive = self._drive()
        folder = (self.cfg.get("folder") or "").strip("/")
        start = f"{self.graph}/drives/{drive}/root" + (f":/{quote(folder)}:" if folder else "") + "/children"
        out, queue = [], [(start, folder)]
        while queue and len(out) < 5000:
            url, path = queue.pop(0)
            while url:
                page = self._json(url)
                for it in page.get("value", []):
                    p = f"{path}/{it['name']}".strip("/")
                    if "folder" in it:
                        queue.append((f"{self.graph}/drives/{drive}/items/{it['id']}/children", p))
                    elif "file" in it and PurePath(it["name"]).suffix.lower() in SUPPORTED and it.get("size", 0) <= MAX_BYTES:
                        out.append(Item(key=it["id"], name=re.sub(r"[^\w.\-]+", "_", p)[-180:], etag=it.get("eTag") or it.get("cTag"),
                                        ref={"drive": drive, "id": it["id"], "url": it.get("@microsoft.graph.downloadUrl")}))
                url = page.get("@odata.nextLink")
        return out

    def fetch(self, item):
        if item.ref.get("url"):  # pre-authenticated, short-lived download URL
            return _get(item.ref["url"]).content
        return _get(f"{self.graph}/drives/{item.ref['drive']}/items/{item.ref['id']}/content", self._auth()).content


CONNECTORS = {"urls": UrlConnector, "sitemap": SitemapConnector, "s3": S3SourceConnector, "sharepoint": SharePointConnector}


def connector(src: KBSource, secret: str | None) -> Connector:
    if src.type not in CONNECTORS:
        raise SourceError(f"unknown source type '{src.type}'")
    return CONNECTORS[src.type](src.config or {}, secret)


def _secret(db, src: KBSource, project_id: str) -> str | None:
    from ..secrets_store import resolve_secret

    try:
        return resolve_secret(db, src.secret_ref, project_id) if src.secret_ref else None
    except (KeyError, ValueError) as e:
        raise SourceError(str(e)) from e


# ------------------------------------------------------------------------------------------ sync


def sync_source(source_id: str) -> dict[str, Any]:
    """Synchronise one source. Runs outside any long transaction; short sessions record the outcome."""
    from . import knowledge

    t0 = time.time()
    with session_scope() as db:
        src = db.get(KBSource, source_id)
        kb = db.get(KnowledgeBase, src.kb_id)
        secret = _secret(db, src, kb.project_id)
        src.last_status, src.last_sync_at = "running", utcnow()
        kb_id, source_tag = kb.id, f"source:{src.id}"
        existing = {(d.meta or {}).get("source_key"): (d.id, d.digest, (d.meta or {}).get("etag"))
                    for d in db.execute(select(KBDocument).where(KBDocument.kb_id == kb.id, KBDocument.source == source_tag,
                                                                 KBDocument.status != "removed")).scalars()}
        conn = connector(src, secret)
    result = {"added": 0, "updated": 0, "removed": 0, "unchanged": 0, "failed": 0, "errors": []}
    try:
        items = conn.items()
    except SourceError as e:
        with session_scope() as db:
            src = db.get(KBSource, source_id)
            src.last_status, src.last_result = "failed", {**result, "errors": [str(e)]}
        return {**result, "errors": [str(e)], "status": "failed"}
    seen = set()
    for it in items:
        seen.add(it.key)
        old = existing.get(it.key)
        if old and it.etag and old[2] == it.etag:
            result["unchanged"] += 1
            continue
        try:
            data = conn.fetch(it)
        except SourceError as e:
            result["failed"] += 1
            result["errors"].append(str(e))
            continue
        from ..storage import sha256_bytes

        digest = sha256_bytes(data)
        if old and old[1] == digest:
            result["unchanged"] += 1
            continue
        name = it.name if PurePath(it.name).suffix.lower() in SUPPORTED else it.name + ".txt"
        with session_scope() as db:
            kb = db.get(KnowledgeBase, kb_id)
            try:
                knowledge.add_document(db, audit.Actor(None, f"kb-source:{source_id}", "system"), kb, name, data,
                                       source=source_tag, meta={"source_key": it.key, "etag": it.etag, "source_type": conn.__class__.__name__})
            except knowledge.KnowledgeError as e:
                result["failed"] += 1
                result["errors"].append(f"{name}: {e}")
                continue
            if old:
                prev = db.get(KBDocument, old[0])
                prev.status = "removed"
                result["updated"] += 1
            else:
                result["added"] += 1
    with session_scope() as db:
        for key, (doc_id, _, _) in existing.items():
            if key not in seen:
                d = db.get(KBDocument, doc_id)
                if d and d.status != "removed":
                    d.status = "removed"
                    result["removed"] += 1
        src = db.get(KBSource, source_id)
        result["errors"] = result["errors"][:20]
        result["duration_s"] = round(time.time() - t0, 2)
        result["items"] = len(items)
        src.last_status = "failed" if result["failed"] and not (result["added"] or result["updated"] or result["unchanged"]) else "ok"
        src.last_result = result
    return {**result, "status": "ok"}


def refresh(kb_id: str, *, source_ids: list[str] | None = None, build: bool = True, actor_name: str = "system") -> dict[str, Any]:
    """Sync the knowledge base's sources; build a new version when anything changed."""
    from . import knowledge

    with session_scope() as db:
        ids = [s.id for s in db.execute(select(KBSource).where(KBSource.kb_id == kb_id, KBSource.enabled.is_(True))).scalars()
               if not source_ids or s.id in source_ids]
    results = {sid: sync_source(sid) for sid in ids}
    changed = sum(r.get("added", 0) + r.get("updated", 0) + r.get("removed", 0) for r in results.values())
    built = None
    if build and changed:
        with session_scope() as db:
            kb = db.get(KnowledgeBase, kb_id)
            try:
                v = knowledge.start_build(db, audit.Actor(None, actor_name, "system"), kb)
                built = v.version
            except knowledge.KnowledgeError as e:
                log.warning("refresh of %s could not start a build: %s", kb_id, e)
    with session_scope() as db:
        kb = db.get(KnowledgeBase, kb_id)
        audit.record(db, audit.Actor(None, actor_name, "system"), "knowledge_base.refreshed", "knowledge_base", kb_id,
                     project_id=kb.project_id, details={"changed": changed, "build": built,
                                                        "sources": {k: {x: v.get(x) for x in ("added", "updated", "removed", "failed")}
                                                                    for k, v in results.items()}})
    return {"changed": changed, "build_version": built, "sources": results}


def refresh_async(kb_id: str, **kw) -> None:
    def run():
        time.sleep(0.2)  # let the request that queued it commit
        try:
            refresh(kb_id, **kw)
        except Exception:  # noqa: BLE001
            log.exception("knowledge base refresh %s failed", kb_id)
    POOL.submit(run)


def describe(src: KBSource) -> dict[str, Any]:
    cfg = dict(src.config or {})
    return {"id": src.id, "kb_id": src.kb_id, "type": src.type, "name": src.name, "config": cfg, "secret_ref": src.secret_ref,
            "enabled": src.enabled, "last_sync_at": src.last_sync_at.isoformat() if src.last_sync_at else None,
            "last_status": src.last_status, "last_result": src.last_result, "created_at": src.created_at.isoformat()}

