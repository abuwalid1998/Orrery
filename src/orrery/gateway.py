"""Inference Gateway — the stable developer-facing surface (spec §5.2 B, §3.7, §3.10).

    POST /inference/v1/deployments/{name}/predict    online inference
    POST /inference/v1/deployments/{name}/batch      file in → predictions file out
    POST /inference/v1/deployments/{name}/feedback   delayed ground-truth labels
    GET  /inference/v1/deployments/{name}/health     readiness of the deployment
    GET  /inference/v1/deployments/{name}/openapi.json  contract-generated OpenAPI

Logically separate from the management API (can run as its own process: ``orrery gateway``).
Shadow traffic is mirrored asynchronously and can never alter or delay the primary response.
"""

from __future__ import annotations

import hashlib
import io
import itertools
import random
import threading
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import jsonschema
from fastapi import APIRouter, Depends, File, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from prometheus_client import Counter, Histogram
from sqlalchemy import select
from sqlalchemy.orm import Session

from .api.common import resolve_principal
from .config import get_settings
from .db import get_db, session_scope
from .models import Deployment, Feedback, ModelVersion, PredictionLog, ShadowTest

router = APIRouter(prefix="/inference/v1", tags=["inference"])

REQS = Counter("orrery_inference_requests_total", "Inference requests through the gateway",
               ["deployment", "status", "role"])
LAT = Histogram("orrery_inference_latency_seconds", "Gateway end-to-end latency", ["deployment"],
                buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10))
SHADOW_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="orrery-shadow")
_http = httpx.Client(timeout=30, limits=httpx.Limits(max_connections=200, max_keepalive_connections=50))
_rr = defaultdict(itertools.count)
_validators: dict[str, jsonschema.Draft202012Validator] = {}
_rate: dict[str, list[float]] = defaultdict(list)
_rate_lock = threading.Lock()


def error(status: int, code: str, message: str, details: Any = None, request_id: str | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, headers={"X-Request-ID": request_id or ""},
                        content={"error": {"code": code, "message": message, "details": details, "request_id": request_id}})


def mask(value: Any, fields: set[str], drop: set[str] | None = None) -> Any:
    """Tokenise sensitive fields (stable SHA-256 prefix) and drop excluded ones."""
    drop = drop or set()
    if isinstance(value, list):
        return [mask(v, fields, drop) for v in value]
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k in drop:
                continue
            out[k] = ("tok_" + hashlib.sha256(str(v).encode()).hexdigest()[:12]) if k.lower() in fields and v is not None else v
        return out
    return value


def pick_instance(dep: Deployment, revision: int | None = None) -> dict[str, Any] | None:
    insts = [i for i in (dep.instances or []) if i.get("url") and i.get("healthy", True)
             and (revision is None or i.get("revision") == revision)]
    if not insts:
        insts = [i for i in (dep.instances or []) if i.get("url") and (revision is None or i.get("revision") == revision)]
    if not insts:
        return None
    return insts[next(_rr[f"{dep.id}:{revision}"]) % len(insts)]


def _validator(dep: Deployment) -> jsonschema.Draft202012Validator:
    key = f"{dep.id}:{dep.contract.get('contract_version')}"
    if key not in _validators:
        _validators[key] = jsonschema.Draft202012Validator(dep.contract["request_schema"])
    return _validators[key]


def _contract_errors(dep: Deployment, body: Any) -> list[dict[str, Any]]:
    errs = []
    for e in sorted(_validator(dep).iter_errors(body), key=lambda e: list(e.path)):
        # Surface the most specific failure for oneOf (single record vs batch)
        ctx = e.context or []
        best = sorted(ctx, key=lambda c: -len(list(c.path)))[0] if ctx else e
        path = [str(p) for p in list(e.path) + list(best.path) if p != "inputs"]
        errs.append({"field": ".".join(path) or None, "message": best.message})
        if len(errs) >= 20:
            break
    return errs


def _rate_limited(key: str, rps: float | None) -> bool:
    if not rps:
        return False
    now = time.monotonic()
    with _rate_lock:
        q = [t for t in _rate[key] if now - t < 1.0]
        if len(q) >= rps:
            _rate[key] = q
            return True
        q.append(now)
        _rate[key] = q
    return False


def _log(db: Session, dep: Deployment, *, request_id: str, revision: int, mv_id: str | None, role: str, latency_ms: float,
         status: int, inputs: Any, outputs: Any, error_msg: str | None = None, shadow_test_id: str | None = None) -> None:
    s = get_settings()
    capture = s.capture_payloads and random.random() <= s.payload_sample_rate
    fields = {f.lower() for f in s.mask_fields}
    db.add(PredictionLog(deployment_id=dep.id, revision=revision, model_version_id=mv_id, request_id=request_id, role=role,
                         shadow_test_id=shadow_test_id, latency_ms=latency_ms, status_code=status,
                         error=(error_msg or "")[:500] or None,
                         inputs=mask(inputs, fields) if capture else None,
                         outputs=outputs if capture else None))


def _mirror(st_id: str, shadow_dep_id: str, body: dict[str, Any], request_id: str) -> None:
    """Runs on the shadow pool with its own DB session and resource budget."""
    try:
        with session_scope() as db:
            st = db.get(ShadowTest, st_id)
            shadow = db.get(Deployment, shadow_dep_id)
            if st is None or shadow is None or st.status != "running":
                return
            inst = pick_instance(shadow)
            # Excluded fields never leave the primary path; masked fields are tokenised in stored telemetry.
            payload = {"inputs": mask(body["inputs"], set(), set(st.excluded_fields)), "request_id": request_id}
            stored_inputs = mask(payload["inputs"], {f.lower() for f in st.masked_fields})
            t0 = time.perf_counter()
            status, out, err = 503, None, "no healthy shadow replica"
            if inst is not None:
                try:
                    r = _http.post(f"{inst['url']}/v1/predict", json=payload,
                                   timeout=(shadow.serving or {}).get("timeout_s", 30))
                    status = r.status_code
                    data = r.json()
                    out, err = data.get("outputs"), (data.get("error") or {}).get("message")
                except httpx.HTTPError as e:
                    err = str(e)
            ms = (time.perf_counter() - t0) * 1000
            REQS.labels(shadow.name, str(status), "shadow").inc()
            _log(db, shadow, request_id=request_id, revision=shadow.current_revision, mv_id=shadow.model_version_id,
                 role="shadow", latency_ms=ms, status=status, inputs=stored_inputs, outputs=out, error_msg=err,
                 shadow_test_id=st.id)
            max_req = (st.stop_conditions or {}).get("max_requests")
            if max_req:
                n = db.query(PredictionLog).filter(PredictionLog.shadow_test_id == st.id).count()
                if n + 1 >= int(max_req):
                    st.status = "stopped"
    except Exception:  # noqa: BLE001 - shadow failures must never surface to callers
        pass


def route_prediction(db: Session, dep: Deployment, body: dict[str, Any], actor_role: str = "primary"
                     ) -> tuple[int, dict[str, Any]]:
    request_id = str(body.get("request_id") or f"req_{uuid.uuid4().hex[:20]}")
    body["request_id"] = request_id
    t0 = time.perf_counter()
    errs = _contract_errors(dep, body)
    role = "primary" if actor_role in ("primary", "gateway") else actor_role
    if errs:
        _log(db, dep, request_id=request_id, revision=dep.current_revision, mv_id=dep.model_version_id, role=role,
             latency_ms=(time.perf_counter() - t0) * 1000, status=422, inputs=body.get("inputs"), outputs=None,
             error_msg="contract_violation")
        REQS.labels(dep.name, "422", role).inc()
        return 422, {"error": {"code": "contract_violation", "message": "request does not match the deployment contract",
                               "details": errs, "request_id": request_id}}
    revision, mv_id = dep.current_revision, dep.model_version_id
    st = dep.strategy or {}
    if st.get("type") == "canary" and random.random() * 100 >= float(st.get("weight", 10)):
        from .models import DeploymentRevision

        revision = st["baseline_revision"]
        base = db.execute(select(DeploymentRevision).where(DeploymentRevision.deployment_id == dep.id,
                                                           DeploymentRevision.revision == revision)).scalar_one_or_none()
        mv_id = base.model_version_id if base else None
    elif st.get("type") == "canary":
        role = "canary" if role == "primary" else role
    tried: set[str] = set()
    status, data = 503, {"error": {"code": "unavailable", "message": "no healthy replica available", "request_id": request_id}}
    for _ in range(max(1, len(dep.instances or []))):
        inst = pick_instance(dep, revision)
        if inst is None or inst["url"] in tried:
            break
        tried.add(inst["url"])
        try:
            r = _http.post(f"{inst['url']}/v1/predict", json={"inputs": body["inputs"], "request_id": request_id},
                           timeout=float((dep.serving or {}).get("timeout_s", 30)) + 1)
            status, data = r.status_code, r.json()
            break
        except httpx.TimeoutException:
            status, data = 504, {"error": {"code": "timeout", "message": "inference timed out", "request_id": request_id}}
            break
        except httpx.HTTPError:
            continue  # try the next replica
    ms = (time.perf_counter() - t0) * 1000
    _log(db, dep, request_id=request_id, revision=revision, mv_id=mv_id, role=role, latency_ms=ms, status=status,
         inputs=body.get("inputs"), outputs=data.get("outputs"), error_msg=(data.get("error") or {}).get("message"))
    REQS.labels(dep.name, str(status), role).inc()
    LAT.labels(dep.name).observe(ms / 1000)
    if status == 200 and role in ("primary", "canary"):
        for test in db.execute(select(ShadowTest).where(ShadowTest.primary_deployment_id == dep.id,
                                                        ShadowTest.status == "running")).scalars():
            if random.random() <= test.sample_rate:
                SHADOW_POOL.submit(_mirror, test.id, test.shadow_deployment_id, dict(body), request_id)
    if status != 200:
        err = data.get("error") or {"code": "upstream_error", "message": str(data)[:300]}
        err["request_id"] = request_id
        return status, {"error": err}
    mv = db.get(ModelVersion, mv_id) if mv_id else None
    return 200, {"deployment": dep.name, "model_version": str(mv.version) if mv else data.get("model_version"),
                 "revision": revision, "request_id": request_id, "outputs": data.get("outputs"),
                 "latency_ms": round(ms, 3)}


def _deployment(db: Session, name: str) -> Deployment | None:
    return db.execute(select(Deployment).where(Deployment.name == name,
                                               Deployment.status.in_(["running", "degraded", "deploying"]))).scalar_one_or_none()


def _authorize(request: Request, db: Session, dep: Deployment) -> JSONResponse | None:
    if not dep.auth_required:
        return None
    actor = resolve_principal(request, db, "inference") or resolve_principal(request, db, "management")
    if actor is None:
        return error(401, "unauthenticated", "a valid API key with the `inference` scope is required")
    restricted = getattr(actor, "api_key_project", None)
    if restricted and restricted != dep.project_id:
        return error(403, "forbidden", "API key is scoped to a different project")
    return None


def _predict_sync(name: str, raw: bytes, auth_header: str | None, cookies: dict[str, str], client_host: str,
                  header_request_id: str | None) -> tuple[int, dict[str, Any], dict[str, str]]:
    """All DB work for an online prediction, on a worker thread with its own short-lived session."""
    import json

    with session_scope() as db:
        dep = _deployment(db, name)
        if dep is None:
            return 404, _body(404, "not_found", f"no active deployment named '{name}'"), {}
        denied = _authorize_raw(auth_header, cookies, client_host, db, dep)
        if denied:
            return denied[0], denied[1], {}
        if len(raw) > int(dep.contract.get("max_payload_bytes", 5 * 1024 * 1024)):
            return 413, _body(413, "payload_too_large", "request exceeds the deployment's max payload size"), {}
        try:
            body = json.loads(raw or b"null")
        except ValueError:
            return 400, _body(400, "invalid_json", "request body must be valid JSON"), {}
        if not isinstance(body, dict):
            return 422, _body(422, "contract_violation", "body must be a JSON object with an `inputs` field"), {}
        key = auth_header or client_host or "anon"
        if _rate_limited(f"{dep.id}:{hashlib.sha256(key.encode()).hexdigest()[:16]}",
                         (dep.serving or {}).get("rate_limit_rps")):
            return 429, _body(429, "rate_limited", "rate limit exceeded; retry with backoff"), {}
        if header_request_id and "request_id" not in body:
            body["request_id"] = header_request_id
        status, data = route_prediction(db, dep, body)
        headers = {"X-Request-ID": data.get("request_id") or (data.get("error") or {}).get("request_id") or ""}
        if status == 200:
            headers |= {"X-Orrery-Model-Version": str(data["model_version"]), "X-Orrery-Revision": str(data["revision"]),
                        "X-Orrery-Contract": str(dep.contract.get("contract_version"))}
        return status, data, headers


def _body(status: int, code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "details": None, "request_id": None}}


class _FakeRequest:
    """Minimal request facade so principal resolution can run off the event loop."""

    def __init__(self, auth: str | None, cookies: dict[str, str], host: str):
        self.headers = {"authorization": auth} if auth else {}
        self.cookies = cookies
        self.client = type("C", (), {"host": host})()


def _authorize_raw(auth, cookies, host, db: Session, dep: Deployment) -> tuple[int, dict[str, Any]] | None:
    if not dep.auth_required:
        return None
    req = _FakeRequest(auth, cookies, host)
    actor = resolve_principal(req, db, "inference") or resolve_principal(req, db, "management")  # type: ignore[arg-type]
    if actor is None:
        return 401, _body(401, "unauthenticated", "a valid API key with the `inference` scope is required")
    restricted = getattr(actor, "api_key_project", None)
    if restricted and restricted != dep.project_id:
        return 403, _body(403, "forbidden", "API key is scoped to a different project")
    return None


@router.post("/deployments/{name}/predict")
async def predict(name: str, request: Request):
    import anyio

    raw = await request.body()
    status, data, headers = await anyio.to_thread.run_sync(
        _predict_sync, name, raw, request.headers.get("authorization"), dict(request.cookies),
        request.client.host if request.client else "", request.headers.get("x-request-id"))
    return JSONResponse(status_code=status, content=data, headers=headers)


@router.get("/deployments/{name}/health")
def health(name: str, db: Session = Depends(get_db, scope="function")):
    dep = _deployment(db, name)
    if dep is None:
        return error(404, "not_found", f"no active deployment named '{name}'")
    healthy = [i for i in dep.instances or [] if i.get("healthy", True)]
    body = {"deployment": name, "status": dep.status, "healthy_replicas": len(healthy),
            "replicas": len(dep.instances or []), "contract_version": dep.contract.get("contract_version")}
    return JSONResponse(status_code=200 if healthy else 503, content=body)


@router.get("/deployments/{name}/openapi.json")
def deployment_openapi(name: str, db: Session = Depends(get_db, scope="function")):
    dep = _deployment(db, name)
    if dep is None:
        return error(404, "not_found", f"no active deployment named '{name}'")
    c = dep.contract
    return {
        "openapi": "3.1.0",
        "info": {"title": f"{name} inference API", "version": c.get("contract_version", "1"),
                 "description": "Generated by Orrery from the deployment's registered serving contract."},
        "servers": [{"url": get_settings().public_url}],
        "components": {"securitySchemes": {"bearer": {"type": "http", "scheme": "bearer"}},
                       "schemas": {"PredictRequest": c["request_schema"], "PredictResponse": c["response_schema"],
                                   "Error": c["error_schema"]}},
        "security": [{"bearer": []}] if dep.auth_required else [],
        "paths": {
            f"/inference/v1/deployments/{name}/predict": {"post": {
                "operationId": "predict",
                "requestBody": {"required": True, "content": {"application/json": {
                    "schema": {"$ref": "#/components/schemas/PredictRequest"}}}},
                "responses": {
                    "200": {"description": "Prediction", "content": {"application/json": {
                        "schema": {"$ref": "#/components/schemas/PredictResponse"}}}},
                    **{str(code): {"description": desc, "content": {"application/json": {
                        "schema": {"$ref": "#/components/schemas/Error"}}}}
                       for code, desc in [(400, "Invalid JSON"), (401, "Unauthenticated"), (413, "Payload too large"),
                                          (422, "Contract violation"), (429, "Rate limited"), (503, "Unavailable"),
                                          (504, "Timeout")]},
                }}},
            f"/inference/v1/deployments/{name}/health": {"get": {"operationId": "health",
                                                                  "responses": {"200": {"description": "Healthy"}}}},
        },
    }


@router.post("/deployments/{name}/feedback")
async def feedback(name: str, request: Request, db: Session = Depends(get_db, scope="function")):
    """Ground truth for earlier predictions: {"request_id": "...", "label": ...} or a list of them."""
    dep = _deployment(db, name)
    if dep is None:
        return error(404, "not_found", f"no active deployment named '{name}'")
    denied = _authorize(request, db, dep)
    if denied:
        return denied
    body = await request.json()
    items = body if isinstance(body, list) else [body]
    n = 0
    for it in items:
        if isinstance(it, dict) and it.get("request_id") is not None and "label" in it:
            db.add(Feedback(deployment_id=dep.id, request_id=str(it["request_id"]), label=it["label"]))
            n += 1
    return {"accepted": n}


@router.post("/deployments/{name}/batch")
async def batch(name: str, request: Request, file: UploadFile = File(...), output: str = "csv",
                db: Session = Depends(get_db, scope="function")):
    """Batch inference: upload CSV/JSONL/Parquet → download predictions (inputs + outputs)."""
    import pandas as pd

    from .data.connectors import detect_format, read_file

    dep = _deployment(db, name)
    if dep is None:
        return error(404, "not_found", f"no active deployment named '{name}'")
    denied = _authorize(request, db, dep)
    if denied:
        return denied
    try:
        df = read_file(io.BytesIO(await file.read()), detect_format(file.filename or "input.csv"))
    except Exception as e:  # noqa: BLE001
        return error(400, "unreadable_input", str(e))
    chunk = int(dep.contract.get("max_batch_size", 1000))
    outputs: list[Any] = []
    import anyio

    for start in range(0, len(df), chunk):
        part = df.iloc[start:start + chunk]
        records = [{k: (None if pd.isna(v) else v) for k, v in r.items()} for r in part.to_dict(orient="records")]
        status, data = await anyio.to_thread.run_sync(
            lambda recs=records, s=start: route_prediction(db, dep, {"inputs": recs, "request_id": f"batch-{uuid.uuid4().hex[:10]}-{s}"},
                                                           actor_role="batch"))
        if status != 200:
            return JSONResponse(status_code=status, content=data | {"failed_at_row": start})
        outputs.extend(data["outputs"])
    out = df.copy()
    out["prediction"] = [o.get("prediction") for o in outputs]
    if outputs and "score" in outputs[0]:
        out["score"] = [o.get("score") for o in outputs]
    buf = io.BytesIO()
    if output == "jsonl":
        out.to_json(buf, orient="records", lines=True)
        media = "application/x-ndjson"
    else:
        out.to_csv(buf, index=False)
        media = "text/csv"
    return Response(buf.getvalue(), media_type=media,
                    headers={"Content-Disposition": f'attachment; filename="{name}-predictions.{output}"'})
