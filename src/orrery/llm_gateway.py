"""LLM Gateway — one OpenAI-compatible endpoint for every language model the organisation uses.

    GET  /llm/v1/models               connections + fine-tuned text-generation deployments the caller may use
    POST /llm/v1/chat/completions     OpenAI chat format in and out (``stream: true`` → server-sent events)
    POST /llm/v1/embeddings           pass-through for providers that offer embeddings

Any OpenAI SDK works by pointing ``base_url`` at ``http://<orrery>/llm/v1`` and using an Orrery API key (scope
``inference``). The ``model`` field selects a *connection*:

    provider            upstream
    openai              api.openai.com (or base_url)
    azure_openai        {base_url}/openai/deployments/{model}?api-version=…
    anthropic           Claude via the official ``anthropic`` SDK (server-side refusal fallback on by default)
    openai_compatible   vLLM, Ollama, LM Studio, TGI, llama.cpp server, hosted OpenAI-compatible APIs
    orrery              a model fine-tuned and deployed in Orrery (also addressable directly by deployment name)
    rag                 retrieval-augmented: search a knowledge base, ground the prompt, answer through another route
                        and return citations (``orrery.citations``)

Every call passes through the same controls: authentication, project scoping, per-connection rate limits,
guardrails (PII redaction, blocked terms, input size, enforced system prompt), fallback to another connection on
upstream failure, and a usage log with tokens, cost and latency. Provider keys stay in the secret store; callers
never see them. Prompts and responses are not stored unless a connection opts in (``guardrails.log_payloads``).
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from collections import defaultdict
from typing import Any

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import Counter, Histogram
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import net
from .api.common import resolve_principal
from .db import session_scope
from .models import Deployment, LLMConnection, LLMRequestLog, ModelVersion

router = APIRouter(prefix="/llm/v1", tags=["llm-gateway"])

PROVIDERS = ("openai", "azure_openai", "anthropic", "openai_compatible", "orrery", "rag")
LLM_REQS = Counter("orrery_llm_requests_total", "LLM gateway requests", ["connection", "status"])
LLM_TOKENS = Counter("orrery_llm_tokens_total", "LLM tokens through the gateway", ["connection", "kind"])
LLM_LAT = Histogram("orrery_llm_latency_seconds", "LLM gateway latency", ["connection"],
                    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120))
ANTHROPIC_FALLBACK_BETA = "server-side-fallback-2026-07-01"
DEFAULT_MAX_TOKENS = 16000

_rate: dict[str, list[float]] = defaultdict(list)
_rate_lock = threading.Lock()

PII = {
    "EMAIL": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "IBAN": re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,4})?\b"),
    "CARD": re.compile(r"\b(?:\d[ -]?){12,18}\d\b"),
    "PHONE": re.compile(r"(?<!\w)\+?\d[\d ().-]{7,}\d(?!\w)"),
}


class GatewayError(Exception):
    def __init__(self, status: int, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.status, self.code, self.message, self.retryable = status, code, message, retryable


def _err(status: int, code: str, message: str, request_id: str | None = None) -> JSONResponse:
    # OpenAI-style error envelope, so OpenAI SDKs raise the matching exception types
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": code, "code": code,
                                                               "request_id": request_id}})


# ------------------------------------------------------------------------------------------ guardrails


def _luhn(digits: str) -> bool:
    d = [int(c) for c in digits if c.isdigit()]
    if not 13 <= len(d) <= 19:
        return False
    s = 0
    for i, n in enumerate(reversed(d)):
        if i % 2:
            n *= 2
            n -= 9 if n > 9 else 0
        s += n
    return s % 10 == 0


def redact(text: str) -> tuple[str, int]:
    count = 0

    def sub(kind):
        def f(m):
            nonlocal count
            if kind == "CARD" and not _luhn(m.group(0)):
                return m.group(0)
            if kind == "PHONE" and sum(c.isdigit() for c in m.group(0)) < 9:
                return m.group(0)
            count += 1
            return f"[{kind}]"
        return f

    for kind in ("EMAIL", "IBAN", "CARD", "PHONE"):
        text = PII[kind].sub(sub(kind), text)
    return text, count


def content_text(c: Any) -> str:
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type", "text") == "text")
    return "" if c is None else str(c)


def apply_guardrails(messages: list[dict[str, Any]], g: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    msgs = [{"role": str(m.get("role", "user")), "content": content_text(m.get("content"))} for m in messages]
    limit = g.get("max_input_chars")
    if limit and sum(len(m["content"]) for m in msgs) > int(limit):
        raise GatewayError(400, "input_too_large", f"input exceeds this connection's limit of {int(limit)} characters")
    blocked = [t for t in (g.get("blocked_terms") or []) if t]
    if blocked:
        user_text = " ".join(m["content"] for m in msgs if m["role"] == "user").lower()
        hit = next((t for t in blocked if str(t).lower() in user_text), None)
        if hit:
            raise GatewayError(400, "policy_violation", "the request contains a term blocked by this connection's policy")
    redactions = 0
    if g.get("redact_pii"):
        for m in msgs:
            m["content"], n = redact(m["content"])
            redactions += n
    if g.get("system_prompt"):
        msgs = [{"role": "system", "content": str(g["system_prompt"])}, *msgs]
    return msgs, redactions


def _rate_limited(key: str, rpm: int | None) -> bool:
    if not rpm:
        return False
    now = time.monotonic()
    with _rate_lock:
        window = [t for t in _rate[key] if now - t < 60]
        if len(window) >= int(rpm):
            _rate[key] = window
            return True
        window.append(now)
        _rate[key] = window
    return False


# ------------------------------------------------------------------------------------------ providers


def _secret(db: Session, conn: LLMConnection) -> str | None:
    from .secrets_store import resolve_secret

    try:
        return resolve_secret(db, conn.secret_ref, conn.project_id)
    except (KeyError, ValueError) as e:
        raise GatewayError(500, "credential_error", f"connection '{conn.name}': {e}") from e


def _openai_style(conn: LLMConnection, key: str | None, body: dict[str, Any], path: str = "chat/completions") -> dict:
    if conn.provider == "azure_openai":
        if not conn.base_url:
            raise GatewayError(500, "misconfigured", "azure_openai connections need base_url")
        url = f"{conn.base_url.rstrip('/')}/openai/deployments/{conn.model}/{path}"
        params = {"api-version": conn.api_version or "2024-10-21"}
        headers = {"api-key": key or ""}
    else:
        base = conn.base_url or ("https://api.openai.com/v1" if conn.provider == "openai" else None)
        if not base:
            raise GatewayError(500, "misconfigured", "openai_compatible connections need base_url")
        url, params = f"{base.rstrip('/')}/{path}", None
        headers = {"Authorization": f"Bearer {key}"} if key else {}
    payload = {**body, "model": conn.model, "stream": False}
    payload.pop("user", None)
    try:
        r = net.post(url, json=payload, params=params, headers=headers,
                     timeout=float((conn.defaults or {}).get("timeout_s", 120)))
    except httpx.TimeoutException as e:
        raise GatewayError(504, "upstream_timeout", f"{conn.provider} did not answer in time", retryable=True) from e
    except httpx.HTTPError as e:
        raise GatewayError(502, "upstream_unreachable", f"{conn.provider}: {type(e).__name__}", retryable=True) from e
    if r.status_code >= 400:
        try:
            msg = (r.json().get("error") or {}).get("message") or r.text[:300]
        except ValueError:
            msg = r.text[:300]
        raise GatewayError(r.status_code if r.status_code < 500 else 502, "upstream_error",
                           f"{conn.provider} returned {r.status_code}: {msg}",
                           retryable=r.status_code in (408, 409, 429) or r.status_code >= 500)
    return r.json()


def _anthropic(conn: LLMConnection, key: str | None, msgs: list[dict[str, Any]], body: dict[str, Any]) -> dict:
    """Claude through the official SDK; OpenAI messages in, OpenAI chat.completion out."""
    import anthropic

    system = "\n\n".join(m["content"] for m in msgs if m["role"] in ("system", "developer"))
    turns = [{"role": "assistant" if m["role"] == "assistant" else "user", "content": m["content"]}
             for m in msgs if m["role"] not in ("system", "developer") and m["content"]]
    if not turns:
        raise GatewayError(400, "invalid_request", "at least one user message is required")
    d = conn.defaults or {}
    max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or d.get("max_tokens") or DEFAULT_MAX_TOKENS)
    base_url = conn.base_url or None
    http_client = anthropic.DefaultHttpxClient(trust_env=not (base_url and net.is_local_url(base_url)))
    client = anthropic.Anthropic(api_key=key or "missing", base_url=base_url, http_client=http_client,
                                 timeout=float(d.get("timeout_s", 600)), max_retries=1)
    kw: dict[str, Any] = {"model": conn.model, "max_tokens": max_tokens, "messages": turns}
    if system:
        kw["system"] = system
    stop = body.get("stop")
    if stop:
        kw["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)
    # Sampling parameters (temperature/top_p) are not forwarded: current Claude models reject or ignore them.
    try:
        if d.get("refusal_fallback", True):
            # On a policy decline the API re-runs the request on Anthropic's recommended fallback model.
            resp = client.beta.messages.create(**kw, betas=[ANTHROPIC_FALLBACK_BETA], fallbacks="default")
        else:
            resp = client.messages.create(**kw)
    except anthropic.APITimeoutError as e:
        raise GatewayError(504, "upstream_timeout", "anthropic did not answer in time", retryable=True) from e
    except anthropic.APIConnectionError as e:
        raise GatewayError(502, "upstream_unreachable", "anthropic: connection failed", retryable=True) from e
    except anthropic.APIStatusError as e:
        raise GatewayError(e.status_code if e.status_code < 500 else 502, "upstream_error",
                           f"anthropic returned {e.status_code}: {getattr(e, 'message', str(e))[:300]}",
                           retryable=e.status_code in (408, 409, 429) or e.status_code >= 500) from e
    text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
    finish = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "refusal": "content_filter",
              "tool_use": "tool_calls", "pause_turn": "length"}.get(resp.stop_reason or "", "stop")
    if resp.stop_reason == "refusal":
        text = text or ""
    return {"id": resp.id, "object": "chat.completion", "created": int(time.time()), "model": resp.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
            "usage": {"prompt_tokens": resp.usage.input_tokens, "completion_tokens": resp.usage.output_tokens,
                      "total_tokens": resp.usage.input_tokens + resp.usage.output_tokens}}


def _internal(db: Session, deployment_name: str, msgs: list[dict[str, Any]], body: dict[str, Any]) -> dict:
    from .gateway import pick_instance

    dep = db.execute(select(Deployment).where(Deployment.name == deployment_name)).scalar_one_or_none()
    if dep is None or dep.status not in ("running", "degraded"):
        raise GatewayError(503, "unavailable", f"deployment '{deployment_name}' is not running", retryable=True)
    inst = pick_instance(dep)
    if inst is None:
        raise GatewayError(503, "unavailable", "no healthy replica", retryable=True)
    db.commit()  # do not hold a transaction across the network call
    payload = {k: v for k, v in body.items() if k in ("max_tokens", "max_completion_tokens", "temperature", "top_p", "stop")}
    try:
        r = net.post(f"{inst['url']}/v1/chat/completions", json={**payload, "messages": msgs},
                     timeout=float((dep.serving or {}).get("timeout_s", 120)) + 1)
    except httpx.TimeoutException as e:
        raise GatewayError(504, "upstream_timeout", "model did not answer in time", retryable=True) from e
    except httpx.HTTPError as e:
        raise GatewayError(502, "upstream_unreachable", type(e).__name__, retryable=True) from e
    if r.status_code >= 400:
        msg = ((r.json() or {}).get("error") or {}).get("message", r.text[:300]) if r.headers.get("content-type", "").startswith("application/json") else r.text[:300]
        raise GatewayError(r.status_code if r.status_code < 500 else 502, "upstream_error", msg, retryable=r.status_code >= 500)
    return r.json()


# ------------------------------------------------------------------------------------------ routing


def _is_llm_deployment(db: Session, dep: Deployment) -> bool:
    mv = db.get(ModelVersion, dep.model_version_id)
    return bool(mv and mv.framework == "transformers")


def resolve_target(db: Session, name: str) -> LLMConnection | None:
    conn = db.execute(select(LLMConnection).where(LLMConnection.name == name)).scalar_one_or_none()
    if conn is not None:
        return conn
    dep = db.execute(select(Deployment).where(Deployment.name == name)).scalar_one_or_none()
    if dep is not None and _is_llm_deployment(db, dep):
        # implicit connection for a fine-tuned deployment (not persisted)
        return LLMConnection(id=None, name=name, provider="orrery", model=name, project_id=dep.project_id,
                             defaults={}, guardrails={}, pricing={}, enabled=True)
    return None


def _call(db: Session, conn: LLMConnection, msgs: list[dict[str, Any]], body: dict[str, Any]) -> dict:
    if conn.provider == "rag":
        from .services.knowledge import KnowledgeError, rag_call

        try:
            return rag_call(db, conn, msgs, body)
        except KnowledgeError as e:
            raise GatewayError(503, "knowledge_unavailable", str(e)) from e
    if conn.provider == "orrery":
        return _internal(db, conn.model, msgs, body)
    key = _secret(db, conn)
    db.commit()
    if conn.provider == "anthropic":
        return _anthropic(conn, key, msgs, body)
    d = conn.defaults or {}
    upstream = {k: v for k, v in body.items() if k not in ("model", "messages", "stream", "stream_options")}
    if "max_tokens" not in upstream and "max_completion_tokens" not in upstream and d.get("max_tokens"):
        upstream["max_tokens"] = d["max_tokens"]
    if "temperature" not in upstream and d.get("temperature") is not None:
        upstream["temperature"] = d["temperature"]
    return _openai_style(conn, key, {**upstream, "messages": msgs})


def _cost(conn: LLMConnection, usage: dict[str, Any]) -> float:
    p = conn.pricing or {}
    return round(usage.get("prompt_tokens", 0) / 1e6 * float(p.get("input_per_mtok", 0))
                 + usage.get("completion_tokens", 0) / 1e6 * float(p.get("output_per_mtok", 0)), 8)


def chat_sync(raw: bytes, auth: str | None, cookies: dict[str, str], host: str) -> tuple[int, dict[str, Any]]:
    from .gateway import _FakeRequest

    request_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    try:
        body = json.loads(raw or b"null")
    except ValueError:
        return 400, {"error": {"message": "request body must be valid JSON", "type": "invalid_json", "code": "invalid_json"}}
    if not isinstance(body, dict) or not isinstance(body.get("model"), str):
        return 400, {"error": {"message": "`model` is required", "type": "invalid_request", "code": "invalid_request"}}
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
        return 400, {"error": {"message": "`messages` must be a non-empty list of {role, content}",
                               "type": "invalid_request", "code": "invalid_request"}}
    if body.get("tools") or body.get("functions"):
        return 400, {"error": {"message": "tool/function calling is not supported by the gateway yet",
                               "type": "unsupported", "code": "unsupported"}}
    with session_scope() as db:
        req = _FakeRequest(auth, cookies, host)
        actor = resolve_principal(req, db, "inference") or resolve_principal(req, db, "management")  # type: ignore[arg-type]
        if actor is None:
            return 401, {"error": {"message": "a valid Orrery API key with the `inference` scope is required",
                                   "type": "unauthenticated", "code": "unauthenticated"}}
        conn = resolve_target(db, body["model"])
        if conn is None or not conn.enabled:
            return 404, {"error": {"message": f"no LLM connection or text-generation deployment named '{body['model']}'",
                                   "type": "model_not_found", "code": "model_not_found"}}
        scoped = getattr(actor, "api_key_project", None)
        if scoped and conn.project_id and scoped != conn.project_id:
            return 403, {"error": {"message": "API key is scoped to a different project", "type": "forbidden",
                                   "code": "forbidden"}}
        key_id = getattr(actor, "api_key_id", None) or actor.id
        if _rate_limited(f"{conn.name}:{key_id}", conn.rate_limit_rpm):
            return 429, {"error": {"message": f"rate limit of {conn.rate_limit_rpm} requests/minute exceeded",
                                   "type": "rate_limited", "code": "rate_limited"}}
        t0 = time.perf_counter()
        chain, served, fallback_used, redactions = [conn], conn, False, 0
        if conn.fallback:
            fb = resolve_target(db, conn.fallback)
            if fb is not None and fb.enabled and fb.name != conn.name:
                chain.append(fb)
        status, data, err = 500, {}, None
        msgs: list[dict[str, Any]] = []
        for i, target in enumerate(chain):
            try:
                msgs, redactions = apply_guardrails(messages, target.guardrails or {})
                data = _call(db, target, msgs, body)
                status, served, fallback_used, err = 200, target, i > 0, None
                break
            except GatewayError as e:
                status, err = e.status, e
                if not e.retryable:
                    break
        ms = (time.perf_counter() - t0) * 1000
        usage = (data.get("usage") or {}) if status == 200 else {}
        cost = float(data.pop("_cost", None) or (_cost(served, usage) if usage else 0.0)) if status == 200 else 0.0
        choice = (data.get("choices") or [{}])[0] if status == 200 else {}
        log_payloads = bool((served.guardrails or {}).get("log_payloads"))
        db.add(LLMRequestLog(
            connection_id=conn.id, connection_name=conn.name, served_by=served.name, project_id=conn.project_id,
            actor=actor.name, request_id=request_id, provider=served.provider, upstream_model=data.get("model") or served.model,
            status=status, error=err.message if err else None, prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0), cost_usd=cost,
            latency_ms=round(ms, 2), redactions=redactions, fallback_used=fallback_used,
            finish_reason=choice.get("finish_reason"),
            payload={"messages": msgs[-6:], "response": content_text((choice.get("message") or {}).get("content"))[:4000]}
            if log_payloads and status == 200 else None))
        LLM_REQS.labels(conn.name, str(status)).inc()
        LLM_LAT.labels(conn.name).observe(ms / 1000)
        if usage:
            LLM_TOKENS.labels(conn.name, "prompt").inc(int(usage.get("prompt_tokens") or 0))
            LLM_TOKENS.labels(conn.name, "completion").inc(int(usage.get("completion_tokens") or 0))
        if status != 200:
            return status, {"error": {"message": err.message if err else "upstream error", "type": err.code if err else "error",
                                      "code": err.code if err else "error", "request_id": request_id}}
        extras = {k: data.pop(k) for k in ("citations", "retrieval") if k in data}
        out = {**data, "id": data.get("id") or request_id, "object": "chat.completion", "model": conn.name}
        out["orrery"] = {"request_id": request_id, "served_by": served.name, "provider": served.provider,
                         "upstream_model": data.get("model"), "fallback_used": fallback_used, "redactions": redactions,
                         "latency_ms": round(ms, 2), "cost_usd": cost, **extras}
        return 200, out


def _sse(resp: dict[str, Any]):
    base = {"id": resp["id"], "object": "chat.completion.chunk", "created": resp.get("created", int(time.time())),
            "model": resp["model"]}
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    yield "data: " + json.dumps({**base, "choices": [{"index": 0, "delta": {"role": "assistant",
                                                                            "content": msg.get("content", "")},
                                                      "finish_reason": None}]}) + "\n\n"
    yield "data: " + json.dumps({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason")}],
                                 "usage": resp.get("usage")}) + "\n\n"
    yield "data: [DONE]\n\n"


@router.post("/chat/completions")
async def chat_completions(request: Request):
    import anyio

    raw = await request.body()
    status, data = await anyio.to_thread.run_sync(
        chat_sync, raw, request.headers.get("authorization"), dict(request.cookies),
        request.client.host if request.client else "")
    try:
        stream = bool(json.loads(raw or b"{}").get("stream"))
    except (ValueError, AttributeError):
        stream = False
    if status == 200 and stream:
        return StreamingResponse(_sse(data), media_type="text/event-stream")
    return JSONResponse(status_code=status, content=data)


def _models_sync(auth, cookies, host) -> tuple[int, dict[str, Any]]:
    from .gateway import _FakeRequest

    with session_scope() as db:
        req = _FakeRequest(auth, cookies, host)
        actor = resolve_principal(req, db, "inference") or resolve_principal(req, db, "management")  # type: ignore[arg-type]
        if actor is None:
            return 401, {"error": {"message": "authentication required", "type": "unauthenticated", "code": "unauthenticated"}}
        scoped = getattr(actor, "api_key_project", None)
        data = []
        for c in db.execute(select(LLMConnection).where(LLMConnection.enabled.is_(True))).scalars():
            if scoped and c.project_id and c.project_id != scoped:
                continue
            data.append({"id": c.name, "object": "model", "owned_by": c.provider, "upstream_model": c.model,
                         "description": c.description})
        names = {d["id"] for d in data}
        for dep in db.execute(select(Deployment).where(Deployment.status.in_(["running", "degraded"]))).scalars():
            if dep.name in names or (scoped and dep.project_id != scoped) or not _is_llm_deployment(db, dep):
                continue
            data.append({"id": dep.name, "object": "model", "owned_by": "orrery", "upstream_model": dep.name,
                         "description": "fine-tuned model deployed in Orrery"})
        return 200, {"object": "list", "data": data}


@router.get("/models")
async def list_models(request: Request):
    import anyio

    status, data = await anyio.to_thread.run_sync(_models_sync, request.headers.get("authorization"),
                                                  dict(request.cookies), request.client.host if request.client else "")
    return JSONResponse(status_code=status, content=data)


def _embeddings_sync(raw: bytes, auth, cookies, host) -> tuple[int, dict[str, Any]]:
    from .gateway import _FakeRequest

    try:
        body = json.loads(raw or b"null")
    except ValueError:
        return 400, {"error": {"message": "invalid JSON", "type": "invalid_json", "code": "invalid_json"}}
    with session_scope() as db:
        req = _FakeRequest(auth, cookies, host)
        actor = resolve_principal(req, db, "inference") or resolve_principal(req, db, "management")  # type: ignore[arg-type]
        if actor is None:
            return 401, {"error": {"message": "authentication required", "type": "unauthenticated", "code": "unauthenticated"}}
        conn = db.execute(select(LLMConnection).where(LLMConnection.name == str(body.get("model")))).scalar_one_or_none()
        if conn is None or not conn.enabled:
            return 404, {"error": {"message": f"no LLM connection named '{body.get('model')}'", "type": "model_not_found",
                                   "code": "model_not_found"}}
        if conn.provider not in ("openai", "azure_openai", "openai_compatible"):
            return 400, {"error": {"message": f"{conn.provider} connections do not offer embeddings", "type": "unsupported",
                                   "code": "unsupported"}}
        scoped = getattr(actor, "api_key_project", None)
        if scoped and conn.project_id and scoped != conn.project_id:
            return 403, {"error": {"message": "API key is scoped to a different project", "type": "forbidden", "code": "forbidden"}}
        t0 = time.perf_counter()
        key = _secret(db, conn)
        db.commit()
        try:
            data = _openai_style(conn, key, {k: v for k, v in body.items() if k != "model"}, path="embeddings")
            status, err = 200, None
        except GatewayError as e:
            data, status, err = {}, e.status, e
        usage = data.get("usage") or {}
        db.add(LLMRequestLog(connection_id=conn.id, connection_name=conn.name, served_by=conn.name,
                             project_id=conn.project_id, actor=actor.name, request_id=f"emb-{uuid.uuid4().hex[:20]}",
                             provider=conn.provider, upstream_model=conn.model, status=status,
                             error=err.message if err else None, prompt_tokens=int(usage.get("prompt_tokens") or 0),
                             cost_usd=_cost(conn, usage) if usage else 0.0,
                             latency_ms=round((time.perf_counter() - t0) * 1000, 2), finish_reason="embeddings"))
        if err:
            return status, {"error": {"message": err.message, "type": err.code, "code": err.code}}
        return 200, {**data, "model": conn.name}


@router.post("/embeddings")
async def embeddings(request: Request):
    import anyio

    raw = await request.body()
    status, data = await anyio.to_thread.run_sync(_embeddings_sync, raw, request.headers.get("authorization"),
                                                  dict(request.cookies), request.client.host if request.client else "")
    return JSONResponse(status_code=status, content=data)
