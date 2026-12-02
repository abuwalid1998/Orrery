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
import logging
import re
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import Counter, Histogram
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import net
from .api.common import resolve_principal
from .db import session_scope
from .models import Deployment, LLMConnection, LLMRequestLog, ModelVersion, utcnow

router = APIRouter(prefix="/llm/v1", tags=["llm-gateway"])
log = logging.getLogger("orrery.llm")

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


def _map_text(c: Any, fn) -> tuple[Any, int]:
    """Apply fn(text) -> (text, n) to string content or to the text parts of multi-part content."""
    if isinstance(c, str):
        return fn(c)
    if isinstance(c, list):
        total, out = 0, []
        for part in c:
            if isinstance(part, dict) and part.get("type", "text") == "text" and isinstance(part.get("text"), str):
                t, n = fn(part["text"])
                out.append({**part, "text": t})
                total += n
            else:
                out.append(part)
        return out, total
    return c, 0


def apply_guardrails(messages: list[dict[str, Any]], g: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    """Validate and transform messages. Tool calls, tool results and multi-part content are preserved."""
    msgs = [{**m, "role": str(m.get("role", "user"))} for m in messages]
    texts = [content_text(m.get("content")) for m in msgs]
    limit = g.get("max_input_chars")
    if limit and sum(len(t) for t in texts) > int(limit):
        raise GatewayError(400, "input_too_large", f"input exceeds this connection's limit of {int(limit)} characters")
    user_text = " ".join(t for m, t in zip(msgs, texts, strict=True) if m["role"] == "user")
    blocked = [t for t in (g.get("blocked_terms") or []) if t]
    if blocked and any(str(t).lower() in user_text.lower() for t in blocked):
        raise GatewayError(400, "policy_violation", "the request contains a term blocked by this connection's policy")
    if g.get("detect_injection") == "block":
        from .rag.injection import scan

        last_user = next((t for m, t in zip(reversed(msgs), reversed(texts), strict=True) if m["role"] == "user"), "")
        v = scan(last_user)
        if v.flagged:
            raise GatewayError(400, "prompt_injection", "the request looks like a prompt-injection attempt "
                               f"({', '.join(v.findings)}) and was blocked by this connection's policy")
    redactions = 0
    if g.get("redact_pii"):
        for m in msgs:
            m["content"], n = _map_text(m.get("content"), redact)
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


def _endpoint(conn: LLMConnection, key: str | None, path: str) -> tuple[str, dict | None, dict[str, str]]:
    if conn.provider == "azure_openai":
        if not conn.base_url:
            raise GatewayError(500, "misconfigured", "azure_openai connections need base_url")
        return (f"{conn.base_url.rstrip('/')}/openai/deployments/{conn.model}/{path}",
                {"api-version": conn.api_version or "2024-10-21"}, {"api-key": key or ""})
    base = conn.base_url or ("https://api.openai.com/v1" if conn.provider == "openai" else None)
    if not base:
        raise GatewayError(500, "misconfigured", "openai_compatible connections need base_url")
    return f"{base.rstrip('/')}/{path}", None, ({"Authorization": f"Bearer {key}"} if key else {})


def _upstream_error(provider: str, status: int, text: str) -> GatewayError:
    try:
        msg = (json.loads(text).get("error") or {}).get("message") or text[:300]
    except (ValueError, AttributeError):
        msg = text[:300]
    return GatewayError(status if status < 500 else 502, "upstream_error", f"{provider} returned {status}: {msg}",
                        retryable=status in (408, 409, 429) or status >= 500)


def _openai_style(conn: LLMConnection, key: str | None, body: dict[str, Any], path: str = "chat/completions") -> dict:
    url, params, headers = _endpoint(conn, key, path)
    payload = {**body, "model": conn.model, "stream": False}
    payload.pop("user", None)
    payload.pop("stream_options", None)
    try:
        r = net.post(url, json=payload, params=params, headers=headers,
                     timeout=float((conn.defaults or {}).get("timeout_s", 120)))
    except httpx.TimeoutException as e:
        raise GatewayError(504, "upstream_timeout", f"{conn.provider} did not answer in time", retryable=True) from e
    except httpx.HTTPError as e:
        raise GatewayError(502, "upstream_unreachable", f"{conn.provider}: {type(e).__name__}", retryable=True) from e
    if r.status_code >= 400:
        raise _upstream_error(conn.provider, r.status_code, r.text)
    return r.json()


def _sse_events(r: httpx.Response) -> Iterator[dict[str, Any]]:
    for line in r.iter_lines():
        if not line or not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            yield json.loads(data)
        except ValueError:
            continue


def _completion_as_chunks(d: dict[str, Any]) -> Iterator[dict]:
    """A non-streamed chat.completion → the equivalent chunk sequence."""
    base = {"id": d.get("id", ""), "object": "chat.completion.chunk", "model": d.get("model")}
    for ch in d.get("choices") or []:
        msg = ch.get("message") or {}
        delta: dict[str, Any] = {"role": "assistant"}
        if msg.get("content"):
            delta["content"] = msg["content"]
        if msg.get("tool_calls"):
            delta["tool_calls"] = [{**tc, "index": i} for i, tc in enumerate(msg["tool_calls"])]
        yield {**base, "choices": [{"index": ch.get("index", 0), "delta": delta, "finish_reason": None}]}
        yield {**base, "choices": [{"index": ch.get("index", 0), "delta": {}, "finish_reason": ch.get("finish_reason", "stop")}]}
    if d.get("usage"):
        yield {**base, "choices": [], "usage": d["usage"]}


def _stream_openai_compatible(url: str, params, headers, payload: dict[str, Any], timeout: float, provider: str) -> Iterator[dict]:
    """Relay an OpenAI-format SSE stream chunk by chunk. Errors before the first chunk raise GatewayError."""
    try:
        with net.stream("POST", url, json=payload, params=params, headers=headers,
                        timeout=httpx.Timeout(timeout, connect=10)) as r:
            if r.status_code >= 400:
                raise _upstream_error(provider, r.status_code, r.read().decode("utf-8", "replace"))
            if "json" in r.headers.get("content-type", "") and "event-stream" not in r.headers.get("content-type", ""):
                # some OpenAI-compatible servers ignore stream=true and answer with one JSON completion
                yield from _completion_as_chunks(json.loads(r.read() or b"{}"))
                return
            yield from _sse_events(r)
    except httpx.TimeoutException as e:
        raise GatewayError(504, "upstream_timeout", f"{provider} did not answer in time", retryable=True) from e
    except httpx.HTTPError as e:
        raise GatewayError(502, "upstream_unreachable", f"{provider}: {type(e).__name__}", retryable=True) from e


def _stream_openai_style(conn: LLMConnection, key: str | None, body: dict[str, Any]) -> Iterator[dict]:
    url, params, headers = _endpoint(conn, key, "chat/completions")
    payload = {**body, "model": conn.model, "stream": True}
    payload.pop("user", None)
    if conn.provider in ("openai", "azure_openai"):
        payload["stream_options"] = {"include_usage": True}
    else:
        payload.pop("stream_options", None)
    yield from _stream_openai_compatible(url, params, headers, payload, float((conn.defaults or {}).get("timeout_s", 120)),
                                         conn.provider)


# ------------------------------------------------------------------------------------------ Anthropic (official SDK)


def _to_anthropic(msgs: list[dict[str, Any]], body: dict[str, Any]) -> dict[str, Any]:
    """OpenAI chat messages/tools → Anthropic Messages API parameters."""
    system_parts, turns = [], []

    def push(role: str, blocks: list[dict[str, Any]]):
        if not blocks:
            return
        if turns and turns[-1]["role"] == role:  # merge consecutive turns (e.g. several tool results)
            turns[-1]["content"].extend(blocks)
        else:
            turns.append({"role": role, "content": blocks})

    for m in msgs:
        role, c = m["role"], m.get("content")
        if role in ("system", "developer"):
            system_parts.append(content_text(c))
        elif role == "tool":
            push("user", [{"type": "tool_result", "tool_use_id": str(m.get("tool_call_id", "")), "content": content_text(c)}])
        elif role == "assistant":
            blocks: list[dict[str, Any]] = [{"type": "text", "text": content_text(c)}] if content_text(c) else []
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    args = {}
                blocks.append({"type": "tool_use", "id": tc.get("id"), "name": fn.get("name"), "input": args})
            push("assistant", blocks)
        else:
            text = content_text(c)
            if text:
                push("user", [{"type": "text", "text": text}])
    if not turns:
        raise GatewayError(400, "invalid_request", "at least one user message is required")
    out: dict[str, Any] = {"messages": turns}
    if system_parts:
        out["system"] = "\n\n".join(p for p in system_parts if p)
    tools = body.get("tools") or []
    if tools:
        out["tools"] = [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
                         "input_schema": t["function"].get("parameters") or {"type": "object", "properties": {}}}
                        for t in tools if t.get("type", "function") == "function" and t.get("function")]
        tc = body.get("tool_choice")
        if tc == "required":
            out["tool_choice"] = {"type": "any"}
        elif tc == "none":
            out["tool_choice"] = {"type": "none"}
        elif isinstance(tc, dict) and (tc.get("function") or {}).get("name"):
            out["tool_choice"] = {"type": "tool", "name": tc["function"]["name"]}
    stop = body.get("stop")
    if stop:
        out["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)
    return out


ANTHROPIC_FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "refusal": "content_filter",
                    "tool_use": "tool_calls", "pause_turn": "length"}


def _anthropic_client(conn: LLMConnection, key: str | None):
    import anthropic

    base_url = conn.base_url or None
    http_client = anthropic.DefaultHttpxClient(trust_env=not (base_url and net.is_local_url(base_url)))
    return anthropic, anthropic.Anthropic(api_key=key or "missing", base_url=base_url, http_client=http_client,
                                          timeout=float((conn.defaults or {}).get("timeout_s", 600)), max_retries=1)


def _anthropic_kwargs(conn: LLMConnection, msgs: list[dict[str, Any]], body: dict[str, Any]) -> dict[str, Any]:
    d = conn.defaults or {}
    max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or d.get("max_tokens") or DEFAULT_MAX_TOKENS)
    # Sampling parameters (temperature/top_p) are not forwarded: current Claude models reject or ignore them.
    return {"model": conn.model, "max_tokens": max_tokens, **_to_anthropic(msgs, body)}


def _anthropic_errors(anthropic, e: Exception) -> GatewayError:
    if isinstance(e, anthropic.APITimeoutError):
        return GatewayError(504, "upstream_timeout", "anthropic did not answer in time", retryable=True)
    if isinstance(e, anthropic.APIConnectionError):
        return GatewayError(502, "upstream_unreachable", "anthropic: connection failed", retryable=True)
    if isinstance(e, anthropic.APIStatusError):
        return GatewayError(e.status_code if e.status_code < 500 else 502, "upstream_error",
                            f"anthropic returned {e.status_code}: {getattr(e, 'message', str(e))[:300]}",
                            retryable=e.status_code in (408, 409, 429) or e.status_code >= 500)
    raise e


def _anthropic(conn: LLMConnection, key: str | None, msgs: list[dict[str, Any]], body: dict[str, Any]) -> dict:
    """Claude through the official SDK; OpenAI messages/tools in, OpenAI chat.completion out."""
    anthropic, client = _anthropic_client(conn, key)
    kw = _anthropic_kwargs(conn, msgs, body)
    try:
        if (conn.defaults or {}).get("refusal_fallback", True):
            # On a policy decline the API re-runs the request on Anthropic's recommended fallback model.
            resp = client.beta.messages.create(**kw, betas=[ANTHROPIC_FALLBACK_BETA], fallbacks="default")
        else:
            resp = client.messages.create(**kw)
    except anthropic.AnthropicError as e:
        raise _anthropic_errors(anthropic, e) from e
    text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
    tool_calls = [{"id": b.id, "type": "function", "function": {"name": b.name, "arguments": json.dumps(b.input)}}
                  for b in resp.content if getattr(b, "type", "") == "tool_use"]
    message: dict[str, Any] = {"role": "assistant", "content": text or (None if tool_calls else "")}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"id": resp.id, "object": "chat.completion", "created": int(time.time()), "model": resp.model,
            "choices": [{"index": 0, "message": message, "finish_reason": ANTHROPIC_FINISH.get(resp.stop_reason or "", "stop")}],
            "usage": {"prompt_tokens": resp.usage.input_tokens, "completion_tokens": resp.usage.output_tokens,
                      "total_tokens": resp.usage.input_tokens + resp.usage.output_tokens}}


def _stream_anthropic(conn: LLMConnection, key: str | None, msgs: list[dict[str, Any]], body: dict[str, Any]) -> Iterator[dict]:
    anthropic, client = _anthropic_client(conn, key)
    kw = _anthropic_kwargs(conn, msgs, body)
    fallback = (conn.defaults or {}).get("refusal_fallback", True)
    tool_index: dict[int, int] = {}
    try:
        mgr = (client.beta.messages.stream(**kw, betas=[ANTHROPIC_FALLBACK_BETA], fallbacks="default") if fallback
               else client.messages.stream(**kw))
        with mgr as stream:
            for ev in stream:
                t = getattr(ev, "type", "")
                if t == "content_block_start" and getattr(ev.content_block, "type", "") == "tool_use":
                    i = tool_index.setdefault(ev.index, len(tool_index))
                    yield {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": i, "id": ev.content_block.id, "type": "function",
                                                                             "function": {"name": ev.content_block.name, "arguments": ""}}]},
                                        "finish_reason": None}]}
                elif t == "content_block_delta":
                    dt = getattr(ev.delta, "type", "")
                    if dt == "text_delta":
                        yield {"choices": [{"index": 0, "delta": {"content": ev.delta.text}, "finish_reason": None}]}
                    elif dt == "input_json_delta" and ev.index in tool_index:
                        yield {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": tool_index[ev.index],
                                                                                 "function": {"arguments": ev.delta.partial_json}}]},
                                            "finish_reason": None}]}
            final = stream.get_final_message()
    except anthropic.AnthropicError as e:
        raise _anthropic_errors(anthropic, e) from e
    usage = {"prompt_tokens": final.usage.input_tokens, "completion_tokens": final.usage.output_tokens,
             "total_tokens": final.usage.input_tokens + final.usage.output_tokens}
    yield {"model": final.model, "choices": [{"index": 0, "delta": {},
                                              "finish_reason": ANTHROPIC_FINISH.get(final.stop_reason or "", "stop")}],
           "usage": usage}


# ------------------------------------------------------------------------------------------ Orrery deployments


def _instance(db: Session, deployment_name: str) -> tuple[str, float]:
    from .gateway import pick_instance

    dep = db.execute(select(Deployment).where(Deployment.name == deployment_name)).scalar_one_or_none()
    if dep is None or dep.status not in ("running", "degraded"):
        raise GatewayError(503, "unavailable", f"deployment '{deployment_name}' is not running", retryable=True)
    inst = pick_instance(dep)
    if inst is None:
        raise GatewayError(503, "unavailable", "no healthy replica", retryable=True)
    timeout = float((dep.serving or {}).get("timeout_s", 120)) + 1
    db.commit()  # do not hold a transaction across the network call
    return inst["url"], timeout


INTERNAL_KEYS = ("max_tokens", "max_completion_tokens", "temperature", "top_p", "stop")


def _internal(db: Session, deployment_name: str, msgs: list[dict[str, Any]], body: dict[str, Any]) -> dict:
    url, timeout = _instance(db, deployment_name)
    payload = {k: v for k, v in body.items() if k in INTERNAL_KEYS}
    try:
        r = net.post(f"{url}/v1/chat/completions", json={**payload, "messages": msgs}, timeout=timeout)
    except httpx.TimeoutException as e:
        raise GatewayError(504, "upstream_timeout", "model did not answer in time", retryable=True) from e
    except httpx.HTTPError as e:
        raise GatewayError(502, "upstream_unreachable", type(e).__name__, retryable=True) from e
    if r.status_code >= 400:
        raise _upstream_error("model server", r.status_code, r.text)
    return r.json()


def _stream_internal(db: Session, deployment_name: str, msgs: list[dict[str, Any]], body: dict[str, Any]) -> Iterator[dict]:
    url, timeout = _instance(db, deployment_name)
    payload = {**{k: v for k, v in body.items() if k in INTERNAL_KEYS}, "messages": msgs, "stream": True}
    yield from _stream_openai_compatible(f"{url}/v1/chat/completions", None, {}, payload, timeout, "model server")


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


def _check_tools(conn: LLMConnection, body: dict[str, Any]) -> None:
    if (body.get("tools") or body.get("functions")) and conn.provider in ("orrery", "rag"):
        raise GatewayError(400, "unsupported", f"tool calling is not available on {conn.provider} routes")
    if body.get("functions"):
        raise GatewayError(400, "unsupported", "the legacy `functions` parameter is not supported; use `tools`")


def _upstream_body(conn: LLMConnection, body: dict[str, Any]) -> dict[str, Any]:
    d = conn.defaults or {}
    upstream = {k: v for k, v in body.items() if k not in ("model", "messages", "stream", "stream_options")}
    if "max_tokens" not in upstream and "max_completion_tokens" not in upstream and d.get("max_tokens"):
        upstream["max_tokens"] = d["max_tokens"]
    if "temperature" not in upstream and d.get("temperature") is not None:
        upstream["temperature"] = d["temperature"]
    return upstream


def _call(db: Session, conn: LLMConnection, msgs: list[dict[str, Any]], body: dict[str, Any]) -> dict:
    _check_tools(conn, body)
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
    return _openai_style(conn, key, {**_upstream_body(conn, body), "messages": msgs})


def stream_target(db: Session, conn: LLMConnection, msgs: list[dict[str, Any]], body: dict[str, Any]) -> Iterator[dict]:
    """OpenAI-format chunks from any route; the last chunk may carry usage and Orrery extras."""
    _check_tools(conn, body)
    if conn.provider == "rag":
        from .services.knowledge import KnowledgeError, rag_stream

        try:
            yield from rag_stream(db, conn, msgs, body)
        except KnowledgeError as e:
            raise GatewayError(503, "knowledge_unavailable", str(e)) from e
        return
    if conn.provider == "orrery":
        yield from _stream_internal(db, conn.model, msgs, body)
        return
    key = _secret(db, conn)
    db.commit()
    if conn.provider == "anthropic":
        yield from _stream_anthropic(conn, key, msgs, body)
        return
    yield from _stream_openai_style(conn, key, {**_upstream_body(conn, body), "messages": msgs})


def _cost(conn: LLMConnection, usage: dict[str, Any]) -> float:
    p = conn.pricing or {}
    return round(usage.get("prompt_tokens", 0) / 1e6 * float(p.get("input_per_mtok", 0))
                 + usage.get("completion_tokens", 0) / 1e6 * float(p.get("output_per_mtok", 0)), 8)


# ------------------------------------------------------------------------------------------ chat endpoint


def _oai_error(status: int, code: str, message: str, request_id: str | None = None) -> tuple[int, dict[str, Any]]:
    return status, {"error": {"message": message, "type": code, "code": code, "request_id": request_id}}


@dataclass
class Plan:
    request_id: str
    conn: LLMConnection
    chain: list[LLMConnection]
    actor: str
    body: dict[str, Any]
    messages: list[dict[str, Any]]


def prepare(raw: bytes, auth: str | None, cookies: dict[str, str], host: str) -> Plan | tuple[int, dict[str, Any]]:
    """Parse, authenticate, resolve the route, rate-limit. Shared by streaming and non-streaming calls."""
    from .gateway import _FakeRequest

    request_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    try:
        body = json.loads(raw or b"null")
    except ValueError:
        return _oai_error(400, "invalid_json", "request body must be valid JSON")
    if not isinstance(body, dict) or not isinstance(body.get("model"), str):
        return _oai_error(400, "invalid_request", "`model` is required")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
        return _oai_error(400, "invalid_request", "`messages` must be a non-empty list of {role, content}")
    with session_scope() as db:
        req = _FakeRequest(auth, cookies, host)
        actor = resolve_principal(req, db, "inference") or resolve_principal(req, db, "management")  # type: ignore[arg-type]
        if actor is None:
            return _oai_error(401, "unauthenticated", "a valid Orrery API key with the `inference` scope is required")
        conn = resolve_target(db, body["model"])
        if conn is None or not conn.enabled:
            return _oai_error(404, "model_not_found", f"no LLM connection or text-generation deployment named '{body['model']}'")
        scoped = getattr(actor, "api_key_project", None)
        if scoped and conn.project_id and scoped != conn.project_id:
            return _oai_error(403, "forbidden", "API key is scoped to a different project")
        key_id = getattr(actor, "api_key_id", None) or actor.id
        if _rate_limited(f"{conn.name}:{key_id}", conn.rate_limit_rpm):
            return _oai_error(429, "rate_limited", f"rate limit of {conn.rate_limit_rpm} requests/minute exceeded")
        chain = [conn]
        if conn.fallback:
            fb = resolve_target(db, conn.fallback)
            if fb is not None and fb.enabled and fb.name != conn.name:
                chain.append(fb)
        return Plan(request_id, conn, chain, actor.name or "unknown", body, messages)


def _log(plan: Plan, served: LLMConnection, *, status: int, err: GatewayError | None, usage: dict[str, Any], cost: float,
         ms: float, redactions: int, fallback_used: bool, finish: str | None, model: str | None, msgs: list[dict[str, Any]],
         answer: str, quality: dict[str, Any] | None, ttft_ms: float | None, streamed: bool) -> None:
    conn = plan.conn
    log_payloads = bool((served.guardrails or {}).get("log_payloads"))
    with session_scope() as db:
        db.add(LLMRequestLog(
            connection_id=conn.id, connection_name=conn.name, served_by=served.name, project_id=conn.project_id,
            actor=plan.actor, request_id=plan.request_id, provider=served.provider, upstream_model=model or served.model,
            status=status, error=err.message if err else None, prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0), cost_usd=cost, latency_ms=round(ms, 2),
            redactions=redactions, fallback_used=fallback_used, finish_reason=finish, quality=quality or None,
            ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None, streamed=streamed,
            payload={"messages": [{**m, "content": content_text(m.get("content"))} for m in msgs[-6:]], "response": answer[:4000]}
            if log_payloads and status == 200 else None))
    LLM_REQS.labels(conn.name, str(status)).inc()
    LLM_LAT.labels(conn.name).observe(ms / 1000)
    if usage:
        LLM_TOKENS.labels(conn.name, "prompt").inc(int(usage.get("prompt_tokens") or 0))
        LLM_TOKENS.labels(conn.name, "completion").inc(int(usage.get("completion_tokens") or 0))


def chat_sync(raw: bytes, auth: str | None, cookies: dict[str, str], host: str) -> tuple[int, dict[str, Any]]:
    plan = prepare(raw, auth, cookies, host)
    if not isinstance(plan, Plan):
        return plan
    t0 = time.perf_counter()
    served, fallback_used, redactions, status, data, err = plan.conn, False, 0, 500, {}, None
    msgs: list[dict[str, Any]] = []
    for i, target in enumerate(plan.chain):
        try:
            with session_scope() as db:
                msgs, redactions = apply_guardrails(plan.messages, target.guardrails or {})
                data = _call(db, target, msgs, plan.body)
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
    answer = content_text((choice.get("message") or {}).get("content"))
    extras = {k: data.pop(k) for k in ("citations", "retrieval", "quality") if k in data}
    _log(plan, served, status=status, err=err, usage=usage, cost=cost, ms=ms, redactions=redactions,
         fallback_used=fallback_used, finish=choice.get("finish_reason"), model=data.get("model"), msgs=msgs,
         answer=answer, quality=extras.get("quality"), ttft_ms=None, streamed=False)
    if status != 200:
        return _oai_error(status, err.code if err else "error", err.message if err else "upstream error", plan.request_id)
    out = {**data, "id": plan.request_id, "object": "chat.completion", "model": plan.conn.name}
    out["orrery"] = {"request_id": plan.request_id, "served_by": served.name, "provider": served.provider,
                     "upstream_model": data.get("model"), "fallback_used": fallback_used, "redactions": redactions,
                     "latency_ms": round(ms, 2), "cost_usd": cost, **extras}
    return 200, out


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


def stream_response(plan: Plan) -> Iterator[str]:
    """Server-sent events. Fallback to the next route happens only before the first chunk; usage is logged at the end."""
    t0 = time.perf_counter()
    created = int(time.time())
    base = {"id": plan.request_id, "object": "chat.completion.chunk", "created": created, "model": plan.conn.name}
    served, fallback_used, redactions, err = plan.conn, False, 0, None
    parts: list[str] = []
    usage: dict[str, Any] = {}
    finish, model, extras, ttft = None, None, {}, None
    msgs: list[dict[str, Any]] = []
    started = False
    for i, target in enumerate(plan.chain):
        try:
            with session_scope() as db:
                msgs, redactions = apply_guardrails(plan.messages, target.guardrails or {})
                for chunk in stream_target(db, target, msgs, plan.body):
                    if "orrery" in chunk:
                        extras.update(chunk.pop("orrery"))
                    usage = chunk.get("usage") or usage
                    model = chunk.get("model") or model
                    for ch in chunk.get("choices") or []:
                        delta = ch.get("delta") or {}
                        if delta.get("content"):
                            parts.append(delta["content"])
                            if ttft is None:
                                ttft = (time.perf_counter() - t0) * 1000
                        finish = ch.get("finish_reason") or finish
                    if not chunk.get("choices"):
                        continue
                    started = True
                    served, fallback_used = target, i > 0
                    yield "data: " + json.dumps({**base, "choices": chunk["choices"]}) + "\n\n"
            err = None
            break
        except GatewayError as e:
            err = e
            if started or not e.retryable:
                break
        except Exception as e:  # noqa: BLE001 - never leave the client hanging
            log.exception("stream failed")
            err = GatewayError(502, "stream_error", f"{type(e).__name__}: {e}")
            break
    ms = (time.perf_counter() - t0) * 1000
    answer = "".join(parts)
    status = 200 if err is None else err.status
    if status == 200 and not usage:
        prompt_text = " ".join(content_text(m.get("content")) for m in msgs)
        usage = {"prompt_tokens": _estimate_tokens(prompt_text), "completion_tokens": _estimate_tokens(answer), "estimated": True}
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    cost = float(extras.pop("_cost", None) or (_cost(served, usage) if usage else 0.0)) if status == 200 else 0.0
    _log(plan, served, status=status, err=err, usage=usage, cost=cost, ms=ms, redactions=redactions,
         fallback_used=fallback_used, finish=finish, model=model, msgs=msgs, answer=answer,
         quality=extras.get("quality"), ttft_ms=ttft, streamed=True)
    if err is not None:
        yield "data: " + json.dumps({"error": {"message": err.message, "type": err.code, "code": err.code,
                                               "request_id": plan.request_id}}) + "\n\n"
    else:
        yield "data: " + json.dumps({**base, "choices": [], "usage": usage, "orrery": {
            "request_id": plan.request_id, "served_by": served.name, "provider": served.provider, "upstream_model": model,
            "fallback_used": fallback_used, "redactions": redactions, "latency_ms": round(ms, 2),
            "ttft_ms": round(ttft, 2) if ttft is not None else None, "cost_usd": cost, **extras}}) + "\n\n"
    yield "data: [DONE]\n\n"


@router.post("/chat/completions")
async def chat_completions(request: Request):
    import anyio

    raw = await request.body()
    args = (raw, request.headers.get("authorization"), dict(request.cookies), request.client.host if request.client else "")
    try:
        stream = bool(json.loads(raw or b"{}").get("stream"))
    except (ValueError, AttributeError):
        stream = False
    if stream:
        plan = await anyio.to_thread.run_sync(prepare, *args)
        if not isinstance(plan, Plan):
            return JSONResponse(status_code=plan[0], content=plan[1])
        # a sync generator: Starlette iterates it in the threadpool, so blocking I/O never stalls the event loop
        return StreamingResponse(stream_response(plan), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Request-ID": plan.request_id})
    status, data = await anyio.to_thread.run_sync(chat_sync, *args)
    return JSONResponse(status_code=status, content=data)


class FeedbackIn(BaseModel):
    request_id: str
    rating: str | int = Field(description="'up' / 'down', or 1–5")
    comment: str | None = Field(None, max_length=2000)


def _feedback_sync(body: FeedbackIn, auth, cookies, host) -> tuple[int, dict[str, Any]]:
    from .gateway import _FakeRequest

    score = {"up": 1, "down": -1, "+1": 1, "-1": -1}.get(str(body.rating).lower())
    if score is None:
        try:
            n = int(body.rating)
        except (TypeError, ValueError):
            return _oai_error(400, "invalid_rating", "rating must be 'up', 'down' or 1-5")
        if not 1 <= n <= 5:
            return _oai_error(400, "invalid_rating", "rating must be 'up', 'down' or 1-5")
        score = 1 if n >= 4 else -1 if n <= 2 else 0
    with session_scope() as db:
        req = _FakeRequest(auth, cookies, host)
        actor = resolve_principal(req, db, "inference") or resolve_principal(req, db, "management")  # type: ignore[arg-type]
        if actor is None:
            return _oai_error(401, "unauthenticated", "authentication required")
        row = db.execute(select(LLMRequestLog).where(LLMRequestLog.request_id == body.request_id)).scalars().first()
        if row is None:
            return _oai_error(404, "not_found", "no LLM request with that id")
        scoped = getattr(actor, "api_key_project", None)
        if scoped and row.project_id and scoped != row.project_id:
            return _oai_error(403, "forbidden", "API key is scoped to a different project")
        row.feedback_score, row.feedback_comment, row.feedback_at = score, body.comment, utcnow()
        return 200, {"ok": True, "request_id": row.request_id, "score": score}


@router.post("/feedback")
async def feedback(body: FeedbackIn, request: Request):
    """End-user feedback on an answer (thumbs up/down or 1–5), linked to the request id from the response."""
    import anyio

    status, data = await anyio.to_thread.run_sync(_feedback_sync, body, request.headers.get("authorization"),
                                                  dict(request.cookies), request.client.host if request.client else "")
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
