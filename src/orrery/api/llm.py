"""LLM connections (gateway routes), usage analytics and integration snippets."""

from __future__ import annotations

import time
from datetime import timedelta
from typing import Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import audit
from ..db import get_db
from ..llm_gateway import PROVIDERS
from ..models import Deployment, LLMConnection, LLMRequestLog, utcnow
from .common import ApiError, current_actor, fetch, project_for, require_admin, serialize

router = APIRouter(tags=["llm"])

PROVIDER_INFO = {
    "openai": {"title": "OpenAI", "needs": ["secret_ref"], "example_model": "gpt-4.1-mini",
               "note": "base_url defaults to https://api.openai.com/v1"},
    "azure_openai": {"title": "Azure OpenAI", "needs": ["base_url", "secret_ref"], "example_model": "my-gpt-deployment",
                     "note": "model = your Azure deployment name; base_url = https://<resource>.openai.azure.com"},
    "anthropic": {"title": "Anthropic (Claude)", "needs": ["secret_ref"], "example_model": "claude-opus-5-5",
                  "note": "Uses the official Anthropic SDK. Server-side refusal fallback is on by default "
                          "(defaults.refusal_fallback=false to disable). temperature/top_p are not forwarded."},
    "openai_compatible": {"title": "OpenAI-compatible server", "needs": ["base_url"], "example_model": "llama3.1:8b",
                          "note": "vLLM, Ollama (http://localhost:11434/v1), LM Studio, TGI, llama.cpp, hosted APIs"},
    "rag": {"title": "Knowledge base (RAG)", "needs": ["defaults.llm"], "example_model": "<knowledge base id>",
            "note": "retrieves from a knowledge base and answers through another route with citations "
                    "(defaults: llm, top_k, mode, min_score, prompt, max_context_chars)"},
    "orrery": {"title": "Orrery deployment", "needs": [], "example_model": "my-finetuned-llm",
               "note": "a text-generation model fine-tuned and deployed in Orrery (model = deployment name)"},
}


class ConnectionIn(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,119}$", description="the `model` name callers use")
    provider: str
    model: str
    project_id: str | None = None
    base_url: str | None = None
    api_version: str | None = None
    secret_ref: str | None = Field(None, description="secret:// reference holding the provider API key")
    description: str | None = None
    defaults: dict[str, Any] = Field(default_factory=dict, description="max_tokens, temperature, timeout_s, refusal_fallback")
    guardrails: dict[str, Any] = Field(default_factory=dict,
                                       description="redact_pii, blocked_terms, max_input_chars, system_prompt, log_payloads")
    pricing: dict[str, Any] = Field(default_factory=dict, description="input_per_mtok, output_per_mtok (USD)")
    rate_limit_rpm: int | None = Field(None, ge=1)
    fallback: str | None = None
    enabled: bool = True


class ConnectionPatch(BaseModel):
    model: str | None = None
    base_url: str | None = None
    api_version: str | None = None
    secret_ref: str | None = None
    description: str | None = None
    defaults: dict[str, Any] | None = None
    guardrails: dict[str, Any] | None = None
    pricing: dict[str, Any] | None = None
    rate_limit_rpm: int | None = None
    fallback: str | None = None
    enabled: bool | None = None


def _validate(db: Session, c: LLMConnection) -> None:
    if c.provider not in PROVIDERS:
        raise ApiError(400, "invalid_provider", f"provider must be one of {list(PROVIDERS)}")
    if c.secret_ref and not c.secret_ref.startswith("secret://"):
        raise ApiError(400, "secret_in_config", "store the provider key as a secret and reference it as secret://<name>")
    if c.provider in ("azure_openai", "openai_compatible") and not c.base_url:
        raise ApiError(400, "base_url_required", f"{c.provider} connections need base_url")
    if c.provider in ("openai", "azure_openai", "anthropic") and not c.secret_ref:
        raise ApiError(400, "secret_required", f"{c.provider} connections need secret_ref (the provider API key)")
    if c.provider == "orrery":
        dep = db.execute(select(Deployment).where(Deployment.name == c.model)).scalar_one_or_none()
        if dep is None:
            raise ApiError(400, "unknown_deployment", f"no Orrery deployment named '{c.model}'")
    if c.provider == "rag":
        from ..llm_gateway import resolve_target
        from ..models import KnowledgeBase

        if db.get(KnowledgeBase, c.model) is None:
            raise ApiError(400, "unknown_knowledge_base", "for rag routes, model must be a knowledge base id")
        llm = (c.defaults or {}).get("llm")
        target = resolve_target(db, llm) if llm else None
        if target is None or target.provider == "rag":
            raise ApiError(400, "llm_required", "rag routes need defaults.llm naming an LLM route or text-generation deployment")
        mode = (c.defaults or {}).get("mode", "hybrid")
        if mode not in ("hybrid", "vector", "keyword"):
            raise ApiError(400, "invalid_mode", "defaults.mode must be hybrid, vector or keyword")
    if c.fallback and c.fallback == c.name:
        raise ApiError(400, "invalid_fallback", "a connection cannot fall back to itself")
    g = c.guardrails or {}
    if g.get("blocked_terms") is not None and not isinstance(g["blocked_terms"], list):
        raise ApiError(400, "invalid_guardrails", "guardrails.blocked_terms must be a list of strings")


@router.get("/llm/providers")
def providers(actor=Depends(current_actor)):
    return [{"name": k, **v} for k, v in PROVIDER_INFO.items()]


@router.get("/llm/connections")
def list_connections(project_id: str | None = None, actor=Depends(current_actor),
                     db: Session = Depends(get_db, scope="function")):
    q = select(LLMConnection)
    if project_id:
        project_for(db, actor, project_id)
        q = q.where((LLMConnection.project_id == project_id) | LLMConnection.project_id.is_(None))
    return [serialize(c) for c in db.execute(q.order_by(LLMConnection.name)).scalars()]


@router.post("/llm/connections", status_code=201)
def create_connection(body: ConnectionIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    if body.project_id:
        project_for(db, actor, body.project_id, "write")
    else:
        require_admin(db, actor, "organisation-wide LLM routes")
    if db.execute(select(LLMConnection).where(LLMConnection.name == body.name)).scalar_one_or_none():
        raise ApiError(409, "conflict", f"an LLM connection named '{body.name}' already exists")
    c = LLMConnection(**body.model_dump(), created_by=actor.id)
    _validate(db, c)
    db.add(c)
    db.flush()
    audit.record(db, actor, "llm_connection.created", "llm_connection", c.id, project_id=c.project_id,
                 details={"name": c.name, "provider": c.provider, "model": c.model, "guardrails": c.guardrails,
                          "secret_ref": c.secret_ref})
    return serialize(c)


@router.patch("/llm/connections/{conn_id}")
def update_connection(conn_id: str, body: ConnectionPatch, actor=Depends(current_actor),
                      db: Session = Depends(get_db, scope="function")):
    c = fetch(db, LLMConnection, conn_id, "LLM connection")
    if c.project_id:
        project_for(db, actor, c.project_id)
    else:
        require_admin(db, actor, "organisation-wide LLM routes")
    changes = body.model_dump(exclude_unset=True)
    for k, v in changes.items():
        setattr(c, k, v)
    c.updated_at = utcnow()
    _validate(db, c)
    audit.record(db, actor, "llm_connection.updated", "llm_connection", c.id, project_id=c.project_id, details=changes)
    return serialize(c)


@router.delete("/llm/connections/{conn_id}")
def delete_connection(conn_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    c = fetch(db, LLMConnection, conn_id, "LLM connection")
    if c.project_id:
        project_for(db, actor, c.project_id)
    else:
        require_admin(db, actor, "organisation-wide LLM routes")
    db.delete(c)
    audit.record(db, actor, "llm_connection.deleted", "llm_connection", conn_id, project_id=c.project_id,
                 details={"name": c.name})
    return {"deleted": True}


@router.post("/llm/connections/{conn_id}/test")
def test_connection(conn_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    """Send one tiny request through the full gateway path and report the outcome."""
    from ..llm_gateway import GatewayError, _call, apply_guardrails

    c = fetch(db, LLMConnection, conn_id, "LLM connection")
    t0 = time.perf_counter()
    try:
        msgs, _ = apply_guardrails([{"role": "user", "content": "Reply with the single word: pong"}], c.guardrails or {})
        data = _call(db, c, msgs, {"max_tokens": 16})
        text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
        return {"ok": True, "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "reply": str(text)[:200],
                "upstream_model": data.get("model"), "usage": data.get("usage")}
    except GatewayError as e:
        return {"ok": False, "status": e.status, "error": e.message,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    return round(v[min(len(v) - 1, int(q * len(v)))], 2)


@router.get("/llm/usage")
def usage(project_id: str | None = None, window_s: int = Query(86400, ge=60, le=90 * 86400), actor=Depends(current_actor),
          db: Session = Depends(get_db, scope="function")):
    """Requests, errors, tokens, cost and latency per connection over a time window."""
    since = utcnow() - timedelta(seconds=window_s)
    q = select(LLMRequestLog).where(LLMRequestLog.ts >= since)
    if project_id:
        project_for(db, actor, project_id)
        q = q.where((LLMRequestLog.project_id == project_id) | LLMRequestLog.project_id.is_(None))
    rows = list(db.execute(q).scalars())
    per: dict[str, dict[str, Any]] = {}
    for r in rows:
        a = per.setdefault(r.connection_name, {"connection": r.connection_name, "requests": 0, "errors": 0,
                                               "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0,
                                               "fallbacks": 0, "redactions": 0, "thumbs_up": 0, "thumbs_down": 0,
                                               "streamed": 0, "_lat": [], "_ttft": [], "_faith": [], "_unknown": 0,
                                               "_rag": 0, "_inj": 0})
        if r.feedback_score is not None:
            a["thumbs_up" if r.feedback_score > 0 else "thumbs_down"] += int(r.feedback_score != 0)
        a["streamed"] += int(bool(r.streamed))
        if r.ttft_ms is not None:
            a["_ttft"].append(r.ttft_ms)
        if r.quality:
            a["_rag"] += 1
            a["_unknown"] += int(bool(r.quality.get("said_unknown")))
            a["_inj"] += int(bool(r.quality.get("injection_flagged")))
            if r.quality.get("faithfulness") is not None:
                a["_faith"].append(r.quality["faithfulness"])
        a["requests"] += 1
        a["errors"] += int(r.status >= 400)
        a["prompt_tokens"] += r.prompt_tokens
        a["completion_tokens"] += r.completion_tokens
        a["cost_usd"] += r.cost_usd or 0
        a["fallbacks"] += int(bool(r.fallback_used))
        a["redactions"] += r.redactions or 0
        if r.status < 400:
            a["_lat"].append(r.latency_ms)
    out = []
    for a in per.values():
        lat, ttft, faith = a.pop("_lat"), a.pop("_ttft"), a.pop("_faith")
        rag, unknown, inj = a.pop("_rag"), a.pop("_unknown"), a.pop("_inj")
        rated = a["thumbs_up"] + a["thumbs_down"]
        out.append({**a, "cost_usd": round(a["cost_usd"], 6), "p50_ms": _pct(lat, 0.5), "p95_ms": _pct(lat, 0.95),
                    "ttft_p50_ms": _pct(ttft, 0.5),
                    "error_rate": round(a["errors"] / a["requests"], 4) if a["requests"] else 0.0,
                    "satisfaction": round(a["thumbs_up"] / rated, 4) if rated else None,
                    "faithfulness": round(sum(faith) / len(faith), 4) if faith else None,
                    "unknown_rate": round(unknown / rag, 4) if rag else None,
                    "injection_rate": round(inj / rag, 4) if rag else None})
    totals = {k: sum(a[k] for a in out) for k in ("requests", "errors", "prompt_tokens", "completion_tokens", "cost_usd")}
    totals["cost_usd"] = round(totals["cost_usd"], 6)
    return {"window_s": window_s, "totals": totals, "connections": sorted(out, key=lambda a: -a["requests"])}


@router.get("/llm/alert-metrics")
def alert_metrics(actor=Depends(current_actor)):
    from ..services.monitoring import LLM_METRICS

    return [{"name": k, "description": v} for k, v in LLM_METRICS.items()]


@router.get("/llm/requests")
def recent_requests(connection: str | None = None, limit: int = Query(100, le=500), actor=Depends(current_actor),
                    db: Session = Depends(get_db, scope="function")):
    q = select(LLMRequestLog)
    if connection:
        q = q.where(LLMRequestLog.connection_name == connection)
    return [serialize(r) for r in db.execute(q.order_by(LLMRequestLog.ts.desc()).limit(limit)).scalars()]


@router.get("/llm/snippets")
def snippets(model: str, base_url: str = Query(..., description="public base URL of this Orrery, e.g. http://localhost:8600"),
             actor=Depends(current_actor)):
    """Copy-paste code for calling a model through the gateway."""
    url = base_url.rstrip("/") + "/llm/v1"
    return {
        "base_url": url,
        "python_openai": (
            "from openai import OpenAI\n\n"
            f'client = OpenAI(base_url="{url}", api_key="<ORRERY_API_KEY>")\n'
            "resp = client.chat.completions.create(\n"
            f'    model="{model}",\n'
            '    messages=[{"role": "user", "content": "Hello!"}],\n'
            ")\n"
            "print(resp.choices[0].message.content)\n"),
        "javascript_openai": (
            'import OpenAI from "openai";\n\n'
            f'const client = new OpenAI({{ baseURL: "{url}", apiKey: process.env.ORRERY_API_KEY }});\n'
            "const resp = await client.chat.completions.create({\n"
            f'  model: "{model}",\n'
            '  messages: [{ role: "user", content: "Hello!" }],\n'
            "});\n"
            "console.log(resp.choices[0].message.content);\n"),
        "curl": (
            f"curl {url}/chat/completions \\\n"
            '  -H "Authorization: Bearer $ORRERY_API_KEY" -H "Content-Type: application/json" \\\n'
            f"  -d '{{\"model\": \"{model}\", \"messages\": [{{\"role\": \"user\", \"content\": \"Hello!\"}}]}}'\n"),
        "python_orrery": (
            "from orrery.sdk import Client\n\n"
            f'client = Client("{base_url.rstrip("/")}", api_key="<ORRERY_API_KEY>")\n'
            f'print(client.chat("{model}", "Hello!"))\n'),
        "langchain": (
            "from langchain_openai import ChatOpenAI\n\n"
            f'llm = ChatOpenAI(model="{model}", base_url="{url}", api_key="<ORRERY_API_KEY>")\n'
            'print(llm.invoke("Hello!").content)\n'),
    }
