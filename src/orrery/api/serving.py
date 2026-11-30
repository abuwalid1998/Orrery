"""Deployments, integration kits, shadow tests, scenario suites and synthetic traffic."""

from __future__ import annotations

import json
import random
import string
from typing import Any

import httpx
from fastapi import APIRouter, Depends, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import audit
from ..config import get_settings
from ..db import get_db
from ..deploy import manifests
from ..models import (
    Dataset,
    Deployment,
    DeploymentRevision,
    Environment,
    Model,
    ModelVersion,
    ScenarioRun,
    ScenarioSuite,
    ShadowTest,
    TrainingRun,
)
from ..services import deployments as svc
from ..services import monitoring
from .common import ApiError, current_actor, fetch, project_for, serialize

router = APIRouter()


class DeploymentIn(BaseModel):
    project_id: str
    name: str = Field(description="stable public slug used in the inference URL")
    model_version_id: str | None = None
    model_id: str | None = None
    alias: str | None = Field(None, description="resolve an alias such as 'champion' to an immutable version now")
    environment_id: str | None = None
    replicas: int = Field(1, ge=0, le=64)
    resources: dict[str, Any] = Field(default_factory=dict, description="cpu, memory_mb, gpu")
    autoscaling: dict[str, Any] = Field(default_factory=dict)
    serving: dict[str, Any] = Field(default_factory=dict, description="timeout_s, concurrency")
    adapter: str = Field("process", pattern="^(process|docker|kubernetes)$")
    auth_required: bool = True
    skip_quality_gates: bool = False
    reason: str | None = None
    simulate_failure: bool = Field(False, description="testing aid: make the rollout fail (AT-10)")


def _dep(db: Session, actor, dep_id: str) -> Deployment:
    d = fetch(db, Deployment, dep_id, "deployment")
    project_for(db, actor, d.project_id)
    return d


def _resolve_version(db: Session, body) -> ModelVersion:
    if body.model_version_id:
        return fetch(db, ModelVersion, body.model_version_id, "model version")
    if body.model_id and body.alias:
        m = fetch(db, Model, body.model_id, "model")
        mv_id = (m.aliases or {}).get(body.alias)
        if not mv_id:
            raise ApiError(400, "unknown_alias", f"model has no alias '{body.alias}'")
        return fetch(db, ModelVersion, mv_id, "model version")
    raise ApiError(400, "version_required", "provide model_version_id, or model_id + alias (never a mutable 'latest')")


@router.get("/deployments", tags=["deployments"])
def list_deployments(project_id: str, include_deleted: bool = False, actor=Depends(current_actor),
                     db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, project_id)
    q = select(Deployment).where(Deployment.project_id == project_id)
    if not include_deleted:
        q = q.where(Deployment.status != "deleted")
    out = []
    for d in db.execute(q.order_by(Deployment.created_at.desc())).scalars():
        mv = db.get(ModelVersion, d.model_version_id)
        m = db.get(Model, d.model_id)
        env = db.get(Environment, d.environment_id)
        out.append(serialize(d, {"contract"}) | {"model_name": m.name if m else None, "model_version": mv.version if mv else None,
                                                  "environment_name": env.name if env else None})
    return out


@router.post("/deployments", status_code=202, tags=["deployments"])
def create_deployment(body: DeploymentIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, body.project_id)
    mv = _resolve_version(db, body)
    m = db.get(Model, mv.model_id)
    if m.project_id != body.project_id:
        raise ApiError(400, "cross_project", "model belongs to another project")
    from ..services.lifecycle import default_environment

    env = fetch(db, Environment, body.environment_id, "environment") if body.environment_id else default_environment(db)
    d = svc.create(db, actor, project_id=body.project_id, name=body.name, mv=mv, environment=env, replicas=body.replicas,
                   resources=body.resources, autoscaling=body.autoscaling, serving=body.serving, adapter=body.adapter,
                   auth_required=body.auth_required, skip_quality_gates=body.skip_quality_gates, reason=body.reason,
                   simulate_failure=body.simulate_failure)
    return serialize(d) | {"status_url": f"/api/v1/deployments/{d.id}",
                           "endpoint": f"{get_settings().public_url}/inference/v1/deployments/{d.name}/predict"}


@router.get("/deployments/{dep_id}", tags=["deployments"])
def get_deployment(dep_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    d = _dep(db, actor, dep_id)
    mv = db.get(ModelVersion, d.model_version_id)
    m = db.get(Model, d.model_id)
    env = db.get(Environment, d.environment_id)
    revs = list(db.execute(select(DeploymentRevision).where(DeploymentRevision.deployment_id == d.id)
                           .order_by(DeploymentRevision.revision.desc())).scalars())
    shadows = list(db.execute(select(ShadowTest).where(ShadowTest.primary_deployment_id == d.id)).scalars())
    return serialize(d) | {
        "model": serialize(m), "model_version": serialize(mv, {"lineage"}), "environment": serialize(env),
        "revisions": [serialize(r) for r in revs],
        "shadow_tests": [serialize(s) for s in shadows],
        "endpoint": f"{get_settings().public_url}/inference/v1/deployments/{d.name}/predict",
    }


class UpdateIn(BaseModel):
    model_version_id: str | None = None
    model_id: str | None = None
    alias: str | None = None
    strategy: str = Field("rolling", pattern="^(rolling|blue_green|canary)$")
    canary_weight: int = 10
    skip_quality_gates: bool = False
    reason: str | None = None
    simulate_failure: bool = False


@router.post("/deployments/{dep_id}/update", status_code=202, tags=["deployments"])
def update_deployment(dep_id: str, body: UpdateIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    d = _dep(db, actor, dep_id)
    mv = _resolve_version(db, body)
    if mv.model_id != d.model_id:
        raise ApiError(400, "model_mismatch", "a deployment serves one model family; create a new deployment instead")
    rev = svc.update(db, actor, d, mv, strategy="rolling" if body.strategy == "blue_green" else body.strategy,
                     canary_weight=body.canary_weight, skip_quality_gates=body.skip_quality_gates, reason=body.reason,
                     simulate_failure=body.simulate_failure)
    return serialize(rev)


class ScaleIn(BaseModel):
    replicas: int = Field(ge=0, le=64)
    reason: str | None = None


@router.post("/deployments/{dep_id}/scale", status_code=202, tags=["deployments"])
def scale_deployment(dep_id: str, body: ScaleIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    d = _dep(db, actor, dep_id)
    return serialize(svc.scale(db, actor, d, body.replicas, reason=body.reason), {"logs", "payload"})


@router.post("/deployments/{dep_id}/resources", status_code=202, tags=["deployments"])
def resize_deployment(dep_id: str, body: dict[str, Any], actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    d = _dep(db, actor, dep_id)
    return serialize(svc.resize(db, actor, d, body.get("resources", {}), body.get("reason")))


@router.put("/deployments/{dep_id}/autoscaling", tags=["deployments"])
def set_autoscaling(dep_id: str, body: dict[str, Any], actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    d = _dep(db, actor, dep_id)
    if body.get("enabled") and int(body.get("min_replicas", 1)) > int(body.get("max_replicas", 4)):
        raise ApiError(400, "invalid_policy", "min_replicas must be <= max_replicas")
    before = d.autoscaling
    d.autoscaling = body
    audit.record(db, actor, "deployment.autoscaling_changed", "deployment", d.id, project_id=d.project_id,
                 details=audit.diff({"autoscaling": before}, {"autoscaling": body}))
    return serialize(d)


class RollbackIn(BaseModel):
    to_revision: int | None = None
    reason: str | None = None


@router.post("/deployments/{dep_id}/rollback", status_code=202, tags=["deployments"])
def rollback(dep_id: str, body: RollbackIn | None = None, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    d = _dep(db, actor, dep_id)
    body = body or RollbackIn()
    return serialize(svc.rollback(db, actor, d, body.to_revision, body.reason))


@router.post("/deployments/{dep_id}/canary/{action}", tags=["deployments"])
def canary(dep_id: str, action: str, body: dict[str, Any] | None = None, actor=Depends(current_actor),
           db: Session = Depends(get_db, scope="function")):
    d = _dep(db, actor, dep_id)
    if action == "weight":
        w = int((body or {}).get("weight", 10))
        if not 0 < w < 100 or (d.strategy or {}).get("type") != "canary":
            raise ApiError(400, "invalid", "active canary and 1..99 weight required")
        d.strategy = {**d.strategy, "weight": w}
        audit.record(db, actor, "deployment.canary_weight", "deployment", d.id, project_id=d.project_id, details={"weight": w})
        return serialize(d)
    if action not in ("promote", "abort"):
        raise ApiError(400, "invalid_action", "action must be promote, abort or weight")
    svc.finish_canary(db, actor, d, action == "promote", (body or {}).get("reason"))
    return serialize(d)


@router.delete("/deployments/{dep_id}", status_code=202, tags=["deployments"])
def delete_deployment(dep_id: str, reason: str | None = None, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    d = _dep(db, actor, dep_id)
    svc.delete(db, actor, d, reason)
    return {"status": d.status}


@router.get("/deployments/{dep_id}/manifests", tags=["deployments"], response_class=PlainTextResponse)
def export_manifests(dep_id: str, format: str = Query("kubernetes", pattern="^(kubernetes|compose|systemd|json)$"),
                     actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    d = _dep(db, actor, dep_id)
    rev = svc.current_revision(db, d)
    if rev is None:
        raise ApiError(409, "not_deployed", "deployment has no active revision")
    mv = db.get(ModelVersion, rev.model_version_id)
    spec = svc._spec(d, rev, mv)
    audit.record(db, actor, "deployment.manifest_exported", "deployment", d.id, project_id=d.project_id,
                 details={"format": format})
    url = svc.sign_artifact_url(mv.artifact_uri)
    if format == "kubernetes":
        return manifests.kubernetes(spec, url)
    if format == "compose":
        return manifests.docker_compose(spec, url)
    if format == "systemd":
        return manifests.systemd(spec)
    return json.dumps({k: v for k, v in spec.items() if k != "model_url"} | {"contract": d.contract}, indent=2)


@router.get("/deployments/{dep_id}/integration", tags=["deployments"])
def integration_kit(dep_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    """Plug-and-play developer kit generated from the live serving contract."""
    d = _dep(db, actor, dep_id)
    base = get_settings().public_url
    mv = db.get(ModelVersion, d.model_version_id)
    example = (mv.lineage.get("manifest") or {}).get("input_example") or {
        f["name"]: (0 if f.get("type") in ("number", "integer") else "value") for f in mv.signature.get("inputs", [])}
    url = f"{base}/inference/v1/deployments/{d.name}/predict"
    body = json.dumps({"inputs": example}, indent=2)
    body_compact = json.dumps({"inputs": example})
    return {
        "endpoint": url,
        "deployment": d.name,
        "deployment_id": d.id,
        "contract_version": d.contract.get("contract_version"),
        "openapi_url": f"{base}/inference/v1/deployments/{d.name}/openapi.json",
        "health_url": f"{base}/inference/v1/deployments/{d.name}/health",
        "auth": ("Send `Authorization: Bearer <API_KEY>`. Create a key with scope `inference` under Settings → API keys "
                 "(the value is shown once; store it in your secret manager — never in source code)."
                 if d.auth_required else "This endpoint does not require authentication (network-restricted use only)."),
        "request_schema": d.contract.get("request_schema"),
        "response_schema": d.contract.get("response_schema"),
        "errors": {
            "400 invalid_json": "body is not valid JSON",
            "401 unauthenticated": "missing/invalid API key",
            "404 not_found": "unknown deployment",
            "413 batch_too_large": "too many records in one request",
            "422 contract_violation": "inputs do not match the contract (details list every field error)",
            "429 rate_limited": "too many requests; retry with backoff",
            "503 unavailable": "no healthy replica — retry with backoff",
            "504 timeout": "inference exceeded the deployment timeout",
        },
        "recommendations": {
            "version_pinning": f"Pin to contract {d.contract.get('contract_version')}; the response's model_version "
                               "header (X-Orrery-Model-Version) tells you exactly which model answered.",
            "timeout_s": (d.serving or {}).get("timeout_s", 30) + 2,
            "retries": "Retry 429/503/504 up to 3 times with exponential backoff + jitter; never retry 4xx contract errors.",
            "idempotency": "Send a unique request_id per logical request to correlate logs, traces and feedback.",
        },
        "snippets": {
            "curl": f"curl -X POST '{url}' \\\n  -H 'Authorization: Bearer $ORRERY_API_KEY' \\\n"
                    f"  -H 'Content-Type: application/json' \\\n  -d '{body_compact}'",
            "python": f"""from orrery.sdk import Client

client = Client("{base}", api_key=os.environ["ORRERY_API_KEY"])
result = client.predict("{d.name}", {json.dumps(example)})
print(result.outputs, result.model_version)""",
            "javascript": f"""const res = await fetch("{url}", {{
  method: "POST",
  headers: {{ "Authorization": `Bearer ${{process.env.ORRERY_API_KEY}}`, "Content-Type": "application/json" }},
  body: JSON.stringify({body}),
  signal: AbortSignal.timeout({((d.serving or {}).get('timeout_s', 30) + 2) * 1000}),
}});
if (!res.ok) throw new Error((await res.json()).error.message);
const {{ outputs, model_version }} = await res.json();""",
            "typescript": f"""type PredictResponse = {{ deployment: string; model_version: string; request_id: string;
  outputs: Record<string, unknown>; latency_ms: number }};

export async function predict(inputs: Record<string, unknown>): Promise<PredictResponse> {{
  const res = await fetch("{url}", {{
    method: "POST",
    headers: {{ Authorization: `Bearer ${{process.env.ORRERY_API_KEY}}`, "Content-Type": "application/json" }},
    body: JSON.stringify({{ inputs }}),
  }});
  if (!res.ok) throw new Error((await res.json()).error.message);
  return res.json();
}}""",
            "java": f"""HttpClient http = HttpClient.newHttpClient();
HttpRequest req = HttpRequest.newBuilder(URI.create("{url}"))
    .header("Authorization", "Bearer " + System.getenv("ORRERY_API_KEY"))
    .header("Content-Type", "application/json")
    .timeout(Duration.ofSeconds({(d.serving or {}).get('timeout_s', 30) + 2}))
    .POST(HttpRequest.BodyPublishers.ofString({json.dumps(body_compact)}))
    .build();
HttpResponse<String> res = http.send(req, HttpResponse.BodyHandlers.ofString());""",
        },
    }


# ------------------------------------------------------------------------------ shadow tests
class ShadowIn(BaseModel):
    project_id: str
    name: str
    primary_deployment_id: str
    shadow_model_version_id: str | None = None
    shadow_deployment_id: str | None = None
    sample_rate: float = Field(1.0, gt=0, le=1)
    masked_fields: list[str] = Field(default_factory=list)
    excluded_fields: list[str] = Field(default_factory=list)
    replicas: int = 1
    resources: dict[str, Any] = Field(default_factory=lambda: {"memory_mb": 512})
    stop_conditions: dict[str, Any] = Field(default_factory=dict, description="e.g. {max_requests: 10000, max_error_rate: 0.1}")


@router.post("/shadow-tests", status_code=201, tags=["testing"])
def create_shadow(body: ShadowIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, body.project_id)
    prim = _dep(db, actor, body.primary_deployment_id)
    if body.shadow_deployment_id:
        shadow = _dep(db, actor, body.shadow_deployment_id)
    else:
        mv = fetch(db, ModelVersion, body.shadow_model_version_id, "model version")
        env = db.get(Environment, prim.environment_id)
        shadow = svc.create(db, actor, project_id=body.project_id, name=f"{prim.name}-shadow-{mv.version}"[:60],
                            mv=mv, environment=env, replicas=body.replicas, resources=body.resources,
                            adapter=(prim.instances[0].get("adapter") if prim.instances else "process") or "process",
                            role="shadow", skip_quality_gates=True,
                            reason=f"shadow candidate for {prim.name} (no user-facing traffic)")
    st = ShadowTest(project_id=body.project_id, name=body.name, primary_deployment_id=prim.id,
                    shadow_deployment_id=shadow.id, sample_rate=body.sample_rate, masked_fields=body.masked_fields,
                    excluded_fields=body.excluded_fields, stop_conditions=body.stop_conditions)
    db.add(st)
    db.flush()
    audit.record(db, actor, "shadow_test.created", "shadow_test", st.id, project_id=body.project_id,
                 details={"primary": prim.name, "shadow": shadow.name, "sample_rate": body.sample_rate,
                          "masked_fields": body.masked_fields})
    return serialize(st) | {"shadow_deployment": serialize(shadow, {"contract"})}


@router.get("/shadow-tests", tags=["testing"])
def list_shadows(project_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, project_id)
    return [serialize(s) for s in db.execute(select(ShadowTest).where(ShadowTest.project_id == project_id)
                                             .order_by(ShadowTest.created_at.desc())).scalars()]


@router.get("/shadow-tests/{st_id}/report", tags=["testing"])
def shadow_report(st_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    st = fetch(db, ShadowTest, st_id, "shadow test")
    project_for(db, actor, st.project_id)
    return monitoring.shadow_report(db, st)


@router.post("/shadow-tests/{st_id}/{action}", tags=["testing"])
def shadow_action(st_id: str, action: str, body: dict[str, Any] | None = None, actor=Depends(current_actor),
                  db: Session = Depends(get_db, scope="function")):
    st = fetch(db, ShadowTest, st_id, "shadow test")
    project_for(db, actor, st.project_id)
    transitions = {"pause": "paused", "resume": "running", "stop": "stopped"}
    if action in transitions:
        st.status = transitions[action]
    elif action == "promote":
        prim, shadow = db.get(Deployment, st.primary_deployment_id), db.get(Deployment, st.shadow_deployment_id)
        mv = db.get(ModelVersion, shadow.model_version_id)
        svc.update(db, actor, prim, mv, skip_quality_gates=True,
                   reason=(body or {}).get("reason") or f"promoted from shadow test {st.name}")
        st.status = "promoted"
    else:
        raise ApiError(400, "invalid_action", "action must be pause, resume, stop or promote")
    audit.record(db, actor, f"shadow_test.{action}", "shadow_test", st.id, project_id=st.project_id,
                 reason=(body or {}).get("reason"))
    return serialize(st)


# ------------------------------------------------------------------------------ scenario suites
class SuiteIn(BaseModel):
    project_id: str
    name: str
    scenarios: list[dict[str, Any]] = Field(examples=[[{
        "name": "high-risk profile", "input": {"age": 22, "income": 1000}, "expect": {"prediction": "yes"},
        "tolerance": 0.0, "severity": "critical", "tags": ["edge-case"]}]])


@router.post("/scenario-suites", status_code=201, tags=["testing"])
def create_suite(body: SuiteIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, body.project_id)
    prev = db.execute(select(ScenarioSuite).where(ScenarioSuite.project_id == body.project_id,
                                                  ScenarioSuite.name == body.name)
                      .order_by(ScenarioSuite.version.desc()).limit(1)).scalar_one_or_none()
    s = ScenarioSuite(project_id=body.project_id, name=body.name, scenarios=body.scenarios,
                      version=(prev.version + 1) if prev else 1)
    db.add(s)
    db.flush()
    audit.record(db, actor, "scenario_suite.saved", "scenario_suite", s.id, project_id=s.project_id,
                 details={"name": s.name, "version": s.version, "scenarios": len(s.scenarios)})
    return serialize(s)


@router.get("/scenario-suites", tags=["testing"])
def list_suites(project_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, project_id)
    out = []
    for s in db.execute(select(ScenarioSuite).where(ScenarioSuite.project_id == project_id)
                        .order_by(ScenarioSuite.name, ScenarioSuite.version.desc())).scalars():
        runs = db.execute(select(ScenarioRun).where(ScenarioRun.suite_id == s.id)
                          .order_by(ScenarioRun.created_at.desc()).limit(5)).scalars()
        out.append(serialize(s) | {"recent_runs": [serialize(r, {"results"}) for r in runs]})
    return out


def _call(dep: Deployment, payload: dict[str, Any]) -> tuple[int, dict[str, Any], float]:
    from ..gateway import pick_instance

    inst = pick_instance(dep)
    if inst is None:
        return 503, {"error": {"code": "unavailable", "message": "no healthy replica"}}, 0.0
    r = httpx.post(f"{inst['url']}/v1/predict", json=payload, timeout=(dep.serving or {}).get("timeout_s", 30))
    return r.status_code, r.json(), r.elapsed.total_seconds() * 1000


def _matches(expected: Any, actual: Any, tol: float) -> bool:
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(_matches(v, actual.get(k), tol) for k, v in expected.items())
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)) and not isinstance(expected, bool):
        return abs(float(expected) - float(actual)) <= tol
    return str(expected) == str(actual)


@router.post("/scenario-suites/{suite_id}/run", tags=["testing"])
def run_suite(suite_id: str, body: dict[str, Any], actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    s = fetch(db, ScenarioSuite, suite_id, "scenario suite")
    project_for(db, actor, s.project_id)
    dep = _dep(db, actor, body["deployment_id"])
    results = []
    for sc in s.scenarios:
        code, resp, ms = _call(dep, {"inputs": sc["input"], "request_id": f"scenario-{s.id}-{sc.get('name')}"})
        expect_error = sc.get("expect_error")
        if expect_error:
            passed = code >= 400 and (expect_error is True or resp.get("error", {}).get("code") == expect_error)
        else:
            passed = code == 200 and _matches(sc.get("expect", {}), resp.get("outputs"), float(sc.get("tolerance", 0)))
        if sc.get("max_latency_ms") and ms > float(sc["max_latency_ms"]):
            passed = False
        results.append({"name": sc.get("name"), "severity": sc.get("severity", "major"), "tags": sc.get("tags", []),
                        "passed": passed, "status_code": code, "latency_ms": round(ms, 2), "expected": sc.get("expect"),
                        "actual": resp.get("outputs", resp.get("error"))})
    failed_critical = [r for r in results if not r["passed"] and r["severity"] == "critical"]
    summary = {"total": len(results), "passed": sum(r["passed"] for r in results),
               "failed": sum(not r["passed"] for r in results), "failed_critical": len(failed_critical)}
    run = ScenarioRun(suite_id=s.id, deployment_id=dep.id, results=results, summary=summary,
                      status="passed" if summary["failed"] == 0 else "failed")
    db.add(run)
    db.flush()
    audit.record(db, actor, "scenario_suite.run", "scenario_suite", s.id, project_id=s.project_id,
                 result="success" if run.status == "passed" else "failure", details={"deployment": dep.name, **summary})
    return serialize(run)


# ------------------------------------------------------------------------------ synthetic traffic
def synth_record(signature: dict[str, Any], profile: dict[str, Any], mode: str, rng: random.Random) -> dict[str, Any]:
    rec: dict[str, Any] = {}
    for f in signature.get("inputs", []):
        name, t = f["name"], f.get("type")
        p = profile.get(name, {})
        if mode == "fuzz" and rng.random() < 0.15:
            rec[name] = rng.choice([None, -1e9, 1e9, "", "🛰️", 0])
            continue
        if t in ("number", "integer"):
            lo, hi = p.get("p01", 0.0), p.get("p99", 1.0)
            if mode == "fuzz":
                lo, hi = (lo or 0) - 3 * (p.get("std") or 1), (hi or 1) + 3 * (p.get("std") or 1)
            v = rng.uniform(lo if lo is not None else 0, hi if hi is not None else 1)
            rec[name] = int(round(v)) if t == "integer" else round(v, 4)
        elif t == "boolean":
            rec[name] = rng.random() < 0.5
        else:
            tops = list((p.get("top_values") or {}).keys())
            rec[name] = rng.choice(tops) if tops and mode != "fuzz" else "".join(rng.choices(string.ascii_lowercase, k=6))
    return rec


@router.post("/deployments/{dep_id}/synthetic-traffic", tags=["testing"])
def synthetic_traffic(dep_id: str, body: dict[str, Any], actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    """Schema-conforming synthetic ('synthetic') or adversarial ('fuzz') traffic sent through the gateway.

    Synthetic traffic tests robustness and the contract — it does not establish model quality.
    """
    from fastapi.testclient import TestClient  # noqa: F401  (documented alternative for offline tests)

    d = _dep(db, actor, dep_id)
    mv = db.get(ModelVersion, d.model_version_id)
    run = db.get(TrainingRun, mv.run_id) if mv.run_id else None
    ds = db.get(Dataset, run.dataset_id) if run else None
    profile = (ds.profile or {}).get("columns", {}) if ds else {}
    n, mode = min(int(body.get("count", 50)), 2000), body.get("mode", "synthetic")
    rng = random.Random(body.get("seed", 7))
    from ..gateway import route_prediction

    codes: dict[str, int] = {}
    for i in range(n):
        rec = synth_record(mv.signature, profile, mode, rng)
        code, _ = route_prediction(db, d, {"inputs": rec, "request_id": f"{mode}-{d.id[-6:]}-{i}-{rng.randint(0, 1 << 30)}"},
                                   actor_role=mode)
        codes[str(code)] = codes.get(str(code), 0) + 1
    audit.record(db, actor, "deployment.synthetic_traffic", "deployment", d.id, project_id=d.project_id,
                 details={"mode": mode, "count": n, "status_codes": codes})
    return {"mode": mode, "sent": n, "status_codes": codes,
            "note": "Synthetic/fuzz inputs exercise robustness and the contract; they do not prove model quality."}
