"""Deployment readiness ("preflight") and environment preparation.

    POST /api/v1/preflight            check a model version against a target environment before deploying
    POST /api/v1/environments/{id}/prepare   build the model's isolated serving environment on the agent

A preflight combines two layers of checks into one verdict:

* control plane (instant)   environment connected, adapter offered, quota, model stage / gates, trust, signature,
                            input example, frameworks on the agent, name availability, endpoint auth
* execution plane (agent)   serving tooling (process / Docker / Kubernetes RBAC), artifact download + SHA-256
                            verification, disk, library compatibility with the training environment, GPU, isolated
                            environment state, and a *dry run*: start a throw-away model server, smoke-test it,
                            measure load time, memory per replica and latency, check the gateway can reach it.

verdict: ready | ready_with_warnings | blocked. ``require_preflight=true`` on deployment creation refuses to deploy
without a recent non-blocked preflight for the same model version and environment.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import audit, net
from ..config import get_settings
from ..models import Agent, ApiKey, Deployment, Environment, Job, ModelVersion, utcnow
from . import jobs

DEPLOYABLE = ("validated", "staging", "production")
FRESH_FOR = timedelta(hours=24)


class PreflightError(Exception):
    pass


def _check(cid: str, category: str, title: str, status: str, detail: str, remediation: str | None = None) -> dict:
    return {"id": cid, "category": category, "title": title, "status": status, "detail": detail,
            "remediation": remediation}


def control_plane_checks(db: Session, mv: ModelVersion, env: Environment, *, adapter: str, replicas: int,
                         resources: dict[str, Any], serving: dict[str, Any], deployment_name: str | None,
                         auth_required: bool, project_id: str) -> tuple[list[dict[str, Any]], Agent | None]:
    s = get_settings()
    out: list[dict[str, Any]] = []
    now = utcnow()
    agents = list(db.execute(select(Agent).where(Agent.environment_id == env.id)).scalars())

    def fresh(a: Agent) -> bool:
        if not a.heartbeat_at:
            return False
        hb = a.heartbeat_at if a.heartbeat_at.tzinfo else a.heartbeat_at.replace(tzinfo=now.tzinfo)
        return a.status == "connected" and (now - hb).total_seconds() < s.agent_heartbeat_timeout_s

    live = [a for a in agents if fresh(a)]
    agent = live[0] if live else None
    if live:
        out.append(_check("agent", "control_plane", "agent connected", "pass",
                          f"{len(live)} agent(s) online in '{env.name}' ({', '.join(a.name for a in live[:3])})"))
    else:
        out.append(_check("agent", "control_plane", "agent connected", "fail",
                          f"no agent has sent a heartbeat for environment '{env.name}'",
                          "start the agent on the target machine: orrery agent --server … --token …"))
    caps = (agent.capabilities if agent else None) or env.capabilities or {}
    offered = caps.get("adapters", ["process"])
    out.append(_check("adapter_offered", "control_plane", "serving adapter", "pass" if adapter in offered else "fail",
                      f"'{adapter}' requested; environment offers {offered}",
                      None if adapter in offered else f"choose one of {offered} or install the {adapter} tooling"))
    quota = env.quota or {}
    if quota.get("max_replicas") and replicas > int(quota["max_replicas"]):
        out.append(_check("quota", "control_plane", "environment quota", "fail",
                          f"{replicas} replicas exceed the quota of {quota['max_replicas']}", "reduce replicas"))
    mem_gb = caps.get("memory_gb")
    want_mb = float((resources or {}).get("memory_mb") or 0) * replicas
    if mem_gb and want_mb and want_mb > mem_gb * 1024:
        out.append(_check("capacity", "control_plane", "requested memory", "fail",
                          f"{want_mb:.0f} MB requested across replicas, machine has {mem_gb * 1024:.0f} MB",
                          "lower resources.memory_mb or replicas"))
    # model
    if mv.stage in DEPLOYABLE:
        out.append(_check("gates", "model", "quality gates", "pass", f"version is '{mv.stage}'"))
    elif mv.stage in ("archived", "deprecated"):
        out.append(_check("gates", "model", "quality gates", "fail", f"version is {mv.stage}", "deploy a current version"))
    else:
        out.append(_check("gates", "model", "quality gates", "warn",
                          f"version is '{mv.stage}': no evaluation with quality gates has passed yet",
                          "run an evaluation with gates, or deploy with skip_quality_gates and a reason (audited)"))
    out.append(_check("trust", "model", "provenance", "pass" if mv.trusted else "warn",
                      "trained on this platform (trusted)" if mv.trusted else "imported artifact — code inside it runs "
                      "when served", None if mv.trusted else "review the artifact source before production use"))
    sig_ok = bool((mv.signature or {}).get("inputs"))
    out.append(_check("signature", "model", "input/output contract", "pass" if sig_ok else "fail",
                      f"{len(mv.signature.get('inputs', []))} input field(s)" if sig_ok else "no signature",
                      None if sig_ok else "register the version with a signature"))
    frameworks = caps.get("frameworks") or {}
    needs = {"transformers": "transformers", "xgboost": "xgboost", "lightgbm": "lightgbm", "pytorch": "torch",
             "onnx": "onnxruntime"}.get(mv.framework)
    if needs and frameworks and adapter == "process":
        have = frameworks.get(needs)
        isolated = (serving or {}).get("environment") == "isolated"
        out.append(_check("framework", "model", f"{needs} on the agent",
                          "pass" if have else ("warn" if isolated else "fail"),
                          f"{needs} {have}" if have else f"{needs} is not installed on the agent"
                          + (" — the isolated environment will install it" if isolated else ""),
                          None if have else f"pip install the '{needs}' extra on the agent or use serving.environment="
                          "'isolated'"))
    # endpoint
    if deployment_name:
        taken = db.execute(select(Deployment).where(Deployment.name == deployment_name)).scalar_one_or_none()
        out.append(_check("name", "control_plane", "endpoint name", "fail" if taken else "pass",
                          f"'{deployment_name}' is already used" if taken else f"'{deployment_name}' is available",
                          "pick another name or update the existing deployment instead" if taken else None))
    if auth_required:
        keys = db.execute(select(ApiKey).where(ApiKey.revoked_at.is_(None),
                                               (ApiKey.project_id == project_id) | ApiKey.project_id.is_(None))).scalars().all()
        has = any("inference" in (k.scopes or []) for k in keys)
        out.append(_check("auth", "network", "client credentials", "pass" if has else "warn",
                          "an API key with the inference scope exists" if has else
                          "the endpoint requires authentication but no inference API key exists yet",
                          None if has else "create an API key (Settings → API keys) for the applications that will call it"))
    else:
        out.append(_check("auth", "network", "client credentials", "warn", "endpoint will accept unauthenticated calls",
                          "keep auth_required=true outside local experiments"))
    return out, agent


def verdict(checks: list[dict[str, Any]]) -> str:
    if any(c["status"] == "fail" for c in checks):
        return "blocked"
    if any(c["status"] == "warn" for c in checks):
        return "ready_with_warnings"
    return "ready"


def start(db: Session, actor: audit.Actor, *, mv: ModelVersion, env: Environment, project_id: str,
          adapter: str = "process", replicas: int = 1, resources: dict[str, Any] | None = None,
          serving: dict[str, Any] | None = None, deployment_name: str | None = None, auth_required: bool = True,
          dry_run: bool = True) -> Job:
    resources, serving = resources or {}, serving or {}
    cp, agent = control_plane_checks(db, mv, env, adapter=adapter, replicas=replicas, resources=resources,
                                     serving=serving, deployment_name=deployment_name, auth_required=auth_required,
                                     project_id=project_id)
    payload = {"model_version_id": mv.id, "model_uri": mv.artifact_uri, "model_digest": mv.digest, "adapter": adapter,
               "replicas": replicas, "resources": resources, "serving": serving, "dry_run": dry_run,
               "deployment_name": deployment_name, "control_plane_checks": cp}
    job = jobs.enqueue(db, "preflight", env.id, payload, project_id=project_id, max_attempts=1, timeout_s=900,
                       created_by=actor.id)
    if agent is None:  # nothing can pick it up; finish immediately with the control-plane verdict
        job.status, job.finished_at = "failed", utcnow()
        job.error = "no connected agent"
        job.result = {"checks": [], "skipped": "no connected agent"}
    audit.record(db, actor, "preflight.started", "model_version", mv.id, project_id=project_id,
                 details={"job_id": job.id, "environment": env.name, "adapter": adapter, "replicas": replicas})
    return job


def report(db: Session, job: Job) -> dict[str, Any]:
    p = job.payload or {}
    cp = list(p.get("control_plane_checks") or [])
    agent_checks = list((job.result or {}).get("checks") or [])
    probe = p.get("probe")
    if probe:
        agent_checks.append(_check("reachability", "network", "gateway → model server", probe["status"], probe["detail"],
                                   probe.get("remediation")))
    done = job.status in ("succeeded", "failed", "cancelled")
    checks = cp + agent_checks
    if job.status == "failed" and job.error and job.error != "no connected agent":
        checks.append(_check("agent_job", "environment", "preflight job", "fail", job.error,
                             "see the job log for details"))
    out = {"id": job.id, "status": job.status, "complete": done, "model_version_id": p.get("model_version_id"),
           "environment_id": job.environment_id, "adapter": p.get("adapter"), "replicas": p.get("replicas"),
           "serving": p.get("serving"), "checks": checks, "agent": (job.result or {}).get("agent"),
           "capabilities": (job.result or {}).get("capabilities"), "created_at": job.created_at.isoformat(),
           "finished_at": job.finished_at.isoformat() if job.finished_at else None}
    out["verdict"] = verdict(checks) if done else ("blocked" if verdict(cp) == "blocked" else "running")
    out["summary"] = {s: sum(1 for c in checks if c["status"] == s) for s in ("pass", "warn", "fail")}
    return out


@jobs.on_event("preflight")
def _preflight_event(db: Session, job: Job, kind: str, payload: dict[str, Any]) -> None:
    if kind != "reachability_probe" or not payload.get("url"):
        return
    url = str(payload["url"])
    db.commit()  # no transaction across the network call
    try:
        r = net.get(f"{url}/health/ready", timeout=5)
        ok = r.status_code == 200
        probe = {"status": "pass" if ok else "fail", "detail": f"{url} answered HTTP {r.status_code}",
                 "remediation": None if ok else "check that the runtime port is reachable from the gateway"}
    except Exception as e:  # noqa: BLE001
        probe = {"status": "fail", "detail": f"the gateway cannot reach {url}: {type(e).__name__}",
                 "remediation": "set the agent's --advertise-host to an address the gateway can reach, and open the "
                                "runtime ports in firewalls / security groups"}
    job.payload = {**(job.payload or {}), "probe": probe}


def latest_for(db: Session, mv_id: str, env_id: str) -> dict[str, Any] | None:
    since = utcnow() - FRESH_FOR
    for job in db.execute(select(Job).where(Job.kind == "preflight", Job.environment_id == env_id,
                                            Job.created_at >= since).order_by(Job.created_at.desc()).limit(20)).scalars():
        if (job.payload or {}).get("model_version_id") == mv_id and job.status in ("succeeded", "failed"):
            return report(db, job)
    return None


def prepare_environment(db: Session, actor: audit.Actor, *, mv: ModelVersion, env: Environment, project_id: str) -> Job:
    job = jobs.enqueue(db, "prepare_env", env.id, {"model_version_id": mv.id, "model_uri": mv.artifact_uri,
                                                   "model_digest": mv.digest},
                       project_id=project_id, max_attempts=1, timeout_s=3600, created_by=actor.id,
                       idempotency_key=None)
    audit.record(db, actor, "environment.prepare_started", "environment", env.id, project_id=project_id,
                 details={"job_id": job.id, "model_version_id": mv.id, "digest": mv.digest})
    return job
