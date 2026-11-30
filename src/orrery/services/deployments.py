"""Deployment lifecycle: create, update (rolling/canary), scale, rollback, delete, reconcile.

Every change produces an immutable ``DeploymentRevision`` (model digest, image digest,
contract version, runtime/resource/traffic config). Rollback is a *new* revision that
re-applies an older one — history is never erased (spec §11.3).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import time
from typing import Any
from urllib.parse import urlencode

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .. import audit
from ..config import get_settings
from ..ml.package import contract_from_signature
from ..models import Deployment, DeploymentRevision, Environment, Job, Model, ModelVersion, ShadowTest, utcnow
from . import jobs
from .notify import notify

SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}[a-z0-9]$")
DEPLOYABLE_STAGES = {"validated", "staging", "production"}
DEFAULT_CANARY_ANALYSIS = {"auto_promote": True, "auto_abort": True, "bake_s": 900, "min_requests": 50,
                           "max_error_rate_delta": 0.02, "max_p95_ratio": 1.5}


class DeploymentError(Exception):
    pass


def contract_version(signature: dict[str, Any]) -> str:
    return "c" + hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:10]


def sign_artifact_url(uri: str, ttl_s: int = 7 * 86400) -> str:
    """Short-lived, single-artifact download URL (for runtimes that cannot hold agent credentials)."""
    s = get_settings()
    exp = int(time.time()) + ttl_s
    sig = hmac.new(s.secret_key.encode(), f"{uri}|{exp}".encode(), hashlib.sha256).hexdigest()
    return f"{s.public_url}/api/v1/artifacts/signed?{urlencode({'uri': uri, 'exp': exp, 'sig': sig})}"


def verify_signed(uri: str, exp: int, sig: str) -> bool:
    if exp < time.time():
        return False
    good = hmac.new(get_settings().secret_key.encode(), f"{uri}|{exp}".encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(good, sig)


def _spec(dep: Deployment, rev: DeploymentRevision, mv: ModelVersion) -> dict[str, Any]:
    cfg = rev.config
    return {
        "deployment_id": dep.id, "name": dep.name, "revision": rev.revision, "model_version_id": mv.id,
        "model_version": f"{mv.version}", "model_uri": mv.artifact_uri, "model_digest": mv.digest,
        "replicas": cfg.get("replicas", 1), "resources": cfg.get("resources", {}), "serving": cfg.get("serving", {}),
        "autoscaling": cfg.get("autoscaling", {}), "adapter": cfg.get("adapter", "process"),
        "model_url": sign_artifact_url(mv.artifact_uri) if cfg.get("adapter") == "kubernetes" else None,
    }


def _new_revision(db: Session, actor: audit.Actor, dep: Deployment, mv: ModelVersion, config: dict[str, Any],
                  reason: str) -> DeploymentRevision:
    n = int(db.execute(select(func.max(DeploymentRevision.revision)).where(DeploymentRevision.deployment_id == dep.id)).scalar() or 0) + 1
    rev = DeploymentRevision(deployment_id=dep.id, revision=n, model_version_id=mv.id, model_digest=mv.digest,
                             contract_version=contract_version(mv.signature), config=config, reason=reason,
                             created_by=actor.id)
    db.add(rev)
    db.flush()
    return rev


def _dispatch(db: Session, actor: audit.Actor, dep: Deployment, rev: DeploymentRevision, mv: ModelVersion,
              keep_revisions: list[int] | None = None, simulate_failure: bool = False) -> Job:
    payload = _spec(dep, rev, mv) | {"keep_revisions": keep_revisions or [], "simulate_failure": simulate_failure}
    job = jobs.enqueue(db, "deploy", dep.environment_id, payload, project_id=dep.project_id, max_attempts=1,
                       timeout_s=900, created_by=actor.id, idempotency_key=f"deploy:{dep.id}:r{rev.revision}")
    rev.job_id = job.id
    dep.status = "deploying" if dep.current_revision else "pending"
    dep.updated_at = utcnow()
    notify(db, dep.project_id, "deployment.started", f"Deployment {dep.name} r{rev.revision} started",
           f"Rolling out model version {mv.version} ({mv.digest[:19]}…) — {rev.reason}", link=f"/deployments/{dep.id}")
    return job


def check_deployable(db: Session, actor: audit.Actor, mv: ModelVersion, skip_gates: bool, reason: str | None) -> None:
    if not mv.signature.get("inputs"):
        raise DeploymentError("model version has no signature; a reviewed signature is mandatory before deployment")
    if mv.stage in ("archived", "deprecated"):
        raise DeploymentError(f"model version is {mv.stage} and cannot be deployed")
    if mv.stage not in DEPLOYABLE_STAGES:
        if not skip_gates:
            raise DeploymentError(
                f"model version is '{mv.stage}': run an evaluation with quality gates first, or pass "
                "skip_quality_gates=true with a reason (recorded in the audit trail)")
        audit.record(db, actor, "deployment.quality_gate_override", "model_version", mv.id, reason=reason or "not provided")


def create(db: Session, actor: audit.Actor, *, project_id: str, name: str, mv: ModelVersion, environment: Environment,
           replicas: int = 1, resources: dict[str, Any] | None = None, autoscaling: dict[str, Any] | None = None,
           serving: dict[str, Any] | None = None, adapter: str = "process", auth_required: bool = True,
           role: str = "primary", skip_quality_gates: bool = False, reason: str | None = None,
           simulate_failure: bool = False) -> Deployment:
    if not SLUG.match(name):
        raise DeploymentError("name must be a lowercase slug (a-z, 0-9, '-'), 3-64 characters")
    if db.execute(select(Deployment).where(Deployment.name == name)).scalar_one_or_none():
        raise DeploymentError(f"a deployment named '{name}' already exists")
    if adapter not in (environment.capabilities or {}).get("adapters", ["process"]):
        raise DeploymentError(f"environment '{environment.name}' does not support the '{adapter}' adapter "
                              f"(available: {(environment.capabilities or {}).get('adapters', ['process'])})")
    check_deployable(db, actor, mv, skip_quality_gates, reason)
    quota = environment.quota or {}
    if quota.get("max_replicas") and replicas > int(quota["max_replicas"]):
        raise DeploymentError(f"replicas ({replicas}) exceed the environment quota ({quota['max_replicas']})")
    dep = Deployment(project_id=project_id, name=name, model_id=mv.model_id, model_version_id=mv.id,
                     environment_id=environment.id, replicas=replicas, resources=resources or {},
                     autoscaling=autoscaling or {}, serving={"timeout_s": 30, "concurrency": 8, **(serving or {})},
                     contract=contract_from_signature(mv.signature, contract_version(mv.signature)),
                     auth_required=auth_required, role=role, strategy={"type": "rolling"}, created_by=actor.id)
    db.add(dep)
    db.flush()
    config = {"replicas": replicas, "resources": dep.resources, "autoscaling": dep.autoscaling, "serving": dep.serving,
              "adapter": adapter, "strategy": dep.strategy}
    rev = _new_revision(db, actor, dep, mv, config, reason or "initial deployment")
    _dispatch(db, actor, dep, rev, mv, simulate_failure=simulate_failure)
    audit.record(db, actor, "deployment.created", "deployment", dep.id, project_id=project_id,
                 details={"name": name, "model_version_id": mv.id, "digest": mv.digest, "environment": environment.name,
                          "replicas": replicas, "adapter": adapter, "revision": rev.revision})
    return dep


def update(db: Session, actor: audit.Actor, dep: Deployment, mv: ModelVersion, *, strategy: str = "rolling",
           canary_weight: int = 10, skip_quality_gates: bool = False, reason: str | None = None,
           simulate_failure: bool = False, analysis: dict[str, Any] | None = None) -> DeploymentRevision:
    if dep.status in ("deploying",):
        raise DeploymentError("a rollout is already in progress for this deployment")
    check_deployable(db, actor, mv, skip_quality_gates, reason)
    current = current_revision(db, dep)
    if current is None:
        raise DeploymentError("deployment has no active revision yet")
    config = {**current.config, "strategy": {"type": strategy}}
    keep: list[int] = []
    if strategy == "canary":
        if not 1 <= canary_weight <= 99:
            raise DeploymentError("canary_weight must be between 1 and 99")
        config["strategy"] = {"type": "canary", "weight": canary_weight, "baseline_revision": current.revision}
        if analysis:
            config["strategy"]["analysis"] = {**DEFAULT_CANARY_ANALYSIS, **analysis}
        keep = [current.revision]
    rev = _new_revision(db, actor, dep, mv, config, reason or f"{strategy} update to model version {mv.version}")
    _dispatch(db, actor, dep, rev, mv, keep_revisions=keep, simulate_failure=simulate_failure)
    audit.record(db, actor, "deployment.updated", "deployment", dep.id, project_id=dep.project_id, reason=reason,
                 details={"revision": rev.revision, "strategy": config["strategy"], "model_version_id": mv.id,
                          "from_model_version_id": current.model_version_id})
    return rev


def current_revision(db: Session, dep: Deployment) -> DeploymentRevision | None:
    if not dep.current_revision:
        return None
    return db.execute(select(DeploymentRevision).where(DeploymentRevision.deployment_id == dep.id,
                                                       DeploymentRevision.revision == dep.current_revision)).scalar_one_or_none()


def rollback(db: Session, actor: audit.Actor, dep: Deployment, to_revision: int | None = None,
             reason: str | None = None) -> DeploymentRevision:
    revs = list(db.execute(select(DeploymentRevision).where(DeploymentRevision.deployment_id == dep.id)
                           .order_by(DeploymentRevision.revision.desc())).scalars())
    if to_revision is None:
        target = next((r for r in revs if r.revision < dep.current_revision and r.status in ("superseded", "active")), None)
    else:
        target = next((r for r in revs if r.revision == to_revision), None)
    if target is None or target.status == "failed":
        raise DeploymentError("no previously healthy revision to roll back to")
    mv = db.get(ModelVersion, target.model_version_id)
    config = {**target.config, "strategy": {"type": "rolling"}}
    rev = _new_revision(db, actor, dep, mv, config, reason or f"rollback to revision {target.revision}")
    rev.config = {**config, "rollback_of": target.revision}
    _dispatch(db, actor, dep, rev, mv)
    audit.record(db, actor, "deployment.rollback", "deployment", dep.id, project_id=dep.project_id, reason=reason,
                 details={"to_revision": target.revision, "new_revision": rev.revision, "model_version_id": mv.id})
    return rev


def scale(db: Session, actor: audit.Actor, dep: Deployment, replicas: int, *, reason: str | None = None,
          source: str = "manual") -> Job:
    if replicas < 0 or replicas > 64:
        raise DeploymentError("replicas must be between 0 and 64")
    env = db.get(Environment, dep.environment_id)
    max_r = (env.quota or {}).get("max_replicas") if env else None
    if max_r and replicas > int(max_r):
        raise DeploymentError(f"requested {replicas} replicas but the environment quota allows {max_r}; "
                              "capacity cannot be guaranteed beyond the target environment's quota")
    if dep.status not in ("running", "degraded"):
        raise DeploymentError(f"cannot scale a deployment in status '{dep.status}'")
    before = dep.replicas
    job = jobs.enqueue(db, "scale", dep.environment_id,
                       {"deployment_id": dep.id, "revision": dep.current_revision, "replicas": replicas},
                       project_id=dep.project_id, max_attempts=1, timeout_s=600, created_by=actor.id)
    dep.last_scaled_at = utcnow()
    audit.record(db, actor, f"deployment.scaled_{source}", "deployment", dep.id, project_id=dep.project_id, reason=reason,
                 details={"replicas": {"before": before, "after": replicas}})
    return job


def resize(db: Session, actor: audit.Actor, dep: Deployment, resources: dict[str, Any], reason: str | None = None):
    """Vertical scaling: needs a new revision (restart), unlike horizontal scaling."""
    current = current_revision(db, dep)
    mv = db.get(ModelVersion, current.model_version_id)
    config = {**current.config, "resources": resources, "strategy": {"type": "rolling"}}
    dep.resources = resources
    rev = _new_revision(db, actor, dep, mv, config, reason or "vertical resize")
    _dispatch(db, actor, dep, rev, mv)
    audit.record(db, actor, "deployment.resized", "deployment", dep.id, project_id=dep.project_id,
                 details=audit.diff({"resources": current.config.get("resources")}, {"resources": resources}))
    return rev


def finish_canary(db: Session, actor: audit.Actor, dep: Deployment, promote: bool, reason: str | None = None) -> Job:
    st = dep.strategy or {}
    if st.get("type") != "canary":
        raise DeploymentError("deployment has no active canary")
    candidate, baseline = dep.current_revision, st["baseline_revision"]
    retire = [baseline] if promote else [candidate]
    job = jobs.enqueue(db, "retire", dep.environment_id, {"deployment_id": dep.id, "revisions": retire},
                       project_id=dep.project_id, max_attempts=1, created_by=actor.id)
    revs = {r.revision: r for r in db.execute(select(DeploymentRevision).where(
        DeploymentRevision.deployment_id == dep.id, DeploymentRevision.revision.in_([candidate, baseline]))).scalars()}
    if promote:
        revs[baseline].status = "superseded"
        dep.strategy = {"type": "rolling"}
        revs[candidate].config = {**revs[candidate].config, "strategy": {"type": "rolling"}}
    else:
        revs[candidate].status = "superseded"
        revs[baseline].status = "active"
        dep.current_revision = baseline
        dep.model_version_id = revs[baseline].model_version_id
        dep.strategy = {"type": "rolling"}
    dep.instances = [i for i in dep.instances if i.get("revision") not in retire]
    audit.record(db, actor, "deployment.canary_promoted" if promote else "deployment.canary_aborted", "deployment", dep.id,
                 project_id=dep.project_id, reason=reason, details={"candidate": candidate, "baseline": baseline})
    return job


def delete(db: Session, actor: audit.Actor, dep: Deployment, reason: str | None = None) -> Job:
    for st in db.execute(select(ShadowTest).where((ShadowTest.primary_deployment_id == dep.id) |
                                                  (ShadowTest.shadow_deployment_id == dep.id))).scalars():
        st.status = "stopped"
    job = jobs.enqueue(db, "undeploy", dep.environment_id, {"deployment_id": dep.id}, project_id=dep.project_id,
                       max_attempts=3, created_by=actor.id)
    dep.status = "deleting"
    audit.record(db, actor, "deployment.deleted", "deployment", dep.id, project_id=dep.project_id, reason=reason)
    return job


def desired_state(db: Session, environment_id: str) -> dict[str, Any]:
    """What should be running on an environment — used by agents to self-heal (reconcile loop)."""
    out: dict[str, Any] = {}
    for dep in db.execute(select(Deployment).where(Deployment.environment_id == environment_id,
                                                   Deployment.status.in_(["running", "degraded", "deploying"]))).scalars():
        specs = []
        active = [dep.current_revision]
        if (dep.strategy or {}).get("type") == "canary":
            active.append(dep.strategy["baseline_revision"])
        for r in db.execute(select(DeploymentRevision).where(DeploymentRevision.deployment_id == dep.id,
                                                             DeploymentRevision.revision.in_(active),
                                                             DeploymentRevision.status == "active")).scalars():
            mv = db.get(ModelVersion, r.model_version_id)
            spec = _spec(dep, r, mv)
            spec["replicas"] = dep.replicas
            specs.append(spec)
        if specs:
            out[dep.id] = {"specs": specs}
    return out


# ------------------------------------------------------------------------------- job handlers


def _rev_for(db: Session, job: Job) -> tuple[Deployment, DeploymentRevision]:
    p = job.payload
    dep = db.get(Deployment, p["deployment_id"])
    rev = db.execute(select(DeploymentRevision).where(DeploymentRevision.deployment_id == dep.id,
                                                      DeploymentRevision.revision == p["revision"])).scalar_one()
    return dep, rev


@jobs.on_complete("deploy")
def _deploy_done(db: Session, job: Job, result: dict[str, Any]) -> None:
    dep, rev = _rev_for(db, job)
    keep = set(job.payload.get("keep_revisions", []))
    for old in db.execute(select(DeploymentRevision).where(DeploymentRevision.deployment_id == dep.id,
                                                           DeploymentRevision.status == "active")).scalars():
        if old.revision != rev.revision and old.revision not in keep:
            old.status = "superseded"
    rev.status, rev.finished_at = "active", utcnow()
    rev.image_digest = result.get("image_digest") or f"python-runtime:{rev.config.get('adapter', 'process')}"
    dep.current_revision = rev.revision
    dep.model_version_id = rev.model_version_id
    dep.replicas = rev.config.get("replicas", dep.replicas)
    dep.strategy = rev.config.get("strategy", {"type": "rolling"})
    mv = db.get(ModelVersion, rev.model_version_id)
    dep.contract = contract_from_signature(mv.signature, rev.contract_version)
    kept = [i for i in (dep.instances or []) if i.get("revision") in keep]
    dep.instances = kept + result.get("instances", [])
    dep.status = "running"
    dep.health = {"status": "healthy", "checked_at": utcnow().isoformat()}
    dep.updated_at = utcnow()
    audit.record(db, audit.Actor(job.agent_id, None, "agent"), "deployment.revision_active", "deployment", dep.id,
                 project_id=dep.project_id, details={"revision": rev.revision, "instances": len(result.get("instances", []))})
    model = db.get(Model, dep.model_id)
    notify(db, dep.project_id, "deployment.succeeded", f"Deployment {dep.name} r{rev.revision} is live",
           f"{model.name if model else ''} v{mv.version} serving on {len(result.get('instances', []))} replica(s).",
           link=f"/deployments/{dep.id}")


@jobs.on_fail("deploy")
def _deploy_failed(db: Session, job: Job, result: dict[str, Any]) -> None:
    dep, rev = _rev_for(db, job)
    rev.status, rev.error, rev.finished_at = "failed", job.error, utcnow()
    prev = current_revision(db, dep)
    if prev is not None and prev.status == "active":
        dep.status = "running"
        msg = (f"Revision {rev.revision} failed: {job.error}. The previous healthy revision {prev.revision} "
               "was left serving traffic (automatic rollback).")
        action = "deployment.rolled_back"
    else:
        dep.status = "failed"
        msg = f"Revision {rev.revision} failed: {job.error}. No previous revision is available."
        action = "deployment.failed"
    audit.record(db, audit.SYSTEM, action, "deployment", dep.id, project_id=dep.project_id, result="failure",
                 details={"failed_revision": rev.revision, "error": (job.error or "")[:500],
                          "serving_revision": prev.revision if prev else None})
    notify(db, dep.project_id, "deployment.failed", f"Deployment {dep.name} r{rev.revision} failed", msg,
           severity="critical", link=f"/deployments/{dep.id}")


@jobs.on_complete("scale")
def _scale_done(db: Session, job: Job, result: dict[str, Any]) -> None:
    dep = db.get(Deployment, job.payload["deployment_id"])
    dep.replicas = int(job.payload["replicas"])
    dep.instances = result.get("instances", [])
    rev = current_revision(db, dep)
    if rev:
        rev.config = {**rev.config, "replicas": dep.replicas}
    dep.updated_at = utcnow()


@jobs.on_complete("retire")
def _retire_done(db: Session, job: Job, result: dict[str, Any]) -> None:
    dep = db.get(Deployment, job.payload["deployment_id"])
    dep.instances = result.get("instances", dep.instances)


@jobs.on_complete("undeploy")
def _undeploy_done(db: Session, job: Job, result: dict[str, Any]) -> None:
    dep = db.get(Deployment, job.payload["deployment_id"])
    dep.status, dep.instances = "deleted", []
    for r in db.execute(select(DeploymentRevision).where(DeploymentRevision.deployment_id == dep.id,
                                                         DeploymentRevision.status == "active")).scalars():
        r.status = "superseded"
    dep.name = f"{dep.name}--deleted-{dep.id[-6:]}"
