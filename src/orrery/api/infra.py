"""Environments, agent enrollment and the agent protocol, jobs, artifact transfer."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import audit
from ..db import get_db
from ..models import Agent, Deployment, Environment, Job, ResourceSample, utcnow
from ..security import AGENT_TOKEN_PREFIX, ENROLL_TOKEN_PREFIX, new_token, token_digest
from ..services import deployments as dep_svc
from ..services import jobs as jobs_svc
from ..storage import LocalArtifactStore, get_store, sha256_file
from .common import (
    ApiError,
    current_actor,
    current_agent,
    fetch,
    member_project_ids,
    project_for,
    require_admin,
    serialize,
)

router = APIRouter()


class EnvironmentIn(BaseModel):
    name: str
    type: str = Field("remote", pattern="^(local|remote|docker|kubernetes|external)$")
    description: str | None = None
    quota: dict[str, Any] = Field(default_factory=dict, description="e.g. {max_replicas: 8, max_gpus: 2}")


@router.get("/environments", tags=["environments"])
def list_envs(actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    out = []
    for e in db.execute(select(Environment).order_by(Environment.created_at)).scalars():
        agents = list(db.execute(select(Agent).where(Agent.environment_id == e.id)).scalars())
        deps = db.execute(select(Deployment).where(Deployment.environment_id == e.id,
                                                   Deployment.status.in_(["running", "degraded", "deploying"]))).scalars()
        out.append(serialize(e) | {"agents": [serialize(a) for a in agents], "active_deployments": len(list(deps)),
                                   "queued_jobs": len(list(db.execute(select(Job.id).where(
                                       Job.environment_id == e.id, Job.status == "queued"))))})
    return out


@router.post("/environments", status_code=201, tags=["environments"])
def create_env(body: EnvironmentIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    require_admin(db, actor, "environment registration")
    if db.execute(select(Environment).where(Environment.name == body.name)).scalar_one_or_none():
        raise ApiError(409, "conflict", "environment name already exists")
    token = new_token(ENROLL_TOKEN_PREFIX)
    e = Environment(name=body.name, type=body.type, description=body.description, quota=body.quota,
                    enrollment_token_hash=token_digest(token), status="pending")
    db.add(e)
    db.flush()
    audit.record(db, actor, "environment.created", "environment", e.id, details=body.model_dump())
    return serialize(e) | {
        "enrollment_token": token,
        "install": f"pip install orrery && orrery agent --url <CONTROL_PLANE_URL> --enroll {token}",
        "docker": f"docker run -d --name orrery-agent -e ORRERY_AGENT_URL=<CONTROL_PLANE_URL> "
                  f"-e ORRERY_AGENT_ENROLL={token} ghcr.io/abuwalid1998/orrery:latest agent",
        "note": "The enrollment token is shown once. Agents connect outbound only.",
    }


@router.post("/environments/{env_id}/enrollment-token", tags=["environments"])
def rotate_enrollment(env_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    require_admin(db, actor, "agent enrollment")
    e = fetch(db, Environment, env_id, "environment")
    token = new_token(ENROLL_TOKEN_PREFIX)
    e.enrollment_token_hash = token_digest(token)
    audit.record(db, actor, "environment.enrollment_rotated", "environment", e.id)
    return {"enrollment_token": token}


@router.patch("/environments/{env_id}", tags=["environments"])
def patch_env(env_id: str, body: dict[str, Any], actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    require_admin(db, actor, "environment changes")
    e = fetch(db, Environment, env_id, "environment")
    before = {"quota": e.quota, "description": e.description}
    if "quota" in body:
        e.quota = body["quota"]
    if "description" in body:
        e.description = body["description"]
    audit.record(db, actor, "environment.updated", "environment", e.id, details=audit.diff(before, {
        "quota": e.quota, "description": e.description}))
    return serialize(e)


@router.post("/agents/{agent_id}/revoke", tags=["environments"])
def revoke_agent(agent_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    require_admin(db, actor, "agent revocation")
    a = fetch(db, Agent, agent_id, "agent")
    a.status = "revoked"
    audit.record(db, actor, "agent.revoked", "agent", a.id)
    return serialize(a)


@router.get("/jobs", tags=["environments"])
def list_jobs(status: str | None = None, kind: str | None = None, limit: int = Query(100, le=500),
              actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    q = select(Job).where((Job.project_id.in_(member_project_ids(db, actor) or ["-"])) | Job.project_id.is_(None))
    if status:
        q = q.where(Job.status == status)
    if kind:
        q = q.where(Job.kind == kind)
    return [serialize(j, {"logs", "payload"}) for j in db.execute(q.order_by(Job.created_at.desc()).limit(limit)).scalars()]


@router.get("/jobs/{job_id}", tags=["environments"])
def get_job(job_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    j = fetch(db, Job, job_id, "job")
    if j.project_id and j.project_id not in member_project_ids(db, actor):
        raise ApiError(403, "forbidden", "job belongs to another project")
    return serialize(j, {"payload"})


@router.post("/jobs/{job_id}/cancel", tags=["environments"])
def cancel_job(job_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    j = fetch(db, Job, job_id, "job")
    if j.project_id:
        project_for(db, actor, j.project_id, "write")
    else:
        require_admin(db, actor, "cancelling platform jobs")
    jobs_svc.cancel(db, j)
    audit.record(db, actor, "job.cancel_requested", "job", j.id, project_id=j.project_id)
    return serialize(j, {"logs", "payload"})


# ------------------------------------------------------------------------------ agent protocol
class RegisterIn(BaseModel):
    enrollment_token: str
    name: str
    version: str | None = None
    hostname: str | None = None
    capabilities: dict[str, Any] = Field(default_factory=dict)


@router.post("/agents/register", tags=["agent-protocol"])
def register_agent(body: RegisterIn, db: Session = Depends(get_db, scope="function")):
    env = db.execute(select(Environment).where(Environment.enrollment_token_hash == token_digest(body.enrollment_token))
                     ).scalar_one_or_none()
    if env is None:
        raise ApiError(401, "invalid_enrollment", "invalid enrollment token")
    token = new_token(AGENT_TOKEN_PREFIX)
    a = Agent(environment_id=env.id, name=body.name, token_hash=token_digest(token), version=body.version,
              hostname=body.hostname, capabilities=body.capabilities, heartbeat_at=utcnow(), status="connected")
    db.add(a)
    env.status = "ready"
    env.capabilities = body.capabilities
    db.flush()
    audit.record(db, audit.Actor(a.id, a.name, "agent"), "agent.registered", "agent", a.id,
                 details={"environment": env.name, "hostname": body.hostname, "version": body.version})
    return {"agent_id": a.id, "agent_token": token, "environment_id": env.id}


@router.post("/agent/heartbeat", tags=["agent-protocol"])
def heartbeat(body: dict[str, Any], agent: Agent = Depends(current_agent), db: Session = Depends(get_db, scope="function")):
    was = agent.status
    agent.heartbeat_at, agent.status = utcnow(), "connected"
    agent.version = body.get("version", agent.version)
    agent.capabilities = body.get("capabilities", agent.capabilities)
    agent.resources = body.get("resources", {})
    env = db.get(Environment, agent.environment_id)
    env.capabilities, env.status = agent.capabilities, "ready"
    if was == "disconnected":
        audit.record(db, audit.Actor(agent.id, agent.name, "agent"), "agent.reconnected", "agent", agent.id)
    for jid in body.get("running_jobs", []):
        j = db.get(Job, jid)
        if j and j.status == "running" and j.agent_id == agent.id:
            jobs_svc.renew_lease(db, j)
    for dep_id, rep in (body.get("deployments") or {}).items():
        dep = db.get(Deployment, dep_id)
        if dep is None or dep.environment_id != agent.environment_id or dep.status in ("deleted", "deleting"):
            continue
        dep.instances = rep.get("instances", [])
        healthy = sum(1 for i in dep.instances if i.get("healthy"))
        dep.health = {"healthy_replicas": healthy, "replicas": len(dep.instances), "checked_at": utcnow().isoformat(),
                      "status": "healthy" if dep.instances and healthy == len(dep.instances) else
                      ("unavailable" if not healthy else "degraded")}
        db.add(ResourceSample(deployment_id=dep.id, cpu_percent=rep.get("cpu_percent", 0.0),
                              memory_mb=rep.get("memory_mb", 0.0), replicas=len(dep.instances),
                              restarts=rep.get("restarts", 0)))
    cancel = [j.id for j in db.execute(select(Job).where(Job.agent_id == agent.id, Job.status == "running",
                                                         Job.cancel_requested.is_(True))).scalars()]
    return {"ok": True, "cancel": cancel, "desired": dep_svc.desired_state(db, agent.environment_id),
            "server_time": utcnow().isoformat()}


@router.post("/agent/jobs/claim", tags=["agent-protocol"])
def claim(agent: Agent = Depends(current_agent), db: Session = Depends(get_db, scope="function")):
    agent.heartbeat_at, agent.status = utcnow(), "connected"
    job = jobs_svc.claim(db, agent)
    if job is None:
        return {"job": None}
    jobs_svc.append_log(job, f"[orrery] claimed by agent {agent.name} ({agent.id}), attempt {job.attempts}\n")
    return {"job": {"id": job.id, "kind": job.kind, "payload": job.payload, "timeout_s": job.timeout_s,
                    "attempt": job.attempts}}


def _agent_job(db: Session, agent: Agent, job_id: str) -> Job:
    j = fetch(db, Job, job_id, "job")
    if j.agent_id != agent.id:
        raise ApiError(409, "not_owner", "job is not leased to this agent")
    return j


@router.post("/agent/jobs/{job_id}/log", tags=["agent-protocol"])
def job_log(job_id: str, body: dict[str, str], agent: Agent = Depends(current_agent), db: Session = Depends(get_db, scope="function")):
    j = _agent_job(db, agent, job_id)
    jobs_svc.append_log(j, body.get("text", ""))
    jobs_svc.renew_lease(db, j)
    return {"cancel": j.cancel_requested}


@router.post("/agent/jobs/{job_id}/event", tags=["agent-protocol"])
def job_event(job_id: str, body: dict[str, Any], agent: Agent = Depends(current_agent), db: Session = Depends(get_db, scope="function")):
    j = _agent_job(db, agent, job_id)
    jobs_svc.renew_lease(db, j)
    h = jobs_svc.ON_EVENT.get(j.kind)
    if h:
        h(db, j, body.get("kind", ""), body.get("payload", {}))
    if body.get("kind") == "progress":
        j.result = {**(j.result or {}), "progress": body.get("payload")}
    return {"cancel": j.cancel_requested}


@router.post("/agent/jobs/{job_id}/complete", tags=["agent-protocol"])
def job_complete(job_id: str, body: dict[str, Any], agent: Agent = Depends(current_agent), db: Session = Depends(get_db, scope="function")):
    j = _agent_job(db, agent, job_id)
    jobs_svc.complete(db, j, body.get("result", {}))
    return {"status": j.status}


@router.post("/agent/jobs/{job_id}/fail", tags=["agent-protocol"])
def job_fail(job_id: str, body: dict[str, Any], agent: Agent = Depends(current_agent), db: Session = Depends(get_db, scope="function")):
    j = _agent_job(db, agent, job_id)
    jobs_svc.fail(db, j, body.get("error", "unknown error"), body.get("result"))
    return {"status": j.status}


def _stream(uri: str):
    store = get_store()
    if isinstance(store, LocalArtifactStore):
        return FileResponse(store.local_path(uri), media_type="application/octet-stream")
    return Response(store.read_bytes(uri), media_type="application/octet-stream")


@router.get("/agent/artifacts", tags=["agent-protocol"])
def agent_download(uri: str, agent: Agent = Depends(current_agent), db: Session = Depends(get_db, scope="function")):
    # Only artifacts referenced by jobs leased to this agent, or by deployments in its environment.
    allowed = any(uri in str(j.payload) for j in db.execute(select(Job).where(Job.agent_id == agent.id)
                                                            .order_by(Job.created_at.desc()).limit(200)).scalars())
    if not allowed:
        allowed = uri in str(dep_svc.desired_state(db, agent.environment_id))
    if not allowed:
        raise ApiError(403, "forbidden", "artifact is not referenced by any job or deployment for this agent")
    return _stream(uri)


@router.post("/agent/artifacts", tags=["agent-protocol"])
async def agent_upload(file: UploadFile = File(...), kind: str = Form(...), job_id: str = Form(...),
                       agent: Agent = Depends(current_agent), db: Session = Depends(get_db, scope="function")):
    j = _agent_job(db, agent, job_id)
    if kind not in ("model", "dataset", "report"):
        raise ApiError(400, "invalid_kind", "kind must be model, dataset or report")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "upload"
        with open(p, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                f.write(chunk)
        digest = sha256_file(p)
        ext = ".tar.gz" if kind == "model" else ".parquet" if kind == "dataset" else ""
        key = f"{kind}s/{j.project_id or 'shared'}/{j.id}/{digest[7:]}{ext}"
        store = get_store()
        uri = store.put_file(key, p) if not store.exists(key) else (
            store.local_path(key).as_uri() if isinstance(store, LocalArtifactStore) else key)
    return {"uri": uri, "digest": digest}


@router.get("/artifacts/signed", tags=["agent-protocol"])
def signed_download(uri: str, exp: int, sig: str):
    """Signed, expiring, single-artifact URL (used by Kubernetes init-containers)."""
    if not dep_svc.verify_signed(uri, exp, sig):
        raise ApiError(403, "invalid_signature", "link is invalid or expired")
    return _stream(uri)
