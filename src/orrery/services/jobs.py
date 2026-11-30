"""Durable, lease-based job queue (the platform's built-in orchestration backbone).

State machine::

    queued ──claim──▶ running ──complete──▶ succeeded
       ▲                 │ └────fail──────▶ failed
       └──lease expired──┘ (attempts < max) ─▶ requeued, else failed
    queued/running ──cancel──▶ cancelled

* Idempotency keys make job creation safe to retry (no duplicate runs/deployments).
* Leases (renewed by agent log/heartbeat traffic) let the Control Plane recover jobs
  from agents that vanish — and let jobs survive Control Plane restarts (AT-17).
* Domain side-effects run in registered completion handlers inside the same transaction.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from typing import Any

from sqlalchemy import and_, or_, select, update
from sqlalchemy.orm import Session

from .. import audit
from ..config import get_settings
from ..db import is_postgres
from ..models import Agent, Job, utcnow

Handler = Callable[[Session, Job, dict[str, Any]], None]
ON_COMPLETE: dict[str, Handler] = {}
ON_FAIL: dict[str, Handler] = {}
ON_EVENT: dict[str, Callable[[Session, Job, str, dict[str, Any]], None]] = {}
TERMINAL = ("succeeded", "failed", "cancelled")


def on_complete(kind: str):
    def deco(fn: Handler) -> Handler:
        ON_COMPLETE[kind] = fn
        return fn

    return deco


def on_fail(kind: str):
    def deco(fn: Handler) -> Handler:
        ON_FAIL[kind] = fn
        return fn

    return deco


def on_event(kind: str):
    def deco(fn):
        ON_EVENT[kind] = fn
        return fn

    return deco


def enqueue(
    db: Session,
    kind: str,
    environment_id: str,
    payload: dict[str, Any],
    *,
    project_id: str | None = None,
    idempotency_key: str | None = None,
    max_attempts: int = 2,
    timeout_s: int = 3600,
    created_by: str | None = None,
) -> Job:
    if idempotency_key:
        existing = db.execute(select(Job).where(Job.idempotency_key == idempotency_key)).scalar_one_or_none()
        if existing is not None:
            return existing
    job = Job(kind=kind, environment_id=environment_id, payload=payload, project_id=project_id,
              idempotency_key=idempotency_key, max_attempts=max_attempts, timeout_s=timeout_s,
              created_by=created_by, correlation_id=audit.correlation_id_var.get())
    db.add(job)
    db.flush()
    return job


def claim(db: Session, agent: Agent) -> Job | None:
    """Atomically claim the oldest queued job for the agent's environment."""
    lease = timedelta(seconds=get_settings().job_lease_s)
    q = (select(Job).where(Job.status == "queued", Job.environment_id == agent.environment_id)
         .order_by(Job.created_at).limit(1))
    if is_postgres():
        q = q.with_for_update(skip_locked=True)
    for _ in range(3):
        job = db.execute(q).scalar_one_or_none()
        if job is None:
            return None
        now = utcnow()
        res = db.execute(
            update(Job).where(Job.id == job.id, Job.status == "queued")
            .values(status="running", agent_id=agent.id, claimed_at=now, lease_expires_at=now + lease,
                    attempts=Job.attempts + 1)
        )
        if res.rowcount == 1:
            db.flush()
            db.refresh(job)
            return job
    return None


def renew_lease(db: Session, job: Job) -> None:
    job.lease_expires_at = utcnow() + timedelta(seconds=get_settings().job_lease_s)


def complete(db: Session, job: Job, result: dict[str, Any]) -> None:
    if job.status in TERMINAL:
        return  # idempotent: duplicate completion reports are ignored
    job.result = result
    try:
        handler = ON_COMPLETE.get(job.kind)
        if handler:
            handler(db, job, result)
        job.status = "succeeded"
    except Exception as e:  # noqa: BLE001 - completion side-effect failed → job failed
        job.status = "failed"
        job.error = f"post-processing failed: {e}"
        h = ON_FAIL.get(job.kind)
        if h:
            h(db, job, result)
    job.finished_at = utcnow()


def fail(db: Session, job: Job, error: str, result: dict[str, Any] | None = None, *, retry: bool = False) -> None:
    if job.status in TERMINAL:
        return
    job.error = error
    job.result = result or {}
    if retry and job.attempts < job.max_attempts and not job.cancel_requested:
        job.status = "queued"
        job.agent_id = None
        job.lease_expires_at = None
        job.logs = (job.logs or "") + f"\n[orrery] attempt {job.attempts} lost ({error}); requeued\n"
        return
    job.status = "cancelled" if (result or {}).get("cancelled") else "failed"
    job.finished_at = utcnow()
    h = ON_FAIL.get(job.kind)
    if h:
        h(db, job, result or {})


def cancel(db: Session, job: Job) -> None:
    if job.status == "queued":
        job.status = "cancelled"
        job.finished_at = utcnow()
        h = ON_FAIL.get(job.kind)
        if h:
            h(db, job, {"cancelled": True})
    elif job.status == "running":
        job.cancel_requested = True


def append_log(job: Job, text: str, limit: int = 2_000_000) -> None:
    logs = (job.logs or "") + text
    job.logs = logs[-limit:]


def reap(db: Session) -> dict[str, int]:
    """Recover from lost agents: expire leases, mark stale agents disconnected."""
    s = get_settings()
    now = utcnow()
    stats = {"requeued": 0, "failed": 0, "disconnected": 0}
    for job in db.execute(select(Job).where(Job.status == "running", Job.lease_expires_at < now)).scalars():
        fail(db, job, "agent lease expired (agent disconnected or crashed)", retry=True)
        stats["requeued" if job.status == "queued" else "failed"] += 1
    cutoff = now - timedelta(seconds=s.agent_heartbeat_timeout_s)
    for agent in db.execute(
        select(Agent).where(Agent.status == "connected", or_(Agent.heartbeat_at < cutoff, Agent.heartbeat_at.is_(None)),
                            Agent.created_at < cutoff)
    ).scalars():
        agent.status = "disconnected"
        stats["disconnected"] += 1
        audit.record(db, audit.SYSTEM, "agent.disconnected", "agent", agent.id,
                     details={"last_heartbeat": str(agent.heartbeat_at)})
        from .notify import notify

        notify(db, None, "agent.disconnected", f"Agent {agent.name} disconnected",
               f"No heartbeat from agent {agent.name} since {agent.heartbeat_at}. Running workloads on that host "
               "keep serving; new jobs for its environment will queue until an agent reconnects.", severity="warning")
    return stats


def running_for(db: Session, environment_id: str) -> list[Job]:
    return list(db.execute(select(Job).where(and_(Job.environment_id == environment_id, Job.status == "running"))).scalars())
