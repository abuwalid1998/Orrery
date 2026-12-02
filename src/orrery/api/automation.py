"""Schedules & triggers, rollout policies and canary analysis."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import audit
from ..cron import Cron, CronError
from ..db import get_db
from ..models import Deployment, Schedule, ScheduleRun
from ..services import automation
from .common import ApiError, current_actor, fetch, project_for, serialize

router = APIRouter(tags=["automation"])


class ScheduleIn(BaseModel):
    project_id: str
    name: str = Field(min_length=1, max_length=200)
    action: str = Field(pattern="^(pipeline|retrain|ingest|scenario|kb_refresh)$")
    target_id: str
    params: dict[str, Any] = Field(default_factory=dict, description=(
        "retrain: dataset ('latest'|'same'), dataset_id, params, gates, eval_dataset_id, eval_split, deploy_to, "
        "strategy ('canary'|'rolling'), canary_weight, analysis, allow_warnings · scenario: deployment_id · "
        "ingest: dataset_name, target_column · pipeline: latest_version, environment_id · kb_refresh: source_ids, build"))
    trigger: dict[str, Any] = Field(examples=[{"type": "cron", "cron": "0 2 * * 1"},
                                              {"type": "alert", "rule_id": "arl_…", "min_interval_s": 86400}])
    enabled: bool = True


def _sched(db: Session, actor, sid: str) -> Schedule:
    s = fetch(db, Schedule, sid, "schedule")
    project_for(db, actor, s.project_id)
    return s


@router.get("/cron/preview")
def cron_preview(expr: str, count: int = Query(5, ge=1, le=20), actor=Depends(current_actor)):
    try:
        c = Cron(expr)
    except CronError as e:
        raise ApiError(400, "invalid_cron", str(e)) from e
    t = datetime.now(timezone.utc)
    out = []
    for _ in range(count):
        t = c.next_after(t)
        out.append(t.isoformat())
    return {"expr": expr, "timezone": "UTC", "next": out}


@router.get("/schedules")
def list_schedules(project_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, project_id)
    return [serialize(s) for s in db.execute(select(Schedule).where(Schedule.project_id == project_id)
                                             .order_by(Schedule.created_at)).scalars()]


@router.post("/schedules", status_code=201)
def create_schedule(body: ScheduleIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, body.project_id)
    try:
        automation.validate_schedule(db, body.project_id, body.action, body.target_id, body.params, body.trigger)
    except automation.AutomationError as e:
        raise ApiError(400, "invalid_schedule", str(e)) from e
    s = Schedule(**body.model_dump(), created_by=actor.id)
    automation.schedule_next(s)
    db.add(s)
    db.flush()
    audit.record(db, actor, "schedule.created", "schedule", s.id, project_id=s.project_id, details=body.model_dump())
    return serialize(s)


class SchedulePatch(BaseModel):
    name: str | None = None
    enabled: bool | None = None
    params: dict[str, Any] | None = None
    trigger: dict[str, Any] | None = None


@router.patch("/schedules/{sid}")
def patch_schedule(sid: str, body: SchedulePatch, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    s = _sched(db, actor, sid)
    before = serialize(s)
    upd = body.model_dump(exclude_none=True)
    if "params" in upd or "trigger" in upd:
        try:
            automation.validate_schedule(db, s.project_id, s.action, s.target_id, upd.get("params", s.params),
                                         upd.get("trigger", s.trigger))
        except automation.AutomationError as e:
            raise ApiError(400, "invalid_schedule", str(e)) from e
    for k, v in upd.items():
        setattr(s, k, v)
    automation.schedule_next(s)
    audit.record(db, actor, "schedule.updated", "schedule", s.id, project_id=s.project_id,
                 details=audit.diff(before, serialize(s)))
    return serialize(s)


@router.delete("/schedules/{sid}")
def delete_schedule(sid: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    s = _sched(db, actor, sid)
    for r in db.execute(select(ScheduleRun).where(ScheduleRun.schedule_id == s.id)).scalars():
        db.delete(r)
    db.delete(s)
    audit.record(db, actor, "schedule.deleted", "schedule", sid, project_id=s.project_id)
    return {"ok": True}


@router.post("/schedules/{sid}/run")
def run_now(sid: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    s = _sched(db, actor, sid)
    run = automation.execute(db, s, "manual", actor)
    return serialize(run)


@router.get("/schedules/{sid}/runs")
def schedule_runs(sid: str, limit: int = Query(50, le=500), actor=Depends(current_actor),
                  db: Session = Depends(get_db, scope="function")):
    s = _sched(db, actor, sid)
    return [serialize(r) for r in db.execute(select(ScheduleRun).where(ScheduleRun.schedule_id == s.id)
                                             .order_by(ScheduleRun.created_at.desc()).limit(limit)).scalars()]


class RolloutPolicyIn(BaseModel):
    auto_rollback: dict[str, Any] = Field(examples=[{"enabled": True, "max_error_rate": 0.05, "max_p95_ms": 500,
                                                     "window_s": 300, "min_requests": 20, "within_s": 3600}])


@router.put("/deployments/{dep_id}/rollout-policy")
def set_rollout_policy(dep_id: str, body: RolloutPolicyIn, actor=Depends(current_actor),
                       db: Session = Depends(get_db, scope="function")):
    d = fetch(db, Deployment, dep_id, "deployment")
    project_for(db, actor, d.project_id)
    before = (d.serving or {}).get("auto_rollback")
    d.serving = {**(d.serving or {}), "auto_rollback": body.auto_rollback}
    audit.record(db, actor, "deployment.rollout_policy_changed", "deployment", d.id, project_id=d.project_id,
                 details={"before": before, "after": body.auto_rollback})
    return serialize(d)


@router.get("/deployments/{dep_id}/canary-analysis")
def canary_analysis(dep_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    d = fetch(db, Deployment, dep_id, "deployment")
    project_for(db, actor, d.project_id)
    res = automation.analyze_canary(db, d)
    return {"active": res is not None, "config": (d.strategy or {}).get("analysis"), "result": res}
