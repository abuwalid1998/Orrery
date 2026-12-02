"""Monitoring, alerts, notifications, audit, reports and the platform overview."""

from __future__ import annotations

import csv
import io
from datetime import timedelta
from typing import Any

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .. import __version__, audit
from ..db import get_db
from ..models import (
    Agent,
    Alert,
    AlertRule,
    AuditEvent,
    Dataset,
    Deployment,
    DeploymentRevision,
    EvaluationRun,
    Model,
    ModelVersion,
    Notification,
    NotificationChannel,
    PredictionLog,
    TrainingRun,
    ValidationRun,
    utcnow,
)
from ..services import monitoring
from .common import ApiError, current_actor, fetch, member_project_ids, project_for, serialize

router = APIRouter()


def _dep(db, actor, dep_id) -> Deployment:
    d = fetch(db, Deployment, dep_id, "deployment")
    project_for(db, actor, d.project_id)
    return d


# ------------------------------------------------------------------------------ monitoring
@router.get("/deployments/{dep_id}/metrics", tags=["monitoring"])
def metrics(dep_id: str, window_s: int = Query(3600, ge=60, le=30 * 86400), buckets: int = Query(30, ge=5, le=200),
            actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    return monitoring.timeseries(db, _dep(db, actor, dep_id), window_s, buckets)


@router.get("/deployments/{dep_id}/drift", tags=["monitoring"])
def drift(dep_id: str, window_s: int = 3600, threshold: float = 0.2, actor=Depends(current_actor),
          db: Session = Depends(get_db, scope="function")):
    return monitoring.drift_report(db, _dep(db, actor, dep_id), window_s, threshold)


@router.get("/deployments/{dep_id}/quality", tags=["monitoring"])
def quality(dep_id: str, window_s: int = 7 * 86400, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    return monitoring.online_quality(db, _dep(db, actor, dep_id), window_s)


@router.get("/deployments/{dep_id}/predictions", tags=["monitoring"])
def predictions(dep_id: str, limit: int = Query(50, le=500), role: str | None = None, actor=Depends(current_actor),
                db: Session = Depends(get_db, scope="function")):
    d = _dep(db, actor, dep_id)
    q = select(PredictionLog).where(PredictionLog.deployment_id == d.id)
    if role:
        q = q.where(PredictionLog.role == role)
    return [serialize(p) for p in db.execute(q.order_by(PredictionLog.id.desc()).limit(limit)).scalars()]


@router.get("/deployments/{dep_id}/monitoring-profile", tags=["monitoring"])
def monitoring_profile(dep_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    """The effective monitoring profile (spec §3.9 "Model monitoring profile")."""
    from ..config import get_settings

    d = _dep(db, actor, dep_id)
    mv = db.get(ModelVersion, d.model_version_id)
    m = db.get(Model, d.model_id)
    rules = db.execute(select(AlertRule).where(AlertRule.project_id == d.project_id,
                                               (AlertRule.deployment_id == d.id) | AlertRule.deployment_id.is_(None))).scalars()
    s = get_settings()
    run = db.get(TrainingRun, mv.run_id) if mv.run_id else None
    return {
        "identity": {"model": m.name, "model_version": mv.version, "digest": mv.digest, "deployment": d.name,
                     "environment_id": d.environment_id},
        "schema": mv.signature,
        "baseline": {"dataset_id": run.dataset_id if run else None, "offline_metrics": mv.metrics,
                     "prediction_baseline": (mv.lineage.get("manifest") or {}).get("prediction_baseline")},
        "metrics": monitoring.METRICS,
        "privacy": {"capture_payloads": s.capture_payloads, "sample_rate": s.payload_sample_rate,
                    "masked_fields": s.mask_fields},
        "drift": {"method": "PSI", "default_threshold": 0.2},
        "quality": {"label_source": "POST /inference/v1/deployments/{name}/feedback"},
        "alert_rules": [serialize(r) for r in rules],
        "retention_days": s.telemetry_retention_days,
    }


# ------------------------------------------------------------------------------ alerts
class RuleIn(BaseModel):
    project_id: str
    name: str
    metric: str
    op: str = Field(">", pattern=r"^(>|>=|<|<=|==)$")
    threshold: float
    deployment_id: str | None = None
    llm_route: str | None = None
    window_s: int = 300
    min_samples: int = 5
    severity: str = Field("warning", pattern="^(info|warning|critical)$")
    channel_ids: list[str] = Field(default_factory=list)
    cooldown_s: int = 600
    enabled: bool = True


@router.get("/alert-rules", tags=["alerts"])
def list_rules(project_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, project_id)
    return [serialize(r) for r in db.execute(select(AlertRule).where(AlertRule.project_id == project_id)).scalars()]


@router.post("/alert-rules", status_code=201, tags=["alerts"])
def create_rule(body: RuleIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, body.project_id)
    if body.llm_route:
        if body.metric not in monitoring.LLM_METRICS:
            raise ApiError(400, "unknown_metric", f"LLM route metrics: {sorted(monitoring.LLM_METRICS)}")
    elif body.metric not in monitoring.METRICS:
        raise ApiError(400, "unknown_metric", f"metric must be one of {sorted(monitoring.METRICS)}")
    r = AlertRule(**body.model_dump())
    db.add(r)
    db.flush()
    audit.record(db, actor, "alert_rule.created", "alert_rule", r.id, project_id=r.project_id, details=body.model_dump())
    return serialize(r)


@router.patch("/alert-rules/{rule_id}", tags=["alerts"])
def patch_rule(rule_id: str, body: dict[str, Any], actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    r = fetch(db, AlertRule, rule_id, "alert rule")
    project_for(db, actor, r.project_id)
    before = serialize(r)
    for k in ("threshold", "op", "enabled", "severity", "window_s", "cooldown_s", "channel_ids", "min_samples", "name"):
        if k in body:
            setattr(r, k, body[k])
    audit.record(db, actor, "alert_rule.updated", "alert_rule", r.id, project_id=r.project_id,
                 details=audit.diff(before, serialize(r)))
    return serialize(r)


@router.delete("/alert-rules/{rule_id}", tags=["alerts"])
def delete_rule(rule_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    r = fetch(db, AlertRule, rule_id, "alert rule")
    project_for(db, actor, r.project_id)
    db.delete(r)
    audit.record(db, actor, "alert_rule.deleted", "alert_rule", rule_id, project_id=r.project_id)
    return {"ok": True}


@router.post("/alert-rules/evaluate", tags=["alerts"])
def evaluate_now(actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    monitoring.check_health(db)
    return {"fired": monitoring.evaluate_rules(db)}


@router.get("/alerts", tags=["alerts"])
def list_alerts(project_id: str | None = None, status: str | None = None, limit: int = Query(100, le=500),
                actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    ids = [project_id] if project_id else member_project_ids(db, actor)
    if project_id:
        project_for(db, actor, project_id)
    q = select(Alert).where((Alert.project_id.in_(ids or ["-"])) | Alert.project_id.is_(None))
    if status:
        q = q.where(Alert.status == status)
    return [serialize(a) for a in db.execute(q.order_by(Alert.created_at.desc()).limit(limit)).scalars()]


@router.post("/alerts/{alert_id}/{action}", tags=["alerts"])
def alert_action(alert_id: str, action: str, body: dict[str, Any] | None = None, actor=Depends(current_actor),
                 db: Session = Depends(get_db, scope="function")):
    a = fetch(db, Alert, alert_id, "alert")
    if a.project_id:
        project_for(db, actor, a.project_id)
    if action == "acknowledge":
        a.status, a.acknowledged_at, a.acknowledged_by = "acknowledged", utcnow(), actor.id
    elif action == "resolve":
        a.status, a.resolved_at = "resolved", utcnow()
    else:
        raise ApiError(400, "invalid_action", "action must be acknowledge or resolve")
    audit.record(db, actor, f"alert.{action}d", "alert", a.id, project_id=a.project_id, reason=(body or {}).get("note"))
    return serialize(a)


class ChannelIn(BaseModel):
    project_id: str | None = None
    name: str
    type: str = Field(pattern="^(email|webhook|slack|teams)$")
    config: dict[str, Any] = Field(default_factory=dict, description="email: {to: [...]}, webhook: {url}, events, min_severity")
    secret_ref: str | None = Field(None, description="secret:// reference (webhook bearer token / Slack or Teams URL)")


@router.get("/notification-channels", tags=["alerts"])
def list_channels(project_id: str | None = None, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    if project_id:
        project_for(db, actor, project_id)
    q = select(NotificationChannel).where((NotificationChannel.project_id == project_id) |
                                          NotificationChannel.project_id.is_(None))
    return [serialize(c) for c in db.execute(q).scalars()]


@router.post("/notification-channels", status_code=201, tags=["alerts"])
def create_channel(body: ChannelIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    if body.project_id:
        project_for(db, actor, body.project_id)
    else:
        from .common import require_admin

        require_admin(db, actor, "organisation-wide notification channels")
    c = NotificationChannel(**body.model_dump())
    db.add(c)
    db.flush()
    audit.record(db, actor, "notification_channel.created", "notification_channel", c.id, project_id=c.project_id,
                 details={"name": c.name, "type": c.type, "secret_ref": c.secret_ref})
    return serialize(c)


@router.post("/notification-channels/{channel_id}/test", tags=["alerts"])
def test_channel(channel_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    from ..services.notify import _deliver, notify

    c = fetch(db, NotificationChannel, channel_id, "channel")
    n = notify(db, c.project_id, "channel.test", "Orrery test notification",
               "If you can read this, the channel works.", channel_ids=[c.id])[-1]
    try:
        _deliver(db, n)
        n.status = "delivered"
        return {"delivered": True}
    except Exception as e:  # noqa: BLE001
        n.status, n.error = "failed", str(e)
        return {"delivered": False, "error": str(e)}


@router.get("/notifications", tags=["alerts"])
def inbox(unread: bool = False, limit: int = Query(50, le=200), actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    ids = member_project_ids(db, actor)
    q = select(Notification).where(Notification.channel == "in_app",
                                   (Notification.project_id.in_(ids or ["-"])) | Notification.project_id.is_(None))
    if unread:
        q = q.where(Notification.status != "read")
    return [serialize(n) for n in db.execute(q.order_by(Notification.created_at.desc()).limit(limit)).scalars()]


@router.post("/notifications/read-all", tags=["alerts"])
def read_all(actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    ids = member_project_ids(db, actor)
    for n in db.execute(select(Notification).where(Notification.channel == "in_app", Notification.status != "read",
                                                   (Notification.project_id.in_(ids or ["-"])) |
                                                   Notification.project_id.is_(None))).scalars():
        n.status = "read"
    return {"ok": True}


# ------------------------------------------------------------------------------ audit
@router.get("/audit-events", tags=["audit"])
def search_audit(project_id: str | None = None, action: str | None = None, resource_id: str | None = None,
                 actor_id: str | None = None, correlation_id: str | None = None, q: str | None = None,
                 limit: int = Query(100, le=1000), before_seq: int | None = None,
                 actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    ids = member_project_ids(db, actor)
    stmt = select(AuditEvent).where((AuditEvent.project_id.in_(ids or ["-"])) | AuditEvent.project_id.is_(None))
    if project_id:
        stmt = stmt.where(AuditEvent.project_id == project_id)
    if action:
        stmt = stmt.where(AuditEvent.action.like(f"{action}%"))
    if resource_id:
        stmt = stmt.where(AuditEvent.resource_id == resource_id)
    if actor_id:
        stmt = stmt.where(AuditEvent.actor_id == actor_id)
    if correlation_id:
        stmt = stmt.where(AuditEvent.correlation_id == correlation_id)
    if q:
        stmt = stmt.where(AuditEvent.action.like(f"%{q}%") | AuditEvent.actor_name.like(f"%{q}%") |
                          AuditEvent.resource_id.like(f"%{q}%"))
    if before_seq:
        stmt = stmt.where(AuditEvent.seq < before_seq)
    return [serialize(e) for e in db.execute(stmt.order_by(AuditEvent.seq.desc()).limit(limit)).scalars()]


@router.get("/audit-events/verify", tags=["audit"])
def verify_audit(actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    return audit.verify_chain(db)


@router.get("/audit-events/export", tags=["audit"])
def export_audit(fmt: str = Query("jsonl", pattern="^(jsonl|csv)$"), actor=Depends(current_actor),
                 db: Session = Depends(get_db, scope="function")):
    """SIEM export (JSON Lines or CSV), including the hash chain for independent verification."""
    import json

    rows = [serialize(e) for e in db.execute(select(AuditEvent).order_by(AuditEvent.seq)).scalars()]
    audit.record(db, actor, "audit.exported", "audit", None, details={"format": fmt, "events": len(rows)})
    if fmt == "jsonl":
        return Response("\n".join(json.dumps(r, default=str) for r in rows), media_type="application/x-ndjson",
                        headers={"Content-Disposition": 'attachment; filename="orrery-audit.jsonl"'})
    return _csv(rows, "orrery-audit.csv")


def _csv(rows: list[dict[str, Any]], filename: str) -> Response:
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (v if not isinstance(v, (dict, list)) else str(v)) for k, v in r.items()})
    return Response(buf.getvalue(), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{filename}"'})


# ------------------------------------------------------------------------------ reports
@router.get("/reports/{kind}", tags=["reports"])
def report(kind: str, project_id: str, deployment_id: str | None = None, model_id: str | None = None,
           window_s: int = 7 * 86400, fmt: str = Query("json", pattern="^(json|csv|html)$"),
           actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, project_id)
    rows: list[dict[str, Any]] = []
    if kind == "model-performance":
        q = select(ModelVersion, Model).join(Model, Model.id == ModelVersion.model_id).where(Model.project_id == project_id)
        if model_id:
            q = q.where(Model.id == model_id)
        for mv, m in db.execute(q):
            for ev in db.execute(select(EvaluationRun).where(EvaluationRun.model_version_id == mv.id)).scalars():
                ds = db.get(Dataset, ev.dataset_id)
                rows.append({"model": m.name, "version": mv.version, "stage": mv.stage,
                             "evaluation_dataset": f"{ds.name}:v{ds.version}" if ds else None,
                             "evaluated_at": ev.finished_at.isoformat() if ev.finished_at else None,
                             "gate_result": ev.status, **{f"metric_{k}": v for k, v in (ev.metrics or {}).get("metrics", {}).items()},
                             "averaging": (ev.metrics or {}).get("averaging")})
            if not rows or rows[-1].get("model") != m.name or rows[-1].get("version") != mv.version:
                rows.append({"model": m.name, "version": mv.version, "stage": mv.stage, "evaluation_dataset": "training holdout",
                             **{f"metric_{k.removeprefix('test_')}": v for k, v in (mv.metrics or {}).items()}})
    elif kind == "deployment-operations":
        for d in db.execute(select(Deployment).where(Deployment.project_id == project_id)).scalars():
            revs = list(db.execute(select(DeploymentRevision).where(DeploymentRevision.deployment_id == d.id)).scalars())
            durations = [(r.finished_at - r.created_at).total_seconds() for r in revs if r.finished_at]
            rows.append({"deployment": d.name, "status": d.status, "revisions": len(revs),
                         "succeeded": sum(r.status in ("active", "superseded") for r in revs),
                         "failed": sum(r.status == "failed" for r in revs),
                         "rollbacks": sum(1 for r in revs if "rollback_of" in (r.config or {})),
                         "mean_time_to_deploy_s": round(sum(durations) / len(durations), 2) if durations else None,
                         "current_revision": d.current_revision})
    elif kind == "runtime-performance":
        q = select(Deployment).where(Deployment.project_id == project_id)
        if deployment_id:
            q = q.where(Deployment.id == deployment_id)
        for d in db.execute(q).scalars():
            ts = monitoring.timeseries(db, d, window_s, 10)["summary"]
            rows.append({"deployment": d.name, **{k: ts.get(k) for k in (
                "requests", "request_rate", "p50_latency_ms", "p95_latency_ms", "p99_latency_ms", "error_rate",
                "timeout_rate", "availability", "cpu_percent", "memory_mb")}})
    elif kind == "data-quality":
        for ds in db.execute(select(Dataset).where(Dataset.project_id == project_id)).scalars():
            vr = db.execute(select(ValidationRun).where(ValidationRun.dataset_id == ds.id)
                            .order_by(ValidationRun.created_at.desc()).limit(1)).scalar_one_or_none()
            rows.append({"dataset": ds.name, "version": ds.version, "rows": ds.row_count,
                         "status": vr.status if vr else "NOT_VALIDATED",
                         "errors": (vr.report or {}).get("summary", {}).get("errors") if vr else None,
                         "warnings": (vr.report or {}).get("summary", {}).get("warnings") if vr else None,
                         "max_null_fraction": max([c.get("null_fraction", 0) for c in (ds.profile or {}).get("columns", {}).values()] or [0])})
        for d in db.execute(select(Deployment).where(Deployment.project_id == project_id,
                                                     Deployment.status.in_(["running", "degraded"]))).scalars():
            dr = monitoring.drift_report(db, d, min(window_s, 86400))
            rows.append({"dataset": f"live:{d.name}", "drift_method": "PSI", "drift_threshold": dr["threshold"],
                         "drift_psi_max": dr["drift_psi_max"], "drifted_features": ",".join(dr["drifted_features"]),
                         "samples": dr["samples"]})
    else:
        raise ApiError(404, "unknown_report",
                       "report must be model-performance, deployment-operations, runtime-performance or data-quality")
    audit.record(db, actor, "report.generated", "report", kind, project_id=project_id, details={"format": fmt})
    if fmt == "csv":
        keys: list[str] = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        return _csv([{k: r.get(k) for k in keys} for r in rows], f"orrery-{kind}.csv")
    if fmt == "html":
        from fastapi.responses import HTMLResponse

        from ..models import Project
        from ..services.cards import report_html

        p = db.get(Project, project_id)
        title = kind.replace("-", " ").title() + " report"
        return HTMLResponse(report_html(title, rows, f"Project {p.name} · window {window_s // 3600} h · print → Save as PDF"))
    return {"report": kind, "generated_at": utcnow().isoformat(), "window_s": window_s, "rows": rows}


# ------------------------------------------------------------------------------ overview
@router.get("/overview", tags=["overview"])
def overview(project_id: str | None = None, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    ids = [project_id] if project_id else member_project_ids(db, actor)
    ids = ids or ["-"]
    deps = list(db.execute(select(Deployment).where(Deployment.project_id.in_(ids), Deployment.status != "deleted")).scalars())
    since = utcnow() - timedelta(hours=1)
    logs = list(db.execute(select(PredictionLog).where(PredictionLog.ts >= since,
                                                       PredictionLog.deployment_id.in_([d.id for d in deps] or ["-"]),
                                                       PredictionLog.role.in_(["primary", "canary"]))).scalars())
    summary = monitoring.service_summary(logs, 3600)
    series = []
    for b in range(12):
        lo = since + timedelta(minutes=5 * b)
        hi = lo + timedelta(minutes=5)
        chunk = [p for p in logs if lo <= (p.ts if p.ts.tzinfo else p.ts.replace(tzinfo=lo.tzinfo)) < hi]
        s = monitoring.service_summary(chunk, 300)
        series.append({"t": lo.isoformat(), "requests": s["requests"], "p95": s["p95_latency_ms"],
                       "error_rate": s["error_rate"]})
    runs = db.execute(select(TrainingRun).where(TrainingRun.project_id.in_(ids)).order_by(TrainingRun.created_at.desc())
                      .limit(8)).scalars()
    agents = list(db.execute(select(Agent)).scalars())
    return {
        "version": __version__,
        "counts": {
            "projects": len([i for i in ids if i != "-"]),
            "datasets": db.execute(select(func.count(Dataset.id)).where(Dataset.project_id.in_(ids))).scalar(),
            "models": db.execute(select(func.count(Model.id)).where(Model.project_id.in_(ids))).scalar(),
            "model_versions": db.execute(select(func.count(ModelVersion.id)).join(Model, Model.id == ModelVersion.model_id)
                                         .where(Model.project_id.in_(ids))).scalar(),
            "active_training": db.execute(select(func.count(TrainingRun.id)).where(
                TrainingRun.project_id.in_(ids), TrainingRun.status.in_(["queued", "running"]))).scalar(),
            "deployments": len(deps),
            "healthy_deployments": sum(1 for d in deps if d.status == "running"),
            "unhealthy_deployments": sum(1 for d in deps if d.status in ("degraded", "failed")),
            "open_alerts": db.execute(select(func.count(Alert.id)).where(Alert.status == "open",
                                                                         (Alert.project_id.in_(ids)) | Alert.project_id.is_(None))).scalar(),
            "agents_connected": sum(1 for a in agents if a.status == "connected"),
            "agents_total": len(agents),
        },
        "traffic": summary, "traffic_series": series,
        "deployments_by_environment": _group(deps),
        "compute": [{"agent": a.name, "status": a.status, **(a.resources or {}),
                     "gpus": (a.capabilities or {}).get("gpus", [])} for a in agents],
        "recent_runs": [{"id": r.id, "name": r.name, "template": r.template, "status": r.status,
                         "metrics": r.metrics, "created_at": r.created_at.isoformat()} for r in runs],
        "recent_alerts": [serialize(a) for a in db.execute(select(Alert).where(
            (Alert.project_id.in_(ids)) | Alert.project_id.is_(None)).order_by(Alert.created_at.desc()).limit(6)).scalars()],
        "recent_events": [serialize(e) for e in db.execute(select(AuditEvent).where(
            (AuditEvent.project_id.in_(ids)) | AuditEvent.project_id.is_(None)).order_by(AuditEvent.seq.desc()).limit(10)).scalars()],
    }


def _group(deps: list[Deployment]) -> dict[str, int]:
    out: dict[str, int] = {}
    for d in deps:
        out[d.environment_id] = out.get(d.environment_id, 0) + 1
    return out
