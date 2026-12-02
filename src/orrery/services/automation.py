"""Automation: schedules & triggers, controlled retraining chains, and the rollout guard.

Schedules (FR-FE-06, FR-DATA-05, Phase 3 "retraining triggers")
    action  pipeline | retrain | ingest | scenario
    trigger {"type": "cron", "cron": "0 2 * * *"}                         (UTC)
            {"type": "alert", "rule_id"?, "deployment_id"?, "min_severity"?, "min_interval_s": 3600}

Controlled retraining (BRD §2.3: no promotion without configurable quality gates)
    retrain → (on success) evaluate with gates → (only if gates pass and deploy_to is set) roll out,
    optionally as a canary guarded by automatic analysis. Every hop is audited and notified.

Rollout guard (Phase 3 "automated rollback policies")
    * canary analysis: compares the canary revision with its baseline on live traffic; aborts on error/latency
      regressions, promotes after the bake time when healthy;
    * auto-rollback: a freshly rolled-out revision that breaches error/latency limits is rolled back.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .. import audit
from ..cron import CronError, next_run, validate
from ..models import (
    Alert,
    Dataset,
    DataSource,
    Deployment,
    DeploymentRevision,
    EvaluationRun,
    Experiment,
    Pipeline,
    PredictionLog,
    ScenarioSuite,
    Schedule,
    ScheduleRun,
    TrainingRun,
    utcnow,
)
from .notify import notify

log = logging.getLogger("orrery.automation")
ACTIONS = ("pipeline", "retrain", "ingest", "scenario", "kb_refresh")
SEVERITY_ORDER = {"info": 0, "warning": 1, "critical": 2}


class AutomationError(Exception):
    pass


def _aware(t):
    return t if t is None or t.tzinfo else t.replace(tzinfo=utcnow().tzinfo)


# ------------------------------------------------------------------------------------------ schedules


def validate_schedule(db: Session, project_id: str, action: str, target_id: str, params: dict[str, Any],
                      trigger: dict[str, Any]) -> None:
    if action not in ACTIONS:
        raise AutomationError(f"action must be one of {ACTIONS}")
    from ..models import KnowledgeBase

    model = {"pipeline": Pipeline, "retrain": TrainingRun, "ingest": DataSource, "scenario": ScenarioSuite,
             "kb_refresh": KnowledgeBase}[action]
    target = db.get(model, target_id)
    if target is None or getattr(target, "project_id", None) != project_id:
        raise AutomationError(f"{action} target {target_id} not found in this project")
    if action == "scenario":
        dep = db.get(Deployment, params.get("deployment_id") or "")
        if dep is None or dep.project_id != project_id:
            raise AutomationError("scenario schedules need params.deployment_id of a deployment in this project")
    if action == "retrain" and params.get("deploy_to"):
        dep = db.get(Deployment, params["deploy_to"])
        if dep is None or dep.project_id != project_id:
            raise AutomationError("params.deploy_to must be a deployment in this project")
        if not params.get("gates"):
            raise AutomationError("automatic deployment requires quality gates (params.gates)")
    ttype = trigger.get("type")
    if ttype == "cron":
        try:
            validate(trigger.get("cron", ""))
        except CronError as e:
            raise AutomationError(f"invalid cron: {e}") from e
    elif ttype == "alert":
        if trigger.get("min_severity") and trigger["min_severity"] not in SEVERITY_ORDER:
            raise AutomationError("min_severity must be info, warning or critical")
    elif ttype != "manual":
        raise AutomationError("trigger.type must be cron, alert or manual")


def schedule_next(sch: Schedule) -> None:
    sch.next_run_at = next_run(sch.trigger["cron"]) if (sch.trigger or {}).get("type") == "cron" and sch.enabled else None


def _latest_dataset(db: Session, ds: Dataset) -> Dataset:
    v = db.execute(select(func.max(Dataset.version)).where(Dataset.project_id == ds.project_id,
                                                           Dataset.name == ds.name)).scalar()
    return db.execute(select(Dataset).where(Dataset.project_id == ds.project_id, Dataset.name == ds.name,
                                            Dataset.version == v)).scalar_one()


def execute(db: Session, sch: Schedule, reason: str, actor: audit.Actor | None = None) -> ScheduleRun:
    """Fire a schedule once. Failures are recorded on the run (never raised into control loops)."""
    from . import data as data_svc
    from . import lifecycle, testing

    actor = actor or audit.Actor(None, f"schedule:{sch.name}", "system")
    p = sch.params or {}
    run = ScheduleRun(schedule_id=sch.id, reason=reason, status="started", detail={})
    sch.last_run_at = utcnow()  # stamped first so re-entrant alert triggers respect the cooldown
    try:
        if sch.action == "pipeline":
            pipe = db.get(Pipeline, sch.target_id)
            if p.get("latest_version", True):
                pipe = db.execute(select(Pipeline).where(Pipeline.project_id == pipe.project_id, Pipeline.name == pipe.name)
                                  .order_by(Pipeline.version.desc()).limit(1)).scalar_one()
            pr = lifecycle.run_pipeline(db, actor, pipe, p.get("environment_id"))
            run.detail = {"pipeline_run_id": pr.id, "pipeline_version": pipe.version}
        elif sch.action == "retrain":
            base = db.get(TrainingRun, sch.target_id)
            ds = db.get(Dataset, base.dataset_id)
            if p.get("dataset_id"):
                ds = db.get(Dataset, p["dataset_id"])
            elif p.get("dataset", "latest") == "latest":
                ds = _latest_dataset(db, ds)
            exp = db.get(Experiment, base.experiment_id)
            code = None
            if base.code_ref and base.code_ref.startswith(("file:", "s3://")):
                from ..storage import get_store

                code = get_store().read_bytes(base.code_ref)
            new = lifecycle.start_training(
                db, actor, project_id=base.project_id, dataset=ds, template=base.template, task_type=base.task_type,
                target=base.target_column, params=p.get("params", base.params), experiment=exp.name if exp else "default",
                name=f"{base.name or base.template} · {sch.name}", seed=base.seed,
                test_size=(base.config or {}).get("test_size", 0.2),
                exclude_columns=(base.config or {}).get("exclude_columns", []),
                environment_id=p.get("environment_id", base.environment_id), resources=base.resources,
                register_as=p.get("register_as") or base.register_as, code=code,
                allow_warnings=bool(p.get("allow_warnings")), override_reason=f"schedule {sch.name}",
                parent_run_id=base.id, tuning=(base.config or {}).get("tuning"))
            if p.get("gates"):
                new.config = {**(new.config or {}), "post": {
                    "schedule_id": sch.id, "gates": p["gates"], "eval_dataset_id": p.get("eval_dataset_id"),
                    "split": p.get("eval_split"), "deploy_to": p.get("deploy_to"),
                    "strategy": p.get("strategy", "canary"), "canary_weight": int(p.get("canary_weight", 10)),
                    "analysis": p.get("analysis") or {}}}
            run.detail = {"training_run_id": new.id, "dataset": f"{ds.name}:v{ds.version}"}
        elif sch.action == "ingest":
            src = db.get(DataSource, sch.target_id)
            ds = data_svc.ingest_source(db, src, actor, p.get("dataset_name"), p.get("target_column"))
            vr = data_svc.validate(db, ds, actor)
            run.detail = {"dataset_id": ds.id, "version": ds.version, "validation": vr.status}
            if vr.status == "FAIL":
                notify(db, sch.project_id, "automation.ingest_failed_validation",
                       f"Scheduled ingest '{sch.name}' produced a dataset that FAILED validation",
                       f"{ds.name} v{ds.version}: {vr.report['summary']}", severity="warning", link=f"/data/{ds.id}")
        elif sch.action == "kb_refresh":
            from .kb_sources import refresh_async

            # downloads happen in the background, never inside the scheduler's transaction
            refresh_async(sch.target_id, build=p.get("build", True), actor_name=f"schedule:{sch.name}")
            run.detail = {"knowledge_base_id": sch.target_id, "queued": True}
        elif sch.action == "scenario":
            suite = db.get(ScenarioSuite, sch.target_id)
            dep = db.get(Deployment, p["deployment_id"])
            sr = testing.execute_suite(db, actor, suite, dep)
            run.detail = {"scenario_run_id": sr.id, **sr.summary}
            if sr.status != "passed":
                from .monitoring import raise_alert

                raise_alert(db, project_id=sch.project_id, dedup_key=f"scenario:{sch.id}",
                            severity="critical" if sr.summary["failed_critical"] else "warning",
                            title=f"Scenario suite '{suite.name}' failing on {dep.name}",
                            message=f"{sr.summary['failed']}/{sr.summary['total']} scenarios failed "
                                    f"({sr.summary['failed_critical']} critical).", deployment_id=dep.id)
    except Exception as e:  # noqa: BLE001 - recorded, surfaced, never crashes the scheduler
        run.status, run.error = "failed", str(e)[:2000]
        notify(db, sch.project_id, "automation.failed", f"Automation '{sch.name}' failed", str(e)[:800],
               severity="warning", link="/automation")
    sch.last_status = run.status
    db.add(run)
    db.flush()
    audit.record(db, actor, "schedule.fired", "schedule", sch.id, project_id=sch.project_id,
                 result="failure" if run.status == "failed" else "success",
                 details={"reason": reason, "action": sch.action, **run.detail, "error": run.error})
    return run


def tick(db: Session) -> int:
    """Fire every due cron schedule exactly once (leader-elected control loop)."""
    now = utcnow()
    fired = 0
    for sch in db.execute(select(Schedule).where(Schedule.enabled.is_(True))).scalars():
        if (sch.trigger or {}).get("type") != "cron":
            continue
        if sch.next_run_at is None:
            schedule_next(sch)
            continue
        if _aware(sch.next_run_at) <= now:
            sch.next_run_at = next_run(sch.trigger["cron"], now)  # advance first: no double-fire on retry
            execute(db, sch, "cron")
            fired += 1
    return fired


def on_alert(db: Session, alert: Alert) -> None:
    """Event trigger: fire alert-bound schedules (e.g. drift alert → controlled retraining)."""
    for sch in db.execute(select(Schedule).where(Schedule.enabled.is_(True), Schedule.project_id == alert.project_id)).scalars():
        t = sch.trigger or {}
        if t.get("type") != "alert":
            continue
        if t.get("rule_id") and t["rule_id"] != alert.rule_id:
            continue
        if t.get("deployment_id") and t["deployment_id"] != alert.deployment_id:
            continue
        if SEVERITY_ORDER.get(alert.severity, 0) < SEVERITY_ORDER.get(t.get("min_severity", "info"), 0):
            continue
        last = _aware(sch.last_run_at)
        if last and (utcnow() - last).total_seconds() < int(t.get("min_interval_s", 3600)):
            db.add(ScheduleRun(schedule_id=sch.id, reason=f"alert:{alert.id}", status="skipped",
                               detail={"why": "min_interval_s cooldown"}))
            continue
        execute(db, sch, f"alert:{alert.id}")


# ------------------------------------------------------------------------------------------ chains


def after_training(db: Session, run: TrainingRun) -> None:
    """Never lets a chain error turn a successful training run into a failed one."""
    post = (run.config or {}).get("post")
    if not post:
        return
    try:
        with db.begin_nested():
            _evaluate_after_training(db, run, post)
    except Exception as e:  # noqa: BLE001
        notify(db, run.project_id, "automation.chain_failed", "Automated evaluation could not start", str(e)[:800],
               severity="warning", link=f"/runs/{run.id}")


def _evaluate_after_training(db: Session, run: TrainingRun, post: dict[str, Any]) -> None:
    from ..models import ModelVersion
    from . import lifecycle

    if not run.model_version_id:
        notify(db, run.project_id, "automation.chain_stopped", "Automated retraining produced no model version",
               "Set register_as on the base run or schedule to evaluate and deploy automatically.", severity="warning")
        return
    mv = db.get(ModelVersion, run.model_version_id)
    ds = db.get(Dataset, post.get("eval_dataset_id") or run.dataset_id)
    actor = audit.Actor(None, "automation", "system")
    ev = lifecycle.start_evaluation(db, actor, mv, ds, post["gates"], post.get("split"), run.environment_id,
                                    allow_warnings=True)
    ev.post = post


def after_evaluation(db: Session, ev: EvaluationRun, passed: bool) -> None:
    post = ev.post or {}
    if not post:
        return
    try:
        with db.begin_nested():
            _deploy_after_evaluation(db, ev, passed, post)
    except Exception as e:  # noqa: BLE001
        notify(db, None, "automation.chain_failed", "Automated rollout step failed", str(e)[:800], severity="warning")


def _deploy_after_evaluation(db: Session, ev: EvaluationRun, passed: bool, post: dict[str, Any]) -> None:
    from ..models import ModelVersion
    from . import deployments

    mv = db.get(ModelVersion, ev.model_version_id)
    if not passed:
        notify(db, None, "automation.gates_blocked", f"Automated retraining blocked: v{mv.version} failed quality gates",
               "\n".join(g["message"] for g in ev.gate_results), severity="warning", link=f"/models/{mv.model_id}")
        return
    if not post.get("deploy_to"):
        return
    dep = db.get(Deployment, post["deploy_to"])
    actor = audit.Actor(None, "automation", "system")
    try:
        strategy = post.get("strategy", "canary")
        deployments.update(db, actor, dep, mv, strategy=strategy, canary_weight=post.get("canary_weight", 10),
                           analysis=(post.get("analysis") or {"auto_promote": True}) if strategy == "canary" else None,
                           reason=f"automated retraining (schedule {post.get('schedule_id')}) — gates passed")
    except Exception as e:  # noqa: BLE001
        notify(db, dep.project_id, "automation.deploy_failed", f"Automated rollout to {dep.name} not started", str(e),
               severity="warning", link=f"/deployments/{dep.id}")


# ------------------------------------------------------------------------------------------ rollout guard


def _rev_logs(db: Session, dep: Deployment, revision: int, since) -> list[PredictionLog]:
    return list(db.execute(select(PredictionLog).where(
        PredictionLog.deployment_id == dep.id, PredictionLog.revision == revision, PredictionLog.ts >= since,
        PredictionLog.role.in_(["primary", "canary"]))).scalars())


def analyze_canary(db: Session, dep: Deployment) -> dict[str, Any] | None:
    from .monitoring import service_summary

    st = dep.strategy or {}
    cfg = st.get("analysis")
    if st.get("type") != "canary" or not cfg:
        return None
    rev = db.execute(select(DeploymentRevision).where(DeploymentRevision.deployment_id == dep.id,
                                                      DeploymentRevision.revision == dep.current_revision)).scalar_one()
    started = _aware(rev.finished_at or rev.created_at)
    cand = service_summary(_rev_logs(db, dep, dep.current_revision, started), 1)
    base = service_summary(_rev_logs(db, dep, st["baseline_revision"], started), 1)
    elapsed = (utcnow() - started).total_seconds()
    verdict, why = "observing", []
    if cand["requests"] >= int(cfg.get("min_requests", 50)):
        if cand["error_rate"] > base["error_rate"] + float(cfg.get("max_error_rate_delta", 0.02)):
            why.append(f"error rate {cand['error_rate']:.2%} vs baseline {base['error_rate']:.2%}")
        if cand["p95_latency_ms"] and base["p95_latency_ms"] and \
                cand["p95_latency_ms"] > float(cfg.get("max_p95_ratio", 1.5)) * base["p95_latency_ms"]:
            why.append(f"p95 {cand['p95_latency_ms']:.1f}ms vs baseline {base['p95_latency_ms']:.1f}ms")
        verdict = "fail" if why else ("pass" if elapsed >= float(cfg.get("bake_s", 900)) else "healthy")
    return {"verdict": verdict, "reasons": why, "elapsed_s": round(elapsed), "checked_at": utcnow().isoformat(),
            "canary": {k: cand[k] for k in ("requests", "error_rate", "p95_latency_ms")},
            "baseline": {k: base[k] for k in ("requests", "error_rate", "p95_latency_ms")}}


def rollout_guard(db: Session) -> list[str]:
    from .deployments import DeploymentError, finish_canary, rollback
    from .monitoring import service_summary

    actions: list[str] = []
    system = audit.Actor(None, "rollout-guard", "system")
    for dep in db.execute(select(Deployment).where(Deployment.status.in_(["running", "degraded"]))).scalars():
        st = dep.strategy or {}
        if st.get("type") == "canary":
            res = analyze_canary(db, dep)
            if res is None:
                continue
            cfg = st["analysis"]
            dep.strategy = {**st, "analysis_state": res}
            if res["verdict"] == "fail" and cfg.get("auto_abort", True):
                finish_canary(db, system, dep, promote=False, reason="canary analysis failed: " + "; ".join(res["reasons"]))
                notify(db, dep.project_id, "deployment.canary_auto_aborted", f"Canary on {dep.name} aborted automatically",
                       "; ".join(res["reasons"]), severity="critical", link=f"/deployments/{dep.id}")
                actions.append(f"abort:{dep.name}")
            elif res["verdict"] == "pass" and cfg.get("auto_promote", True):
                finish_canary(db, system, dep, promote=True,
                              reason=f"canary analysis passed after {res['elapsed_s']}s on {res['canary']['requests']} requests")
                notify(db, dep.project_id, "deployment.canary_auto_promoted", f"Canary on {dep.name} promoted automatically",
                       f"{res['canary']['requests']} requests · error rate {res['canary']['error_rate']:.2%}",
                       link=f"/deployments/{dep.id}")
                actions.append(f"promote:{dep.name}")
            continue
        pol = (dep.serving or {}).get("auto_rollback") or {}
        if not pol.get("enabled"):
            continue
        rev = db.execute(select(DeploymentRevision).where(DeploymentRevision.deployment_id == dep.id,
                                                          DeploymentRevision.revision == dep.current_revision)).scalar_one_or_none()
        if rev is None or rev.revision <= 1 or (rev.config or {}).get("rollback_of") or (rev.config or {}).get("auto_rolled_back"):
            continue
        live_since = _aware(rev.finished_at or rev.created_at)
        if (utcnow() - live_since).total_seconds() > int(pol.get("within_s", 3600)):
            continue
        window_start = max(live_since, utcnow() - timedelta(seconds=int(pol.get("window_s", 300))))
        s = service_summary(_rev_logs(db, dep, rev.revision, window_start), 1)
        if s["requests"] < int(pol.get("min_requests", 20)):
            continue
        breaches = []
        if pol.get("max_error_rate") is not None and s["error_rate"] > float(pol["max_error_rate"]):
            breaches.append(f"error rate {s['error_rate']:.2%} > {float(pol['max_error_rate']):.2%}")
        if pol.get("max_p95_ms") and s["p95_latency_ms"] and s["p95_latency_ms"] > float(pol["max_p95_ms"]):
            breaches.append(f"p95 {s['p95_latency_ms']:.1f}ms > {pol['max_p95_ms']}ms")
        if not breaches:
            continue
        rev.config = {**rev.config, "auto_rolled_back": True}
        try:
            rollback(db, system, dep, reason="auto-rollback: " + "; ".join(breaches))
            notify(db, dep.project_id, "deployment.auto_rolled_back", f"{dep.name} r{rev.revision} rolled back automatically",
                   "; ".join(breaches), severity="critical", link=f"/deployments/{dep.id}")
            actions.append(f"rollback:{dep.name}")
        except DeploymentError as e:
            notify(db, dep.project_id, "deployment.auto_rollback_impossible", f"{dep.name} is breaching but cannot roll back",
                   f"{'; '.join(breaches)} — {e}", severity="critical", link=f"/deployments/{dep.id}")
    return actions
