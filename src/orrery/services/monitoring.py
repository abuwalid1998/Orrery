"""Monitoring: service metrics, drift, online quality, shadow comparison, alerts, autoscaling.

Offline evaluation metrics, online (label-backed) metrics, and proxy indicators are
kept strictly separate — live F1/recall are only computed when feedback labels exist.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import timedelta
from typing import Any

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from .. import audit
from ..config import get_settings
from ..models import (
    Alert,
    AlertRule,
    Dataset,
    Deployment,
    Feedback,
    ModelVersion,
    PredictionLog,
    ResourceSample,
    ShadowTest,
    TrainingRun,
    utcnow,
)
from .notify import notify

METRICS = {
    "error_rate": "Fraction of requests answered with HTTP 5xx/timeout",
    "client_error_rate": "Fraction of requests rejected with HTTP 4xx (e.g. contract violations)",
    "p50_latency_ms": "Median end-to-end latency",
    "p95_latency_ms": "95th percentile latency",
    "p99_latency_ms": "99th percentile latency",
    "request_rate": "Requests per second",
    "drift_psi_max": "Largest Population Stability Index across input features",
    "prediction_drift_psi": "PSI of the prediction distribution vs. the training baseline",
    "availability": "Fraction of healthy replicas",
    "cpu_percent": "Runtime CPU utilisation (sum across replicas)",
    "memory_mb": "Runtime resident memory (sum across replicas)",
}
LLM_METRICS = {
    "llm_error_rate": "Share of LLM gateway requests that failed",
    "llm_p95_latency_ms": "95th percentile end-to-end latency of the route",
    "llm_ttft_p95_ms": "95th percentile time to first token (streaming)",
    "llm_thumbs_down_rate": "Share of rated answers that users rated down",
    "llm_faithfulness": "Mean share of answer sentences supported by the retrieved sources (RAG routes)",
    "llm_unknown_rate": "Share of RAG answers that said the sources do not cover the question",
    "llm_injection_rate": "Share of RAG requests where retrieved passages looked like prompt injection",
    "llm_cost_usd": "Total spend of the route in the window (USD)",
}


def llm_metric(db: Session, route: str, metric: str, window_s: int) -> tuple[float | None, int]:
    from ..models import LLMRequestLog

    since = utcnow() - timedelta(seconds=window_s)
    rows = list(db.execute(select(LLMRequestLog).where(LLMRequestLog.connection_name == route,
                                                       LLMRequestLog.ts >= since)).scalars())
    if metric == "llm_error_rate":
        return (sum(r.status >= 500 or r.status in (408, 429) for r in rows) / len(rows) if rows else None), len(rows)
    ok = [r for r in rows if r.status < 400]
    if metric == "llm_p95_latency_ms":
        return _pct([r.latency_ms for r in ok], 95), len(ok)
    if metric == "llm_ttft_p95_ms":
        vals = [r.ttft_ms for r in ok if r.ttft_ms is not None]
        return _pct(vals, 95), len(vals)
    if metric == "llm_thumbs_down_rate":
        rated = [r.feedback_score for r in rows if r.feedback_score is not None]
        return (sum(s < 0 for s in rated) / len(rated) if rated else None), len(rated)
    q = [r.quality for r in ok if r.quality]
    if metric == "llm_faithfulness":
        vals = [x["faithfulness"] for x in q if x.get("faithfulness") is not None]
        return (sum(vals) / len(vals) if vals else None), len(vals)
    if metric == "llm_unknown_rate":
        return (sum(bool(x.get("said_unknown")) for x in q) / len(q) if q else None), len(q)
    if metric == "llm_injection_rate":
        return (sum(bool(x.get("injection_flagged")) for x in q) / len(q) if q else None), len(q)
    if metric == "llm_cost_usd":
        return (sum(r.cost_usd or 0 for r in rows) if rows else None), len(rows)
    raise ValueError(f"unknown LLM metric {metric}")


def _pct(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def _logs(db: Session, dep_id: str, since, roles=("primary", "canary")) -> list[PredictionLog]:
    return list(db.execute(select(PredictionLog).where(PredictionLog.deployment_id == dep_id, PredictionLog.ts >= since,
                                                       PredictionLog.role.in_(roles)).order_by(PredictionLog.ts)).scalars())


def service_summary(logs: list[PredictionLog], window_s: float) -> dict[str, Any]:
    n = len(logs)
    lat = [p.latency_ms for p in logs if p.status_code < 400]
    s5 = sum(1 for p in logs if p.status_code >= 500)
    s4 = sum(1 for p in logs if 400 <= p.status_code < 500)
    timeouts = sum(1 for p in logs if p.status_code == 504)
    return {
        "requests": n, "success": n - s4 - s5, "client_errors": s4, "server_errors": s5, "timeouts": timeouts,
        "error_rate": s5 / n if n else 0.0, "client_error_rate": s4 / n if n else 0.0,
        "timeout_rate": timeouts / n if n else 0.0,
        "request_rate": n / window_s if window_s else 0.0,
        "p50_latency_ms": _pct(lat, 50), "p90_latency_ms": _pct(lat, 90), "p95_latency_ms": _pct(lat, 95),
        "p99_latency_ms": _pct(lat, 99), "mean_latency_ms": float(np.mean(lat)) if lat else None,
    }


def timeseries(db: Session, dep: Deployment, window_s: int = 3600, buckets: int = 30) -> dict[str, Any]:
    now = utcnow()
    since = now - timedelta(seconds=window_s)
    logs = _logs(db, dep.id, since)
    step = window_s / buckets
    series = []
    grouped: dict[int, list[PredictionLog]] = defaultdict(list)
    for p in logs:
        ts = p.ts if p.ts.tzinfo else p.ts.replace(tzinfo=now.tzinfo)
        grouped[min(int((ts - since).total_seconds() // step), buckets - 1)].append(p)
    res = list(db.execute(select(ResourceSample).where(ResourceSample.deployment_id == dep.id, ResourceSample.ts >= since)
                          .order_by(ResourceSample.ts)).scalars())
    rgroup: dict[int, list[ResourceSample]] = defaultdict(list)
    for r in res:
        ts = r.ts if r.ts.tzinfo else r.ts.replace(tzinfo=now.tzinfo)
        rgroup[min(int((ts - since).total_seconds() // step), buckets - 1)].append(r)
    for b in range(buckets):
        s = service_summary(grouped.get(b, []), step)
        rs = rgroup.get(b, [])
        series.append({
            "t": (since + timedelta(seconds=b * step)).isoformat(),
            "requests": s["requests"], "rps": round(s["request_rate"], 4), "error_rate": round(s["error_rate"], 4),
            "p50": s["p50_latency_ms"], "p95": s["p95_latency_ms"], "p99": s["p99_latency_ms"],
            "cpu": round(float(np.mean([r.cpu_percent for r in rs])), 2) if rs else None,
            "memory_mb": round(float(np.mean([r.memory_mb for r in rs])), 1) if rs else None,
            "replicas": rs[-1].replicas if rs else None,
        })
    summary = service_summary(logs, window_s)
    last = res[-1] if res else None
    healthy = [i for i in (dep.instances or []) if i.get("healthy", True)]
    summary.update(cpu_percent=last.cpu_percent if last else None, memory_mb=last.memory_mb if last else None,
                   restarts=last.restarts if last else 0, replicas=dep.replicas,
                   availability=(len(healthy) / len(dep.instances)) if dep.instances else (1.0 if dep.status == "running" else 0.0))
    by_rev = Counter(p.revision for p in logs)
    return {"window_s": window_s, "summary": summary, "series": series, "by_revision": dict(by_rev),
            "definitions": METRICS}


# --------------------------------------------------------------------------------- drift


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    e = expected / expected.sum() if expected.sum() else expected
    a = actual / actual.sum() if actual.sum() else actual
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def _baseline(db: Session, dep: Deployment) -> tuple[dict[str, Any], dict[str, Any] | None]:
    mv = db.get(ModelVersion, dep.model_version_id)
    profile: dict[str, Any] = {}
    if mv and mv.run_id:
        run = db.get(TrainingRun, mv.run_id)
        ds = db.get(Dataset, run.dataset_id) if run else None
        if ds:
            profile = ds.profile.get("columns", {})
    pred_base = (mv.lineage.get("manifest") or {}).get("prediction_baseline") if mv else None
    return profile, pred_base


def drift_report(db: Session, dep: Deployment, window_s: int = 3600, threshold: float = 0.2) -> dict[str, Any]:
    since = utcnow() - timedelta(seconds=window_s)
    logs = [p for p in _logs(db, dep.id, since) if p.status_code == 200 and p.inputs is not None]
    profile, pred_base = _baseline(db, dep)
    features: dict[str, Any] = {}
    records = []
    for p in logs:
        if isinstance(p.inputs, list):
            records.extend(r for r in p.inputs if isinstance(r, dict))
        elif isinstance(p.inputs, dict):
            records.append(p.inputs)
    for col, base in profile.items():
        vals = [r.get(col) for r in records if col in r]
        if not vals:
            continue
        missing = sum(1 for v in vals if v is None) / len(vals)
        entry: dict[str, Any] = {"samples": len(vals), "missing_rate": round(missing, 4),
                                 "baseline_missing_rate": base.get("null_fraction")}
        if "histogram" in base:
            nums = [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if nums:
                edges = np.asarray(base["histogram"]["edges"], dtype=float)
                inner = np.clip(nums, edges[0], edges[-1])
                actual, _ = np.histogram(inner, bins=edges)
                entry["psi"] = round(psi(np.asarray(base["histogram"]["counts"], dtype=float), actual.astype(float)), 4)
                entry["mean"], entry["baseline_mean"] = round(float(np.mean(nums)), 4), base.get("mean")
                lo, hi = base.get("p01"), base.get("p99")
                if lo is not None and hi is not None:
                    entry["out_of_range_rate"] = round(sum(1 for x in nums if x < lo or x > hi) / len(nums), 4)
        elif "top_values" in base:
            cats = Counter(str(v) for v in vals if v is not None)
            keys = list(base["top_values"]) + ["__other__"]
            exp = np.asarray([base["top_values"][k] for k in base["top_values"]] + [base.get("other_count", 0)], dtype=float)
            act = np.asarray([cats.get(k, 0) for k in base["top_values"]] +
                             [sum(v for k, v in cats.items() if k not in base["top_values"])], dtype=float)
            entry["psi"] = round(psi(exp, act), 4)
            entry["unseen_categories"] = sorted(k for k in cats if k not in base["top_values"])[:10]
            _ = keys
        if "psi" in entry:
            entry["drifted"] = entry["psi"] >= threshold
        features[col] = entry
    pred_psi = None
    if isinstance(pred_base, dict) and pred_base and "mean" not in pred_base:
        preds = Counter()
        for p in logs:
            outs = p.outputs if isinstance(p.outputs, list) else [p.outputs]
            for o in outs:
                if isinstance(o, dict) and "prediction" in o:
                    preds[str(o["prediction"])] += 1
        if preds:
            ks = sorted(set(pred_base) | set(preds))
            pred_psi = round(psi(np.asarray([pred_base.get(k, 0) for k in ks], float),
                                 np.asarray([preds.get(k, 0) for k in ks], float)), 4)
    psis = [f["psi"] for f in features.values() if "psi" in f]
    return {
        "window_s": window_s, "method": "Population Stability Index (10 baseline bins; categorical top-20 + other)",
        "threshold": threshold, "samples": len(records), "features": features,
        "drift_psi_max": max(psis) if psis else None,
        "drifted_features": [k for k, v in features.items() if v.get("drifted")],
        "prediction_drift_psi": pred_psi,
        "baseline": "training dataset profile" if profile else "unavailable (model not trained on the platform)",
    }


def online_quality(db: Session, dep: Deployment, window_s: int = 7 * 86400) -> dict[str, Any]:
    """Label-backed online metrics; never presented without ground truth."""
    from ..ml.metrics import evaluate

    since = utcnow() - timedelta(seconds=window_s)
    fb = {f.request_id: f.label for f in db.execute(select(Feedback).where(Feedback.deployment_id == dep.id,
                                                                            Feedback.ts >= since)).scalars()}
    if not fb:
        return {"available": False, "labeled": 0,
                "note": "No ground-truth feedback received. Online accuracy/F1/recall cannot be computed from "
                        "unlabeled predictions; send labels to /inference/v1/deployments/{name}/feedback."}
    y_true, y_pred = [], []
    for p in db.execute(select(PredictionLog).where(PredictionLog.deployment_id == dep.id,
                                                    PredictionLog.request_id.in_(list(fb)),
                                                    PredictionLog.role.in_(["primary", "canary"]),
                                                    PredictionLog.status_code == 200)).scalars():
        out = p.outputs[0] if isinstance(p.outputs, list) else p.outputs
        if isinstance(out, dict) and "prediction" in out:
            y_true.append(fb[p.request_id])
            y_pred.append(out["prediction"])
    if not y_true:
        return {"available": False, "labeled": len(fb), "note": "feedback could not be matched to logged predictions"}
    mv = db.get(ModelVersion, dep.model_version_id)
    task = (mv.lineage.get("manifest") or {}).get("task_type", "classification") if mv else "classification"
    try:
        if task == "classification":
            res = evaluate(task, [str(x) for x in y_true], [str(x) for x in y_pred])
        else:
            res = evaluate(task, y_true, y_pred)
    except Exception as e:  # noqa: BLE001
        return {"available": False, "labeled": len(y_true), "note": f"could not compute metrics: {e}"}
    offline = {k.removeprefix("test_"): v for k, v in (mv.metrics or {}).items()} if mv else {}
    return {"available": True, "labeled": len(y_true), "metrics": res["metrics"], "definitions": res["definitions"],
            "offline_metrics": offline, "note": "online metrics from production outcomes (feedback labels)"}


# --------------------------------------------------------------------------------- shadow


def shadow_report(db: Session, st: ShadowTest) -> dict[str, Any]:
    prim = {p.request_id: p for p in db.execute(select(PredictionLog).where(
        PredictionLog.deployment_id == st.primary_deployment_id, PredictionLog.ts >= st.created_at,
        PredictionLog.role.in_(["primary", "canary"]))).scalars()}
    shad = list(db.execute(select(PredictionLog).where(PredictionLog.shadow_test_id == st.id)).scalars())
    pairs = [(prim[s.request_id], s) for s in shad if s.request_id in prim]
    agree, diffs, compared = 0, [], 0
    for p, s in pairs:
        if p.status_code != 200 or s.status_code != 200:
            continue
        po = p.outputs[0] if isinstance(p.outputs, list) else p.outputs
        so = s.outputs[0] if isinstance(s.outputs, list) else s.outputs
        if not (isinstance(po, dict) and isinstance(so, dict)):
            continue
        compared += 1
        a, b = po.get("prediction"), so.get("prediction")
        if a == b:
            agree += 1
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            diffs.append(abs(float(a) - float(b)))
        elif po.get("score") is not None and so.get("score") is not None:
            diffs.append(abs(float(po["score"]) - float(so["score"])))
    ps = service_summary([p for p, _ in pairs], 1)
    ss = service_summary(shad, 1)
    primary_total = len(prim)
    prim_dep, shad_dep = db.get(Deployment, st.primary_deployment_id), db.get(Deployment, st.shadow_deployment_id)
    pmv = db.get(ModelVersion, prim_dep.model_version_id) if prim_dep else None
    smv = db.get(ModelVersion, shad_dep.model_version_id) if shad_dep else None
    return {
        "shadow_test_id": st.id, "status": st.status,
        "primary": {"deployment": prim_dep.name if prim_dep else None, "model_version": pmv.version if pmv else None,
                    "p50_latency_ms": ps["p50_latency_ms"], "p95_latency_ms": ps["p95_latency_ms"],
                    "error_rate": ps["error_rate"]},
        "shadow": {"deployment": shad_dep.name if shad_dep else None, "model_version": smv.version if smv else None,
                   "p50_latency_ms": ss["p50_latency_ms"], "p95_latency_ms": ss["p95_latency_ms"],
                   "error_rate": ss["error_rate"]},
        "primary_requests": primary_total, "mirrored_requests": len(shad), "paired": len(pairs), "compared": compared,
        "coverage": round(len(shad) / primary_total, 4) if primary_total else 0.0,
        "agreement_rate": round(agree / compared, 4) if compared else None,
        "output_difference": {"mean": round(float(np.mean(diffs)), 6) if diffs else None,
                              "max": round(float(np.max(diffs)), 6) if diffs else None,
                              "p95": round(float(np.percentile(diffs, 95)), 6) if diffs else None},
        "limitations": "Agreement measures consistency between models, not correctness. Without ground-truth "
                       "labels neither model's accuracy can be established from shadow traffic alone.",
    }


# --------------------------------------------------------------------------------- alerts


def metric_value(db: Session, dep: Deployment, metric: str, window_s: int) -> tuple[float | None, int]:
    if metric in ("drift_psi_max", "prediction_drift_psi"):
        rep = drift_report(db, dep, window_s)
        return rep.get(metric), rep["samples"]
    if metric == "availability":
        insts = dep.instances or []
        return ((sum(1 for i in insts if i.get("healthy", True)) / len(insts)) if insts else 0.0), max(len(insts), 1)
    if metric in ("cpu_percent", "memory_mb"):
        r = db.execute(select(ResourceSample).where(ResourceSample.deployment_id == dep.id)
                       .order_by(ResourceSample.ts.desc()).limit(1)).scalar_one_or_none()
        return (getattr(r, metric) if r else None), 1 if r else 0
    logs = _logs(db, dep.id, utcnow() - timedelta(seconds=window_s))
    return service_summary(logs, window_s).get(metric), len(logs)


def _cmp(v: float, op: str, t: float) -> bool:
    return {">": v > t, ">=": v >= t, "<": v < t, "<=": v <= t, "==": v == t}[op]


def raise_alert(db: Session, *, project_id: str | None, dedup_key: str, severity: str, title: str, message: str,
                value: float | None = None, rule: AlertRule | None = None, deployment_id: str | None = None,
                cooldown_s: int = 600) -> Alert | None:
    existing = db.execute(select(Alert).where(Alert.dedup_key == dedup_key, Alert.status != "resolved")).scalar_one_or_none()
    now = utcnow()
    if existing:
        existing.occurrences += 1
        existing.last_seen_at, existing.value = now, value
        return None
    last = db.execute(select(Alert).where(Alert.dedup_key == dedup_key).order_by(Alert.created_at.desc()).limit(1)).scalar_one_or_none()
    if last and last.resolved_at:
        resolved = last.resolved_at if last.resolved_at.tzinfo else last.resolved_at.replace(tzinfo=now.tzinfo)
        if (now - resolved).total_seconds() < cooldown_s:
            return None
    a = Alert(project_id=project_id, rule_id=rule.id if rule else None, deployment_id=deployment_id, dedup_key=dedup_key,
              severity=severity, title=title, message=message, value=value)
    db.add(a)
    db.flush()
    audit.record(db, audit.SYSTEM, "alert.raised", "alert", a.id, project_id=project_id,
                 details={"title": title, "severity": severity, "value": value})
    notify(db, project_id, "alert.raised", title, message, severity=severity,
           link=f"/deployments/{deployment_id}" if deployment_id else "/alerts",
           channel_ids=(rule.channel_ids or None) if rule else None)
    from .automation import on_alert

    on_alert(db, a)
    return a


def resolve_alerts(db: Session, dedup_key: str) -> None:
    for a in db.execute(select(Alert).where(Alert.dedup_key == dedup_key, Alert.status != "resolved")).scalars():
        a.status, a.resolved_at = "resolved", utcnow()
        audit.record(db, audit.SYSTEM, "alert.auto_resolved", "alert", a.id, project_id=a.project_id)


def evaluate_rules(db: Session) -> int:
    fired = 0
    for rule in db.execute(select(AlertRule).where(AlertRule.enabled.is_(True))).scalars():
        if rule.llm_route:
            value, samples = llm_metric(db, rule.llm_route, rule.metric, rule.window_s)
            key = f"rule:{rule.id}:llm:{rule.llm_route}"
            if value is None or samples < rule.min_samples:
                continue
            if _cmp(float(value), rule.op, rule.threshold):
                if raise_alert(db, project_id=rule.project_id, dedup_key=key, severity=rule.severity,
                               title=f"{rule.name}: route {rule.llm_route} {rule.metric}={value:.4g} {rule.op} {rule.threshold:g}",
                               message=f"{LLM_METRICS.get(rule.metric, rule.metric)} over the last {rule.window_s}s is "
                                       f"{value:.4g} ({samples} samples), breaching {rule.op} {rule.threshold:g}.",
                               value=float(value), rule=rule, cooldown_s=rule.cooldown_s):
                    fired += 1
            else:
                resolve_alerts(db, key)
            continue
        deps = ([db.get(Deployment, rule.deployment_id)] if rule.deployment_id else
                list(db.execute(select(Deployment).where(Deployment.project_id == rule.project_id,
                                                         Deployment.status.in_(["running", "degraded"]))).scalars()))
        for dep in deps:
            if dep is None or dep.status not in ("running", "degraded"):
                continue
            value, samples = metric_value(db, dep, rule.metric, rule.window_s)
            key = f"rule:{rule.id}:{dep.id}"
            if value is None or samples < rule.min_samples:
                continue
            if _cmp(float(value), rule.op, rule.threshold):
                if raise_alert(db, project_id=rule.project_id, dedup_key=key, severity=rule.severity,
                               title=f"{rule.name}: {dep.name} {rule.metric}={value:.4g} {rule.op} {rule.threshold:g}",
                               message=f"{METRICS.get(rule.metric, rule.metric)} over the last {rule.window_s}s is "
                                       f"{value:.4g} ({samples} samples), breaching {rule.op} {rule.threshold:g}.",
                               value=float(value), rule=rule, deployment_id=dep.id, cooldown_s=rule.cooldown_s):
                    fired += 1
            else:
                resolve_alerts(db, key)
    return fired


def check_health(db: Session) -> None:
    """Built-in alerts: unhealthy/unavailable deployments (FR-AL-02)."""
    for dep in db.execute(select(Deployment).where(Deployment.status.in_(["running", "degraded"]))).scalars():
        insts = dep.instances or []
        healthy = [i for i in insts if i.get("healthy", True)]
        key = f"health:{dep.id}"
        if dep.replicas > 0 and insts and not healthy:
            dep.status = "degraded"
            raise_alert(db, project_id=dep.project_id, dedup_key=key, severity="critical",
                        title=f"Deployment {dep.name} is unavailable",
                        message="No healthy replicas are passing readiness checks.", deployment_id=dep.id, cooldown_s=60)
        elif dep.replicas > 0 and len(healthy) < len(insts):
            dep.status = "degraded"
            raise_alert(db, project_id=dep.project_id, dedup_key=key, severity="warning",
                        title=f"Deployment {dep.name} is degraded",
                        message=f"{len(healthy)}/{len(insts)} replicas healthy.", deployment_id=dep.id, cooldown_s=60)
        else:
            if dep.status == "degraded":
                dep.status = "running"
            resolve_alerts(db, key)


# --------------------------------------------------------------------------------- autoscaling


def autoscale(db: Session) -> list[tuple[str, int, int]]:
    """Request-driven horizontal autoscaler for adapters without a native one (process/docker).

    policy: {"enabled", "min_replicas", "max_replicas", "target_rps_per_replica",
             "target_p95_latency_ms", "scale_up_cooldown_s", "scale_down_cooldown_s", "window_s"}
    """
    from .deployments import DeploymentError, scale

    decisions = []
    for dep in db.execute(select(Deployment).where(Deployment.status == "running")).scalars():
        pol = dep.autoscaling or {}
        if not pol.get("enabled") or (dep.strategy or {}).get("type") == "canary":
            continue
        rev_cfg = (dep.instances or [{}])[0].get("adapter") if dep.instances else None
        if rev_cfg == "kubernetes":
            continue  # Kubernetes HPA owns scaling
        window = int(pol.get("window_s", 120))
        stats = service_summary(_logs(db, dep.id, utcnow() - timedelta(seconds=window)), window)
        mn, mx = int(pol.get("min_replicas", 1)), int(pol.get("max_replicas", 4))
        desired = dep.replicas
        if pol.get("target_rps_per_replica"):
            desired = max(mn, math.ceil(stats["request_rate"] / float(pol["target_rps_per_replica"])))
        p95 = stats["p95_latency_ms"]
        if pol.get("target_p95_latency_ms") and p95 and p95 > float(pol["target_p95_latency_ms"]):
            desired = max(desired, dep.replicas + 1)
        desired = min(max(desired, mn), mx)
        if desired == dep.replicas:
            continue
        last = dep.last_scaled_at
        now = utcnow()
        if last is not None:
            last = last if last.tzinfo else last.replace(tzinfo=now.tzinfo)
            cooldown = int(pol.get("scale_up_cooldown_s", 60) if desired > dep.replicas else pol.get("scale_down_cooldown_s", 300))
            if (now - last).total_seconds() < cooldown:
                continue
        try:
            scale(db, audit.SYSTEM, dep, desired, reason=f"autoscaler: rps={stats['request_rate']:.2f}, p95={p95}",
                  source="auto")
            decisions.append((dep.name, dep.replicas, desired))
        except DeploymentError as e:
            raise_alert(db, project_id=dep.project_id, dedup_key=f"capacity:{dep.id}", severity="warning",
                        title=f"Autoscaling blocked for {dep.name}", message=str(e), deployment_id=dep.id)
    return decisions


def enforce_retention(db: Session) -> int:
    cutoff = utcnow() - timedelta(days=get_settings().telemetry_retention_days)
    n = db.execute(delete(PredictionLog).where(PredictionLog.ts < cutoff)).rowcount or 0
    db.execute(delete(ResourceSample).where(ResourceSample.ts < cutoff))
    return n
