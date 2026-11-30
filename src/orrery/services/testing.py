"""Controlled testing against live deployments: scenario suites and deterministic request replay (FR-SH-04, FR-SH-07)."""

from __future__ import annotations

import time
from datetime import timedelta
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import audit, net
from ..models import Deployment, PredictionLog, ScenarioRun, ScenarioSuite, utcnow


def call_runtime(dep: Deployment, payload: dict[str, Any]) -> tuple[int, dict[str, Any], float]:
    """Call a healthy replica directly (bypasses gateway traffic accounting)."""
    from ..gateway import pick_instance

    inst = pick_instance(dep)
    if inst is None:
        return 503, {"error": {"code": "unavailable", "message": "no healthy replica"}}, 0.0
    t0 = time.perf_counter()
    try:
        r = net.post(f"{inst['url']}/v1/predict", json=payload, timeout=(dep.serving or {}).get("timeout_s", 30))
        return r.status_code, r.json(), (time.perf_counter() - t0) * 1000
    except Exception as e:  # noqa: BLE001
        return 503, {"error": {"code": "unavailable", "message": str(e)}}, (time.perf_counter() - t0) * 1000


def matches(expected: Any, actual: Any, tol: float) -> bool:
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(matches(v, actual.get(k), tol) for k, v in expected.items())
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)) and not isinstance(expected, bool):
        return abs(float(expected) - float(actual)) <= tol
    return str(expected) == str(actual)


def execute_suite(db: Session, actor: audit.Actor, suite: ScenarioSuite, dep: Deployment) -> ScenarioRun:
    scenarios = list(suite.scenarios)
    db.commit()  # release locks while calling the runtime
    results = []
    for sc in scenarios:
        code, resp, ms = call_runtime(dep, {"inputs": sc["input"], "request_id": f"scenario-{suite.id}-{sc.get('name')}"})
        expect_error = sc.get("expect_error")
        if expect_error:
            passed = code >= 400 and (expect_error is True or resp.get("error", {}).get("code") == expect_error)
        else:
            passed = code == 200 and matches(sc.get("expect", {}), resp.get("outputs"), float(sc.get("tolerance", 0)))
        if sc.get("max_latency_ms") and ms > float(sc["max_latency_ms"]):
            passed = False
        results.append({"name": sc.get("name"), "severity": sc.get("severity", "major"), "tags": sc.get("tags", []),
                        "passed": passed, "status_code": code, "latency_ms": round(ms, 2), "expected": sc.get("expect"),
                        "actual": resp.get("outputs", resp.get("error"))})
    failed_critical = [r for r in results if not r["passed"] and r["severity"] == "critical"]
    summary = {"total": len(results), "passed": sum(r["passed"] for r in results),
               "failed": sum(not r["passed"] for r in results), "failed_critical": len(failed_critical)}
    run = ScenarioRun(suite_id=suite.id, deployment_id=dep.id, results=results, summary=summary,
                      status="passed" if summary["failed"] == 0 else "failed")
    db.add(run)
    db.flush()
    audit.record(db, actor, "scenario_suite.run", "scenario_suite", suite.id, project_id=suite.project_id,
                 result="success" if run.status == "passed" else "failure", details={"deployment": dep.name, **summary})
    return run


def _has_tokens(v: Any) -> bool:
    if isinstance(v, dict):
        return any(_has_tokens(x) for x in v.values())
    if isinstance(v, list):
        return any(_has_tokens(x) for x in v)
    return isinstance(v, str) and v.startswith("tok_")


def _first(o: Any) -> Any:
    return o[0] if isinstance(o, list) and o else o


def replay(db: Session, actor: audit.Actor, target: Deployment, source: Deployment, *, window_s: int = 3600,
           limit: int = 200) -> dict[str, Any]:
    """Deterministically re-send captured production requests (oldest first) to ``target`` and compare.

    Only requests whose payloads were captured — and not tokenised by privacy masking — can be replayed.
    """
    since = utcnow() - timedelta(seconds=window_s)
    logs = list(db.execute(
        select(PredictionLog).where(PredictionLog.deployment_id == source.id, PredictionLog.ts >= since,
                                    PredictionLog.role.in_(["primary", "canary"]), PredictionLog.status_code == 200,
                                    PredictionLog.inputs.is_not(None))
        .order_by(PredictionLog.ts, PredictionLog.id).limit(limit)).scalars())
    db.commit()  # release locks while calling the runtime
    replayed = skipped = errors = agree = compared = 0
    diffs: list[float] = []
    lat_new: list[float] = []
    lat_old: list[float] = []
    disagreements: list[dict[str, Any]] = []
    for p in logs:
        if _has_tokens(p.inputs):
            skipped += 1
            continue
        rid = f"replay-{p.request_id}"
        code, resp, ms = call_runtime(target, {"inputs": p.inputs, "request_id": rid})
        replayed += 1
        db.add(PredictionLog(deployment_id=target.id, revision=target.current_revision, model_version_id=target.model_version_id,
                             request_id=rid, role="replay", latency_ms=ms, status_code=code, inputs=p.inputs,
                             outputs=resp.get("outputs"), error=(resp.get("error") or {}).get("message")))
        if code != 200:
            errors += 1
            continue
        lat_new.append(ms)
        lat_old.append(p.latency_ms)
        old, new = _first(p.outputs), _first(resp.get("outputs"))
        if isinstance(old, dict) and isinstance(new, dict):
            compared += 1
            a, b = old.get("prediction"), new.get("prediction")
            if a == b:
                agree += 1
            elif len(disagreements) < 10:
                disagreements.append({"request_id": p.request_id, "original": a, "replayed": b})
            if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
                diffs.append(abs(float(a) - float(b)))
            elif old.get("score") is not None and new.get("score") is not None:
                diffs.append(abs(float(old["score"]) - float(new["score"])))
    report = {
        "source": source.name, "target": target.name, "window_s": window_s, "candidates": len(logs),
        "replayed": replayed, "skipped_masked": skipped, "errors": errors, "compared": compared,
        "agreement_rate": round(agree / compared, 4) if compared else None,
        "output_difference": {"mean": round(float(np.mean(diffs)), 6) if diffs else None,
                              "max": round(float(np.max(diffs)), 6) if diffs else None},
        "latency_ms": {"original_p50": float(np.percentile(lat_old, 50)) if lat_old else None,
                       "replayed_p50": float(np.percentile(lat_new, 50)) if lat_new else None,
                       "original_p95": float(np.percentile(lat_old, 95)) if lat_old else None,
                       "replayed_p95": float(np.percentile(lat_new, 95)) if lat_new else None},
        "disagreements": disagreements,
        "note": "Original latency is gateway end-to-end; replayed latency is runtime-direct. Agreement measures "
                "consistency with the original model's answers, not correctness.",
    }
    audit.record(db, actor, "deployment.replay", "deployment", target.id, project_id=target.project_id,
                 details={k: report[k] for k in ("source", "replayed", "skipped_masked", "errors", "agreement_rate")})
    return report
