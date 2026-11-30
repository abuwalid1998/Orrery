"""v0.2 "Autopilot": schedules & triggers, controlled retraining, canary analysis, auto-rollback, replay,
model cards, key expiry and backups — against a live control plane with real agents and runtimes."""

import json
import sqlite3
import tarfile
import time
from pathlib import Path

import pytest

from orrery import net
from orrery.sdk import Client, OrreryError

A: dict = {}
FEATURES = {"age": 41, "income": 52000.0, "segment": "b"}


def wait(fn, cond, timeout=120, poll=0.5, what="condition"):
    deadline = time.time() + timeout
    v = None
    while time.time() < deadline:
        v = fn()
        if cond(v):
            return v
        time.sleep(poll)
    raise AssertionError(f"timed out waiting for {what}; last value: {json.dumps(v, default=str)[:1500]}")


@pytest.fixture(scope="module")
def setup(client, credit_csv):
    p = client.create_project("automation", "v0.2 automation suite")
    ds = client.upload_dataset(p["id"], "credit", credit_csv, target_column="default")
    run = client.wait_run(client.train(p["id"], ds["id"], "logistic_regression", register_as="auto-model",
                                       allow_warnings=True, override_reason="test", name="base")["id"], timeout=300)
    assert run["status"] == "succeeded"
    dep = client.wait_deployment(client.deploy(p["id"], "auto-api", run["model_version_id"], skip_quality_gates=True,
                                               reason="automation test")["id"])
    assert dep["status"] == "running"
    key = client.create_api_key("auto", p["id"])["key"]
    A.update(project=p["id"], dataset=ds["id"], base_run=run["id"], mv1=run["model_version_id"], dep=dep["id"],
             model=next(m for m in client.models(p["id"]) if m["name"] == "auto-model")["id"], key=key)
    return A


def test_cron_preview_and_schedule_validation(client, setup):
    prev = client._json("GET", "/api/v1/cron/preview", params={"expr": "0 2 * * *", "count": 3})
    assert len(prev["next"]) == 3 and prev["next"][0].endswith("02:00:00+00:00")
    with pytest.raises(OrreryError) as e:
        client._json("POST", "/api/v1/schedules", json={"project_id": A["project"], "name": "bad", "action": "retrain",
                                                         "target_id": A["base_run"], "trigger": {"type": "cron", "cron": "99 * * * *"}})
    assert e.value.code == "invalid_schedule"
    with pytest.raises(OrreryError) as e:  # auto-deploy without quality gates is refused (BRD §2.3)
        client._json("POST", "/api/v1/schedules", json={"project_id": A["project"], "name": "unsafe", "action": "retrain",
                                                         "target_id": A["base_run"], "params": {"deploy_to": A["dep"]},
                                                         "trigger": {"type": "manual"}})
    assert "quality gates" in e.value.message


def test_retrain_chain_evaluates_gates_and_canary_auto_promotes(client, setup):
    sch = client._json("POST", "/api/v1/schedules", json={
        "project_id": A["project"], "name": "weekly-retrain", "action": "retrain", "target_id": A["base_run"],
        "params": {"gates": [{"metric": "accuracy", "op": ">=", "threshold": 0.5}], "deploy_to": A["dep"],
                   "strategy": "canary", "canary_weight": 50, "allow_warnings": True,
                   "analysis": {"bake_s": 2, "min_requests": 6, "max_p95_ratio": 50}},
        "trigger": {"type": "cron", "cron": "0 3 * * 1"}})
    assert sch["next_run_at"]
    run = client._json("POST", f"/api/v1/schedules/{sch['id']}/run")
    assert run["status"] == "started", run
    new_run = client.wait_run(run["detail"]["training_run_id"], timeout=300)
    assert new_run["status"] == "succeeded" and new_run["parent_run_id"] == A["base_run"]
    dep = wait(lambda: client.deployment(A["dep"]), lambda d: (d["strategy"] or {}).get("type") == "canary",
               timeout=180, what="automated canary rollout")
    assert dep["strategy"]["analysis"]["min_requests"] == 6
    c = Client(client.endpoint, api_key=A["key"])
    for i in range(40):
        c.predict("auto-api", {**FEATURES, "age": 20 + i})
    dep = wait(lambda: client.deployment(A["dep"]), lambda d: (d["strategy"] or {}).get("type") == "rolling",
               timeout=90, what="canary auto-promotion")
    revs = {r["revision"]: r["status"] for r in dep["revisions"]}
    assert revs[1] == "superseded" and revs[dep["current_revision"]] == "active"
    events = client._json("GET", "/api/v1/audit-events", params={"resource_id": A["dep"]})
    assert any(e["action"] == "deployment.canary_promoted" and e["actor_type"] == "system" for e in events)
    A["promoted_rev"] = dep["current_revision"]


def _failing_package(tmp: Path) -> Path:
    from orrery.ml.package import pack, write_manifest

    d = tmp / "bad-model"
    d.mkdir()
    (d / "predict.py").write_text("def load(d):\n    return None\n\ndef predict(model, df):\n    raise RuntimeError('boom')\n")
    write_manifest(d, {"flavor": "python_function", "framework": "custom", "entrypoint": "predict.py",
                       "task_type": "classification", "classes": ["no", "yes"],
                       "signature": {"inputs": [{"name": "age", "type": "integer", "required": True},
                                                {"name": "income", "type": "number", "required": True},
                                                {"name": "segment", "type": "string", "required": True}],
                                     "outputs": [{"name": "prediction", "type": "string"}]}})
    return pack(d, tmp / "bad.tar.gz")


def test_auto_rollback_when_new_revision_errors(client, setup, tmp_path):
    client._json("PUT", f"/api/v1/deployments/{A['dep']}/rollout-policy", json={"auto_rollback": {
        "enabled": True, "max_error_rate": 0.2, "window_s": 600, "min_requests": 10, "within_s": 3600}})
    with open(_failing_package(tmp_path), "rb") as f:
        bad = client._json("POST", f"/api/v1/models/{A['model']}/versions", files={"file": ("bad.tar.gz", f)})
    assert bad["trusted"] is False
    client._json("POST", f"/api/v1/deployments/{A['dep']}/update",
                 json={"model_version_id": bad["id"], "skip_quality_gates": True, "reason": "regression drill"})
    bad_rev = A["promoted_rev"] + 1
    wait(lambda: client.deployment(A["dep"]), lambda d: d["current_revision"] == bad_rev and d["status"] == "running",
         timeout=120, what="bad revision live")
    c = Client(client.endpoint, api_key=A["key"], retries=0)
    errors = 0
    for _ in range(15):
        try:
            c.predict("auto-api", FEATURES)
        except OrreryError as e:
            errors += e.status >= 500
    assert errors == 15
    dep = wait(lambda: client.deployment(A["dep"]),
               lambda d: d["current_revision"] == bad_rev + 1 and d["status"] == "running",
               timeout=120, what="automatic rollback")
    newest = dep["revisions"][0]
    assert newest["config"]["rollback_of"] == A["promoted_rev"] and "auto-rollback" in newest["reason"]
    assert Client(client.endpoint, api_key=A["key"]).predict("auto-api", FEATURES).outputs["prediction"] in ("yes", "no")


def test_alert_triggers_scenario_schedule(client, setup):
    suite = client._json("POST", "/api/v1/scenario-suites", json={"project_id": A["project"], "name": "canaries", "scenarios": [
        {"name": "impossible expectation", "input": FEATURES, "expect": {"prediction": "zzz"}, "severity": "critical"}]})
    rule = client._json("POST", "/api/v1/alert-rules", json={
        "project_id": A["project"], "name": "any latency", "metric": "p50_latency_ms", "op": ">", "threshold": 0.0001,
        "deployment_id": A["dep"], "min_samples": 1, "window_s": 3600, "enabled": False})
    sch = client._json("POST", "/api/v1/schedules", json={
        "project_id": A["project"], "name": "on-alert-regression", "action": "scenario", "target_id": suite["id"],
        "params": {"deployment_id": A["dep"]}, "trigger": {"type": "alert", "rule_id": rule["id"], "min_interval_s": 3600}})
    client._json("PATCH", f"/api/v1/alert-rules/{rule['id']}", json={"enabled": True})
    client._json("POST", "/api/v1/alert-rules/evaluate")
    runs = wait(lambda: client._json("GET", f"/api/v1/schedules/{sch['id']}/runs"),
                lambda rs: any(r["reason"].startswith("alert:") for r in rs), timeout=30, what="alert-triggered run")
    assert runs[0]["detail"]["failed_critical"] == 1
    alerts = client._json("GET", "/api/v1/alerts", params={"project_id": A["project"]})
    assert any(a["title"].startswith("Scenario suite 'canaries' failing") for a in alerts)


def test_due_cron_schedule_fires_pipeline(client, setup):
    pipe = client._json("POST", "/api/v1/pipelines", json={"project_id": A["project"], "name": "nightly-prep", "definition": {
        "inputs": {"raw": A["dataset"]}, "steps": [{"id": "d", "op": "dedupe", "input": "raw"}], "outputs": {"prepped": "d"}}})
    sch = client._json("POST", "/api/v1/schedules", json={"project_id": A["project"], "name": "nightly", "action": "pipeline",
                                                           "target_id": pipe["id"], "trigger": {"type": "cron", "cron": "0 1 * * *"}})
    from datetime import timedelta

    from orrery.db import session_scope
    from orrery.models import Schedule, utcnow
    from orrery.services import automation

    with session_scope() as db:
        db.get(Schedule, sch["id"]).next_run_at = utcnow() - timedelta(minutes=1)
    with session_scope() as db:
        automation.tick(db)
    runs = client._json("GET", f"/api/v1/schedules/{sch['id']}/runs")
    assert runs and runs[0]["reason"] == "cron" and runs[0]["detail"]["pipeline_run_id"]
    after = next(s for s in client._json("GET", "/api/v1/schedules", params={"project_id": A["project"]}) if s["id"] == sch["id"])
    assert after["next_run_at"] > runs[0]["created_at"]  # advanced: never double-fires


def test_replay_captured_traffic(client, setup):
    rep = client._json("POST", f"/api/v1/deployments/{A['dep']}/replay", json={"window_s": 3600, "limit": 50})
    assert rep["replayed"] > 0 and rep["compared"] > 0 and rep["agreement_rate"] is not None
    logs = client._json("GET", f"/api/v1/deployments/{A['dep']}/predictions", params={"role": "replay"})
    assert logs and logs[0]["request_id"].startswith("replay-")


def test_model_card_and_printable_report(client, setup):
    client._json("PATCH", f"/api/v1/models/{A['model']}/card", json={"intended_use": "Pre-screening retail credit applications.",
                                                                     "limitations": "Not validated for SME lending."})
    card = client._json("GET", f"/api/v1/model-versions/{A['mv1']}/card")
    assert card["authored"]["intended_use"].startswith("Pre-screening")
    assert "Not validated for SME lending." in card["limitations"] and card["data"]["rows"] == 600
    html = client._request("GET", f"/api/v1/model-versions/{A['mv1']}/card", params={"fmt": "html"}).text
    assert "<h2>Limitations &amp; risks</h2>" in html and "auto-model" in html and "<script" not in html
    md = client._request("GET", f"/api/v1/model-versions/{A['mv1']}/card", params={"fmt": "md"}).text
    assert md.startswith("# Model card — auto-model v1")
    rep = client._request("GET", "/api/v1/reports/deployment-operations", params={"project_id": A["project"], "fmt": "html"})
    assert "auto-api" in rep.text and "Deployment Operations report" in rep.text


def test_expired_api_key_is_rejected(client, setup):
    k = client._json("POST", "/api/v1/api-keys", json={"name": "short-lived", "project_id": A["project"], "expires_in_days": 1})
    assert k["expires_at"]
    c = Client(client.endpoint, api_key=k["key"], retries=0)
    assert c.predict("auto-api", FEATURES).outputs
    from datetime import timedelta

    from orrery.db import session_scope
    from orrery.models import ApiKey, utcnow

    with session_scope() as db:
        db.get(ApiKey, k["id"]).expires_at = utcnow() - timedelta(seconds=1)
    with pytest.raises(OrreryError) as e:
        c.predict("auto-api", FEATURES)
    assert e.value.status == 401


def test_security_headers(client, setup):
    r = net.get(f"{client.endpoint}/healthz")
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff"


def test_backup_and_restore_into_a_new_home(server, setup, tmp_path):
    from orrery.backup import backup, restore
    from orrery.config import get_settings
    from orrery.storage import file_uri_to_path

    s = get_settings()
    archive = backup(tmp_path / "b.tar.gz", home=s.home, database_url=s.database_url, artifact_store=s.artifact_store)
    with tarfile.open(archive) as t:
        assert {"manifest.json", "orrery.db", "secret.key"} <= set(t.getnames())
    res = restore(archive, home=tmp_path / "restored")
    assert res["uris_rewritten"] > 0
    con = sqlite3.connect(tmp_path / "restored" / "orrery.db")
    uris = [r[0] for r in con.execute("SELECT artifact_uri FROM datasets")]
    con.close()
    assert uris and all(file_uri_to_path(u).exists() for u in uris)
    assert all(str((tmp_path / "restored").resolve()) in str(file_uri_to_path(u)) for u in uris)


def test_relative_gate_scores_champion_on_same_data(client, setup):
    """Champion/challenger: a relative gate evaluates the production model on the same dataset in the same job."""
    ev0 = client._json("POST", f"/api/v1/model-versions/{A['mv1']}/evaluate", json={
        "dataset_id": A["dataset"], "gates": [{"metric": "accuracy", "op": ">=", "threshold": 0.0}], "allow_warnings": True})
    assert client.wait_evaluation(ev0["id"])["status"] == "passed"
    client._json("POST", f"/api/v1/model-versions/{A['mv1']}/stage", json={"stage": "production", "reason": "champion"})
    run = client.wait_run(client.train(A["project"], A["dataset"], "logistic_regression", register_as="auto-model",
                                       allow_warnings=True, override_reason="t", name="challenger")["id"], timeout=300)
    ev = client.wait_evaluation(client._json("POST", f"/api/v1/model-versions/{run['model_version_id']}/evaluate", json={
        "dataset_id": A["dataset"], "allow_warnings": True,
        "gates": [{"metric": "accuracy", "op": ">=", "relative_to": "baseline", "tolerance": 0.0}]})["id"])
    m = ev["metrics"]
    assert m["baseline"]["model_version_id"] == A["mv1"] and "same dataset" in m["baseline_source"]
    assert ev["gate_results"][0]["threshold"] == pytest.approx(m["baseline"]["metrics"]["accuracy"])
    assert ev["status"] == "passed"  # identical config + data → identical model → equal accuracy passes ">="
