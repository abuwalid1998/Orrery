"""MVP acceptance scenarios AT-01 … AT-17 (spec §17), run against a live Control Plane and real agents."""

import io
import threading
import time

import pytest

from orrery import net
from orrery.sdk import OrreryError

S: dict = {}


def wait(fn, cond, timeout=120, poll=0.5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        v = fn()
        if cond(v):
            return v
        time.sleep(poll)
    raise AssertionError(f"timed out; last value: {v}")


def test_at01_upload_valid_csv(client, credit_csv):
    p = client.create_project("acceptance", "AT suite")
    S["project"] = p["id"]
    ds = client.upload_dataset(p["id"], "credit", credit_csv, target_column="default")
    assert ds["version"] == 1 and ds["row_count"] == 600
    assert ds["digest"].startswith("sha256:")
    assert ds["validation_status"] in ("PASS", "PASS_WITH_WARNINGS")
    assert ds["profile"]["columns"]["income"]["histogram"]
    S["dataset"] = ds["id"]
    again = client.upload_dataset(p["id"], "credit", credit_csv, target_column="default")
    assert again["version"] == 2  # new immutable version, never an overwrite


def test_at02_malformed_dataset_fails_with_report(client, tmp_path):
    bad = tmp_path / "data.xyz"
    bad.write_bytes(b"\x00\x01 not a dataset")
    with pytest.raises(OrreryError) as e:
        client.upload_dataset(S["project"], "bad", bad)
    assert e.value.status == 422 and e.value.details["status"] == "FAIL"
    assert e.value.details["results"][0]["remediation"]
    tiny = tmp_path / "tiny.csv"
    tiny.write_text("a,b\n1,2\n")
    ds = client.upload_dataset(S["project"], "tiny", tiny)
    assert ds["validation_status"] == "FAIL"
    with pytest.raises(OrreryError) as e:  # the gate blocks training on failed data
        client.train(S["project"], ds["id"], "logistic_regression", target="b")
    assert e.value.status == 422


def test_at03_train_locally_tracks_logs_and_metrics(client):
    run = client.train(S["project"], S["dataset"], "gradient_boosting", task_type="classification",
                       register_as="credit-model", name="gbm", allow_warnings=True, override_reason="test")
    done = client.wait_run(run["id"], timeout=300)
    assert done["status"] == "succeeded", client._json("GET", f"/api/v1/training-runs/{run['id']}/logs")["text"]
    assert done["metrics"]["test_accuracy"] > 0.6
    assert done["metric_series"]  # step metrics streamed while training
    assert done["runtime_env"]["libraries"]["scikit-learn"]
    assert done["dataset_digest"] and done["seed"] == 42
    logs = client._json("GET", f"/api/v1/training-runs/{run['id']}/logs")["text"]
    assert "training complete" in logs
    S["run"] = done


def test_at05_model_registered_immutable(client):
    models = client.models(S["project"])
    m = next(m for m in models if m["name"] == "credit-model")
    v = client.versions(m["id"])[0]
    assert v["version"] == 1 and v["digest"].startswith("sha256:") and v["stage"] == "candidate"
    assert v["lineage"]["dataset_digest"] == S["run"]["dataset_digest"]
    assert v["signature"]["inputs"]
    S["model"], S["mv1"] = m["id"], v["id"]
    detail = client._json("GET", f"/api/v1/model-versions/{v['id']}")
    assert detail["lineage_graph"]["dataset"]["digest"] == S["run"]["dataset_digest"]
    assert detail["contract"]["request_schema"]["required"] == ["inputs"]


def test_quality_gate_promotes_to_validated(client):
    with pytest.raises(OrreryError) as e:  # candidates cannot be deployed without gates
        client.deploy(S["project"], "credit-api", S["mv1"])
    assert e.value.status == 409
    ds2 = client._json("GET", "/api/v1/datasets", params={"project_id": S["project"], "name": "credit"})[0]
    if ds2["validation_status"] != "PASS":
        pytest.skip("dataset has warnings")  # pragma: no cover
    ev = client.evaluate(S["mv1"], S["dataset"], [{"metric": "accuracy", "op": ">=", "threshold": 0.6}])
    ev = client.wait_evaluation(ev["id"])
    assert ev["status"] == "passed" and ev["gate_results"][0]["passed"]
    assert client._json("GET", f"/api/v1/model-versions/{S['mv1']}")["stage"] == "validated"


def test_at07_deploy_locally_and_call_rest(client):
    dep = client.deploy(S["project"], "credit-api", S["mv1"], replicas=1)
    dep = client.wait_deployment(dep["id"], timeout=180)
    assert dep["status"] == "running", dep
    S["dep"] = dep["id"]
    key = client.create_api_key("app", S["project"])["key"]
    from orrery.sdk import Client

    app_client = Client(client.endpoint, api_key=key)
    res = app_client.predict("credit-api", {"age": 40, "income": 30000.0, "segment": "a"})
    assert res.outputs["prediction"] in ("yes", "no") and res.model_version == "1"
    assert set(res.outputs["probabilities"]) == {"yes", "no"}
    S["key"] = key
    r = net.post(f"{client.endpoint}/inference/v1/deployments/credit-api/predict", json={"inputs": {"age": 1}})
    assert r.status_code == 401  # endpoint authentication
    spec = net.get(f"{client.endpoint}/inference/v1/deployments/credit-api/openapi.json").json()
    assert spec["openapi"].startswith("3.") and "PredictRequest" in spec["components"]["schemas"]
    kit = client._json("GET", f"/api/v1/deployments/{S['dep']}/integration")
    assert {"curl", "python", "javascript", "typescript", "java"} <= set(kit["snippets"])


def test_at08_invalid_input_structured_error(client):
    from orrery.sdk import Client

    c = Client(client.endpoint, api_key=S["key"], retries=0)
    with pytest.raises(OrreryError) as e:
        c.predict("credit-api", {"age": "forty", "income": 1.0, "segment": "a"})
    assert e.value.status == 422 and e.value.code == "contract_violation"
    assert e.value.details[0]["field"] == "age" and e.value.request_id


def test_at09_manual_scale_recorded(client):
    client.scale(S["dep"], 2, reason="load")
    dep = wait(lambda: client.deployment(S["dep"]), lambda d: d["replicas"] == 2 and len(d["instances"]) == 2)
    assert len({i["url"] for i in dep["instances"]}) == 2
    ev = client._json("GET", "/api/v1/audit-events", params={"resource_id": S["dep"], "action": "deployment.scaled"})
    assert ev and ev[0]["details"]["replicas"] == {"before": 1, "after": 2}


def test_at10_failed_rollout_keeps_previous_healthy(client):
    client._json("POST", f"/api/v1/deployments/{S['dep']}/update",
                 json={"model_version_id": S["mv1"], "simulate_failure": True})
    dep = wait(lambda: client.deployment(S["dep"]), lambda d: d["revisions"][0]["status"] == "failed")
    assert dep["status"] == "running" and dep["current_revision"] == 1
    from orrery.sdk import Client

    assert Client(client.endpoint, api_key=S["key"]).predict("credit-api", {"age": 30, "income": 9.0, "segment": "b"})


def test_rollback_creates_new_revision(client):
    client._json("POST", f"/api/v1/deployments/{S['dep']}/update", json={"model_version_id": S["mv1"],
                                                                          "reason": "redeploy"})
    wait(lambda: client.deployment(S["dep"]), lambda d: d["current_revision"] == 3)
    client.rollback(S["dep"], to_revision=1, reason="test")
    dep = wait(lambda: client.deployment(S["dep"]), lambda d: d["current_revision"] == 4)
    revs = {r["revision"]: r for r in dep["revisions"]}
    assert revs[4]["config"]["rollback_of"] == 1 and revs[2]["status"] == "failed"  # history kept


def test_at11_alert_fires_on_threshold(client):
    client._json("POST", "/api/v1/alert-rules", json={
        "project_id": S["project"], "name": "latency", "metric": "p50_latency_ms", "op": ">", "threshold": 0.0001,
        "deployment_id": S["dep"], "min_samples": 1, "window_s": 600, "severity": "critical"})
    client._json("POST", "/api/v1/alert-rules/evaluate")
    alerts = wait(lambda: client._json("GET", "/api/v1/alerts", params={"project_id": S["project"]}),
                  lambda a: any("latency" in x["title"] for x in a))
    a = next(x for x in alerts if "latency" in x["title"])
    acked = client._json("POST", f"/api/v1/alerts/{a['id']}/acknowledge")
    assert acked["status"] == "acknowledged"
    assert any(n["event"] == "alert.raised" for n in client._json("GET", "/api/v1/notifications"))


def test_at12_dashboard_metrics(client):
    from orrery.sdk import Client

    c = Client(client.endpoint, api_key=S["key"])
    for i in range(20):
        c.predict("credit-api", {"age": 20 + i, "income": 40000.0 + i, "segment": "c"})
    m = wait(lambda: client.metrics(S["dep"]), lambda m: m["summary"]["memory_mb"])
    s = m["summary"]
    assert s["requests"] >= 20 and s["p95_latency_ms"] > 0 and s["error_rate"] == 0
    assert s["client_errors"] >= 1 and len(m["series"]) == 30
    drift = client._json("GET", f"/api/v1/deployments/{S['dep']}/drift")
    assert drift["samples"] >= 20 and "income" in drift["features"]


def test_at13_14_shadow_does_not_change_primary(client):
    st = client._json("POST", "/api/v1/shadow-tests", json={
        "project_id": S["project"], "name": "challenger", "primary_deployment_id": S["dep"],
        "shadow_model_version_id": S["mv1"], "masked_fields": ["income"]})
    wait(lambda: client.deployment(st["shadow_deployment_id"]), lambda d: d["status"] == "running", timeout=180)
    from orrery.sdk import Client

    c = Client(client.endpoint, api_key=S["key"])
    outs = [c.predict("credit-api", {"age": 33, "income": 41000.0 + i, "segment": "a"}) for i in range(10)]
    assert all(o.raw["deployment"] == "credit-api" for o in outs)
    rep = wait(lambda: client._json("GET", f"/api/v1/shadow-tests/{st['id']}/report"), lambda r: r["compared"] >= 10)
    assert rep["agreement_rate"] == 1.0  # same model version on both sides
    assert rep["coverage"] > 0 and "ground-truth" in rep["limitations"]
    logs = client._json("GET", f"/api/v1/deployments/{st['shadow_deployment_id']}/predictions", params={"role": "shadow"})
    assert str(logs[0]["inputs"]["income"]).startswith("tok_")  # masked in stored telemetry


def test_at15_audit_trace(client):
    ev = client._json("GET", "/api/v1/audit-events", params={"resource_id": S["dep"]})
    actions = {e["action"] for e in ev}
    assert {"deployment.created", "deployment.rollback", "deployment.rolled_back"} <= actions
    e = next(e for e in ev if e["action"] == "deployment.created")
    assert e["actor_name"] == "admin" and e["ts"] and e["result"] == "success" and e["correlation_id"]
    assert client._json("GET", "/api/v1/audit-events/verify")["valid"] is True


def test_at04_at06_remote_agent_train_and_deploy(client, server, tmp_path):
    env = client._json("POST", "/api/v1/environments", json={"name": "remote-vm", "type": "remote"})
    from orrery.agent.runner import Agent

    agent = Agent(server["url"], tmp_path / "remote-agent", enrollment_token=env["enrollment_token"], name="vm-1",
                  heartbeat_interval=1, poll_interval=0.3)
    agent.start()
    S["remote_agent"], S["remote_env"] = agent, env["id"]
    run = client.train(S["project"], S["dataset"], "logistic_regression", environment_id=env["id"],
                       register_as="credit-model", allow_warnings=True, override_reason="test")
    done = client.wait_run(run["id"], timeout=300)
    assert done["status"] == "succeeded" and done["environment_id"] == env["id"]
    job = client._json("GET", f"/api/v1/jobs/{done['job']['id']}")
    assert job["agent_id"] != client._json("GET", "/api/v1/environments")[0]["agents"][0]["id"]
    dep = client.deploy(S["project"], "credit-remote", done["model_version_id"], environment_id=env["id"],
                        skip_quality_gates=True, reason="AT-06")
    dep = client.wait_deployment(dep["id"], timeout=180)
    assert dep["status"] == "running" and dep["environment_id"] == env["id"]
    S["remote_dep"] = dep["id"]


def test_at16_agent_disconnect_detected(client):
    agent = S["remote_agent"]
    agent.stop()  # simulate network loss; runtime processes on the host keep serving
    envs = wait(lambda: client._json("GET", "/api/v1/environments"),
                lambda es: any(a["status"] == "disconnected" for e in es if e["id"] == S["remote_env"] for a in e["agents"]),
                timeout=30)
    assert envs
    from orrery.sdk import Client

    res = Client(client.endpoint, api_key=S["key"]).predict("credit-remote", {"age": 50, "income": 1.0, "segment": "a"})
    assert res.outputs["prediction"]  # existing inference continues while the agent is away
    agent.stop(stop_workloads=True)


def test_at17_restart_reconciles_without_duplicates(client, server):
    from orrery.db import session_scope
    from orrery.models import Environment, Job, utcnow
    from orrery.services import jobs

    with session_scope() as db:
        env = db.query(Environment).filter(Environment.name == "localhost").one()
        j1 = jobs.enqueue(db, "noop", env.id, {}, idempotency_key="at17-key")
        j2 = jobs.enqueue(db, "noop", env.id, {}, idempotency_key="at17-key")
        assert j1.id == j2.id  # retried creation is idempotent
        j1.status, j1.lease_expires_at, j1.attempts = "running", utcnow(), 1
        jid = j1.id
    with session_scope() as db:
        jobs.reap(db)  # what a restarted control plane does on its first tick
        j = db.get(Job, jid)
        assert j.status == "queued" and "requeued" in j.logs
        j.status = "cancelled"


def test_pipeline_produces_versioned_lineage(client):
    p = client._json("POST", "/api/v1/pipelines", json={"project_id": S["project"], "name": "prep", "definition": {
        "inputs": {"raw": S["dataset"]},
        "steps": [{"id": "dedupe", "op": "dedupe", "input": "raw"},
                  {"id": "split", "op": "train_test_split", "input": "dedupe", "params": {"test_size": 0.25}}],
        "outputs": {"credit_features": "split"}}})
    run = client._json("POST", "/api/v1/pipeline-runs", json={"pipeline_id": p["id"]})
    done = wait(lambda: client._json("GET", f"/api/v1/pipeline-runs/{run['id']}"),
                lambda r: r["status"] in ("succeeded", "failed"))
    assert done["status"] == "succeeded", done
    out = client._json("GET", f"/api/v1/datasets/{done['output_refs'][0]}")
    assert out["lineage"]["parents"] == [S["dataset"]] and out["lineage"]["pipeline_run_id"] == run["id"]


def test_batch_inference_and_reports(client):
    csv = "age,income,segment\n30,1000.0,a\n60,90000.0,b\n"
    r = net.post(f"{client.endpoint}/inference/v1/deployments/credit-api/batch",
                   headers={"Authorization": f"Bearer {S['key']}"}, files={"file": ("in.csv", io.BytesIO(csv.encode()))})
    assert r.status_code == 200 and r.text.splitlines()[0].endswith("prediction,score")
    rep = client._json("GET", "/api/v1/reports/deployment-operations", params={"project_id": S["project"]})
    row = next(x for x in rep["rows"] if x["deployment"] == "credit-api")
    assert row["failed"] >= 1 and row["rollbacks"] >= 1
    csv_rep = client._request("GET", "/api/v1/reports/runtime-performance",
                              params={"project_id": S["project"], "fmt": "csv"})
    assert "p95_latency_ms" in csv_rep.text


def test_session_revocation(client):
    from orrery.sdk import Client

    c = Client(client.endpoint, username="admin", password="orrery-test-pass")
    c._json("POST", "/api/v1/auth/logout")
    with pytest.raises(OrreryError) as e:
        c.projects()
    assert e.value.status == 401


def test_concurrent_predictions(client):
    from orrery.sdk import Client

    c = Client(client.endpoint, api_key=S["key"])
    errors = []

    def call():
        try:
            c.predict("credit-api", {"age": 44, "income": 50000.0, "segment": "b"})
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=call) for _ in range(16)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors
