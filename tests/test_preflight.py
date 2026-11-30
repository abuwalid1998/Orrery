"""Deployment readiness (preflight) and isolated per-model environments."""

import pytest

from orrery.sdk import OrreryError

S: dict = {}


@pytest.fixture(scope="module")
def trained(client, credit_csv):
    p = client.create_project("preflight", "readiness checks")["id"]
    ds = client.upload_dataset(p, "credit", credit_csv, target_column="default")
    run = client.wait_run(client.train(p, ds["id"], "logistic_regression", register_as="pf-model",
                                       allow_warnings=True, override_reason="t")["id"], timeout=300)
    assert run["status"] == "succeeded"
    return {"project": p, "mv": run["model_version_id"], "dataset": ds["id"]}


def wait_preflight(client, pid, timeout=300):
    return client._wait(lambda: client._json("GET", f"/api/v1/preflight/{pid}"), lambda r: r["complete"], timeout, 1.0)


def test_preflight_runs_control_plane_and_agent_checks_with_dry_run(client, trained):
    r = client._json("POST", "/api/v1/preflight", json={"project_id": trained["project"], "model_version_id": trained["mv"],
                                                       "deployment_name": "pf-endpoint", "replicas": 2})
    assert r["verdict"] in ("running", "blocked")
    rep = wait_preflight(client, r["id"])
    checks = {c["id"]: c for c in rep["checks"]}
    for cid in ("agent", "adapter_offered", "gates", "signature", "name", "adapter", "artifact", "disk", "libraries",
                "load", "smoke", "memory", "reachability"):
        assert cid in checks, (cid, rep["checks"])
    assert checks["artifact"]["status"] == "pass" and "SHA-256" in checks["artifact"]["detail"]
    assert checks["load"]["status"] == "pass" and checks["smoke"]["status"] == "pass"
    assert checks["reachability"]["status"] == "pass"
    assert checks["libraries"]["status"] == "pass"
    assert checks["gates"]["status"] == "warn"  # candidate version: no gates passed yet
    assert rep["verdict"] == "ready_with_warnings" and rep["summary"]["fail"] == 0
    assert "[PASS] model loads" in rep["logs"]


def test_preflight_blocks_bad_targets_and_deploy_can_require_it(client, trained):
    r = client._json("POST", "/api/v1/preflight", json={
        "project_id": trained["project"], "model_version_id": trained["mv"], "adapter": "kubernetes",
        "resources": {"memory_mb": 10_000_000}, "dry_run": False})
    rep = wait_preflight(client, r["id"])
    fails = {c["id"] for c in rep["checks"] if c["status"] == "fail"}
    assert rep["verdict"] == "blocked" and {"adapter_offered", "capacity"} <= fails
    with pytest.raises(OrreryError) as e:  # the latest preflight for this version is blocked
        client.deploy(trained["project"], "pf-nope", trained["mv"], require_preflight=True)
    assert e.value.code == "preflight_blocked" and "adapter" in e.value.message
    # a fresh, passing preflight satisfies require_preflight
    ok = wait_preflight(client, client._json("POST", "/api/v1/preflight", json={
        "project_id": trained["project"], "model_version_id": trained["mv"], "dry_run": False})["id"])
    assert ok["verdict"] != "blocked"
    dep = client.deploy(trained["project"], "pf-required", trained["mv"], require_preflight=True,
                        skip_quality_gates=True, reason="test")
    assert client.wait_deployment(dep["id"])["status"] == "running"


def test_isolated_environment_is_prepared_and_used_for_serving(client, server, trained):
    from orrery.models import Environment  # noqa: F401

    envs = client._json("GET", "/api/v1/environments")
    env = next(e for e in envs if e["type"] == "local")
    job = client._json("POST", f"/api/v1/environments/{env['id']}/prepare",
                       json={"project_id": trained["project"], "model_version_id": trained["mv"]})
    done = client._wait(lambda: client._json("GET", f"/api/v1/jobs/{job['job_id']}"),
                        lambda j: j["status"] in ("succeeded", "failed"), 300, 1.0)
    assert done["status"] == "succeeded", done.get("logs")
    assert done["result"]["path"] and done["result"]["installed"] == []  # everything already matches
    rep = wait_preflight(client, client._json("POST", "/api/v1/preflight", json={
        "project_id": trained["project"], "model_version_id": trained["mv"], "serving": {"environment": "isolated"}})["id"])
    checks = {c["id"]: c for c in rep["checks"]}
    assert checks["isolated_env"]["status"] == "pass" and checks["load"]["status"] == "pass", rep["checks"]
    dep = client.deploy(trained["project"], "pf-isolated", trained["mv"], serving={"environment": "isolated"},
                        skip_quality_gates=True, reason="test")
    d = client.wait_deployment(dep["id"])
    assert d["status"] == "running"
    out = client.predict("pf-isolated", {"age": 40, "income": 30000, "segment": "a"})
    assert out.outputs["prediction"] in ("yes", "no")
