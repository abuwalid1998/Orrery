"""Fast unit tests for core building blocks (no server)."""

import numpy as np
import pandas as pd
import pytest

from orrery.data.transforms import execute, topo_order, validate_definition
from orrery.data.validation import FAIL, PASS, PASS_WITH_WARNINGS, default_ruleset, run_validation
from orrery.gateway import mask
from orrery.ml.metrics import apply_gates, evaluate
from orrery.ml.package import contract_from_signature
from orrery.security import hash_password, verify_password


def test_password_hashing_is_argon2_and_verifies():
    h = hash_password("correct horse battery")
    assert h.startswith("$argon2id$")
    assert verify_password(h, "correct horse battery")
    assert not verify_password(h, "wrong password!")
    with pytest.raises(ValueError):
        hash_password("short")


def test_validation_statuses():
    df = pd.DataFrame({"x": range(100), "y": ["a", "b"] * 50})
    assert run_validation(df, [{"type": "min_rows", "min": 10, "severity": "error"}])["status"] == PASS
    r = run_validation(df, [{"type": "min_rows", "min": 1000, "severity": "error"}])
    assert r["status"] == FAIL and r["results"][0]["remediation"]
    r = run_validation(df, [{"type": "range", "column": "x", "max": 50, "severity": "warning"}])
    assert r["status"] == PASS_WITH_WARNINGS and r["results"][0]["affected_count"] == 49


def test_leakage_and_pii_detection():
    df = pd.DataFrame({"target": [0, 1] * 20, "copy": [0, 1] * 20, "email": ["a@b.com"] * 40})
    r = run_validation(df, [{"type": "leakage", "target": "target", "severity": "error"},
                            {"type": "pii_scan", "severity": "warning"}])
    assert r["status"] == FAIL
    assert "copy" in r["results"][0]["columns"]
    assert "email" in r["results"][1]["columns"]


def test_default_ruleset_includes_target_rules():
    df = pd.DataFrame({"a": range(20), "t": [0, 1] * 10})
    types = {r["type"] for r in default_ruleset(df, "t")}
    assert {"target_present", "leakage", "class_balance", "min_rows"} <= types


def test_pipeline_dag_executes_and_rejects_cycles():
    d = {"inputs": {"raw": "x"}, "steps": [
        {"id": "a", "op": "fillna", "input": "raw", "params": {"strategy": "mean", "columns": ["v"]}},
        {"id": "b", "op": "standard_scale", "input": "a", "params": {"columns": ["v"]}},
        {"id": "c", "op": "train_test_split", "input": "b", "params": {"test_size": 0.25}},
    ], "outputs": {"out": "c"}}
    validate_definition(d)
    outs, status = execute(d, {"raw": pd.DataFrame({"v": [1.0, None, 3.0, 4.0]})}, log=lambda m: None)
    assert outs["out"]["v"].isna().sum() == 0
    assert set(outs["out"]["split"]) == {"train", "test"}
    assert all(s["status"] == "succeeded" for s in status.values())
    cyc = {"inputs": {}, "steps": [{"id": "a", "op": "dedupe", "depends_on": ["b"]},
                                   {"id": "b", "op": "dedupe", "depends_on": ["a"]}]}
    with pytest.raises(ValueError, match="cycle"):
        topo_order(cyc)


def test_task_aware_metrics_and_gates():
    res = evaluate("classification", ["a", "b", "a", "b"], ["a", "b", "b", "b"],
                   np.array([[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.3, 0.7]]), ["a", "b"])
    assert res["averaging"] == "binary" and "definitions" in res and "roc_auc" in res["metrics"]
    ok, gates = apply_gates(res["metrics"], [{"metric": "accuracy", "op": ">=", "threshold": 0.7},
                                             {"metric": "mape", "op": "<", "threshold": 1}])
    assert not ok and gates[0]["passed"] and not gates[1]["passed"]  # mape unavailable → fails closed
    reg = evaluate("regression", [1, 2, 3], [1.1, 1.9, 3.2])
    assert set(reg["metrics"]) >= {"mae", "rmse", "r2"}


def test_contract_schema():
    c = contract_from_signature({"inputs": [{"name": "age", "type": "integer", "required": True},
                                            {"name": "seg", "type": "string", "required": False}]})
    import jsonschema

    v = jsonschema.Draft202012Validator(c["request_schema"])
    assert v.is_valid({"inputs": {"age": 3, "seg": None}})
    assert v.is_valid({"inputs": [{"age": 3}, {"age": 4, "seg": "x"}]})
    assert not v.is_valid({"inputs": {"age": "three"}})
    assert not v.is_valid({"inputs": {"age": 3, "unexpected": 1}})


def test_masking_tokenises_and_drops():
    out = mask({"email": "a@b.c", "ssn": "1", "keep": 2}, {"email"}, {"ssn"})
    assert out["email"].startswith("tok_") and "ssn" not in out and out["keep"] == 2


def test_audit_chain_detects_tampering(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRERY_HOME", str(tmp_path))
    from orrery.config import reset_settings
    from orrery.db import init_db, reset_engine, session_scope

    reset_settings()
    reset_engine()
    from orrery import audit
    from orrery.models import AuditEvent

    init_db()
    with session_scope() as db:
        for i in range(5):
            audit.record(db, audit.SYSTEM, "test.event", "thing", str(i), details={"i": i, "password": "x"})
    with session_scope() as db:
        assert audit.verify_chain(db)["valid"]
        ev = db.query(AuditEvent).filter(AuditEvent.seq == 3).one()
        assert ev.details["password"] == "***redacted***"
        ev.details = {"i": 999}
    with session_scope() as db:
        res = audit.verify_chain(db)
        assert not res["valid"] and res["broken_at_seq"] == 3
    reset_engine()
    reset_settings()


def test_file_uri_roundtrip_handles_spaces_and_os_paths(tmp_path):
    from orrery.storage import LocalArtifactStore, file_uri_to_path

    root = tmp_path / "Bank Of Palestine" / "artifacts"  # spaces, like OneDrive folders on Windows
    store = LocalArtifactStore(root)
    src = tmp_path / "x.bin"
    src.write_bytes(b"orrery")
    uri = store.put_file("models/a/x.bin", src)
    assert uri.startswith("file:") and " " not in uri
    assert file_uri_to_path(uri) == (root / "models/a/x.bin").resolve()
    assert store.read_bytes(uri) == b"orrery"


def test_kill_tree_terminates_child_processes():
    import subprocess
    import sys

    import psutil

    from orrery.agent.adapters import kill_tree

    code = "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); time.sleep(60)"
    p = subprocess.Popen([sys.executable, "-c", code])
    parent = psutil.Process(p.pid)
    for _ in range(50):
        if parent.children():
            break
        import time

        time.sleep(0.1)
    kids = parent.children(recursive=True)
    kill_tree(p.pid, timeout=5)
    p.wait(timeout=10)
    assert all(not k.is_running() or k.status() == psutil.STATUS_ZOMBIE for k in kids)


def test_local_hosts_bypass_proxy_but_external_hosts_do_not(hostile_proxy):
    import http.server
    import threading

    import httpx

    from orrery import net

    assert all(net.is_local(h) for h in ["127.0.0.1", "localhost", "::1", "10.2.3.4", "192.168.1.9", "172.20.0.5",
                                         "orrery-api", "svc.ns.svc.cluster.local", "host.internal"])
    assert not any(net.is_local(h) for h in ["hooks.slack.com", "8.8.8.8", "s3.amazonaws.com"])

    class Ok(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Ok)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    try:
        assert httpx.Client().get(url).status_code == 407  # a naive client is hijacked by the proxy…
        assert net.get(url).text == "ok"                     # …Orrery's routing goes direct
        assert net.client(url).get(url).text == "ok"
    finally:
        srv.shutdown()
