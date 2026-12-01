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


def test_cron_parser():
    from datetime import datetime, timezone

    from orrery.cron import Cron, CronError

    t = datetime(2026, 11, 30, 10, 7, tzinfo=timezone.utc)  # a Monday
    assert Cron("*/15 * * * *").next_after(t) == datetime(2026, 11, 30, 10, 15, tzinfo=timezone.utc)
    assert Cron("0 2 * * *").next_after(t) == datetime(2026, 12, 1, 2, 0, tzinfo=timezone.utc)
    assert Cron("30 9 * * 1").next_after(t) == datetime(2026, 12, 7, 9, 30, tzinfo=timezone.utc)  # next Monday
    assert Cron("0 0 1 * *").next_after(t) == datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    assert Cron("@hourly").next_after(t) == datetime(2026, 11, 30, 11, 0, tzinfo=timezone.utc)
    assert Cron("0 12 * * 0,6").next_after(t).weekday() == 5  # Saturday
    for bad in ["* * *", "61 * * * *", "*/0 * * * *", "a b c d e", "5-2 * * * *"]:
        with pytest.raises(CronError):
            Cron(bad)


def test_schema_upgrade_adds_missing_columns_to_existing_database(tmp_path):
    from sqlalchemy import create_engine, inspect, text

    import orrery.models  # noqa: F401
    from orrery.db import Base
    from orrery.migrate import plan, upgrade

    eng = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    Base.metadata.create_all(eng)
    with eng.begin() as c:  # simulate a v0.1 database: columns added in v0.2 do not exist yet
        c.execute(text("ALTER TABLE api_keys DROP COLUMN expires_at"))
        c.execute(text("ALTER TABLE models DROP COLUMN card"))
        c.execute(text("DROP TABLE schedule_runs"))
        c.execute(text("INSERT INTO users (id, username, password_hash, status, created_at) "
                       "VALUES ('usr_1', 'old', 'x', 'active', '2026-01-01')"))
    assert len(plan(eng)) == 2
    changes = upgrade(eng)
    assert any("expires_at" in c for c in changes) and any("card" in c for c in changes)
    assert "create table schedule_runs" in changes
    insp = inspect(eng)
    assert "expires_at" in {c["name"] for c in insp.get_columns("api_keys")}
    with eng.begin() as c:
        assert c.execute(text("SELECT username FROM users")).scalar() == "old"  # data preserved
        assert c.execute(text("SELECT count(*) FROM schema_version")).scalar() == 1
        assert c.execute(text("SELECT action FROM audit_events")).scalar() == "schema.upgraded"
    assert upgrade(eng) == [] and plan(eng) == []  # idempotent
    eng.dispose()


def test_relative_gate_without_baseline_fails_closed_with_clear_reason():
    from orrery.ml.metrics import apply_gates

    ok, res = apply_gates({"f1": 0.9}, [{"metric": "f1", "op": ">=", "relative_to": "baseline", "tolerance": 0.01}])
    assert not ok and "no production baseline" in res[0]["message"]
    ok, _ = apply_gates({"f1": 0.9}, [{"metric": "f1", "op": ">=", "relative_to": "baseline", "threshold": 0.8}])
    assert ok  # absolute fallback
    ok, res = apply_gates({"f1": 0.9}, [{"metric": "f1", "op": ">=", "relative_to": "baseline", "tolerance": 0.01}],
                          baseline={"f1": 0.95})
    assert not ok and res[0]["threshold"] == pytest.approx(0.94)


def test_no_async_endpoint_uses_the_database_on_the_event_loop():
    """Blocking SQLite work on the event loop deadlocks with transactions whose commit needs the loop
    (seen as 30 s 'database is locked'); endpoints that use a DB session must be sync (threadpool)."""
    import inspect

    from fastapi.routing import APIRoute

    from orrery.app import create_app
    from orrery.db import get_db

    def uses_db(dependant) -> bool:
        return any(d.call is get_db or uses_db(d) for d in dependant.dependencies)

    def routes(rs):
        for r in rs:
            if isinstance(r, APIRoute):
                yield r
            inner = getattr(r, "original_router", None) or getattr(r, "router", None)
            if inner is not None and hasattr(inner, "routes"):
                yield from routes(inner.routes)

    app = create_app("all", start_agent=False)
    found = list(routes(app.routes))
    assert len(found) > 100  # the walk reached the included routers
    offenders = [r.path for r in found if inspect.iscoroutinefunction(r.endpoint) and uses_db(r.dependant)]
    assert not offenders, f"async endpoints with a DB session: {offenders}"
