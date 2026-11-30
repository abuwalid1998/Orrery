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
