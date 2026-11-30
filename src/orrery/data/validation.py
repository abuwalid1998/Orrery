"""Mandatory data-validation gate (spec §3.2 "Data validation gate").

A ruleset is a list of rule dicts: ``{"type": ..., "severity": "error"|"warning", ...params}``.
Rules with severity ``error`` are mandatory — any failure yields ``FAIL`` and blocks
downstream consumption. Warnings yield ``PASS_WITH_WARNINGS``; proceeding with warnings
requires policy permission and is recorded in the audit trail. Source data is never modified.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

PASS, PASS_WITH_WARNINGS, FAIL = "PASS", "PASS_WITH_WARNINGS", "FAIL"

RuleFn = Callable[[pd.DataFrame, dict[str, Any]], dict[str, Any]]
RULES: dict[str, tuple[RuleFn, str]] = {}

PII_PATTERNS = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "phone": re.compile(r"\+?\d[\d\s().-]{8,}\d"),
    "credit_card": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
}


def rule(name: str, description: str):
    def deco(fn: RuleFn) -> RuleFn:
        RULES[name] = (fn, description)
        return fn

    return deco


def _res(passed: bool, message: str, *, columns=None, affected=0, samples=None, remediation=None, observed=None):
    return {
        "passed": bool(passed),
        "message": message,
        "columns": columns or [],
        "affected_count": int(affected),
        "sample_rows": samples or [],
        "remediation": remediation,
        "observed": observed,
    }


def _cols(df: pd.DataFrame, p: dict[str, Any]) -> list[str]:
    cols = p.get("columns") or ([p["column"]] if p.get("column") else list(df.columns))
    return [c for c in cols if c in df.columns]


@rule("min_rows", "Dataset has at least `min` rows")
def _min_rows(df, p):
    m = int(p.get("min", 1))
    return _res(len(df) >= m, f"{len(df)} rows (minimum {m})", observed=len(df),
                remediation=f"Provide at least {m} rows or lower the minimum sample requirement.")


@rule("required_columns", "All listed columns are present")
def _required(df, p):
    missing = [c for c in p.get("columns", []) if c not in df.columns]
    return _res(not missing, "all required columns present" if not missing else f"missing columns: {missing}",
                columns=missing, remediation="Add the missing columns or fix column naming in the source.")


@rule("column_types", "Columns match expected logical types (number|integer|string|boolean|datetime)")
def _types(df, p):
    from .profiling import logical_type

    bad = []
    for col, expected in (p.get("types") or {}).items():
        if col in df.columns:
            actual = logical_type(df[col])
            ok = actual == expected or (expected == "number" and actual == "integer")
            if not ok:
                coerced = pd.to_numeric(df[col], errors="coerce") if expected in ("number", "integer") else None
                coercible = coerced is not None and coerced.notna().sum() == df[col].notna().sum()
                if not (p.get("allow_coercion", True) and coercible):
                    bad.append(f"{col}: expected {expected}, got {actual}")
    return _res(not bad, "types OK" if not bad else "; ".join(bad), columns=[b.split(":")[0] for b in bad],
                remediation="Cast the columns at the source or add a `cast` step to the preprocessing pipeline.")


@rule("max_null_fraction", "Null fraction per column does not exceed `max`")
def _nulls(df, p):
    mx = float(p.get("max", 0.0))
    fr = df[_cols(df, p)].isna().mean() if len(df) else pd.Series(dtype=float)
    bad = fr[fr > mx]
    return _res(bad.empty, "null thresholds respected" if bad.empty else
                ", ".join(f"{c}={v:.1%}" for c, v in bad.items()) + f" exceed {mx:.1%}",
                columns=list(bad.index), affected=int(df[list(bad.index)].isna().any(axis=1).sum()) if not bad.empty else 0,
                observed={c: round(float(v), 4) for c, v in fr.items()},
                remediation="Impute (fillna step), drop sparse columns, or fix upstream extraction.")


@rule("unique", "Key column(s) are unique")
def _unique(df, p):
    cols = _cols(df, p)
    dup = df.duplicated(subset=cols, keep=False) if cols else pd.Series(False, index=df.index)
    idx = list(df.index[dup][:5])
    return _res(not dup.any(), f"{int(dup.sum())} rows share a key in {cols}", columns=cols, affected=int(dup.sum()),
                samples=[int(i) for i in idx], remediation="Deduplicate on the key or correct the key definition.")


@rule("max_duplicate_fraction", "Fraction of fully duplicated rows does not exceed `max`")
def _dups(df, p):
    mx = float(p.get("max", 0.0))
    d = df.duplicated()
    frac = float(d.mean()) if len(df) else 0.0
    return _res(frac <= mx, f"{int(d.sum())} duplicate rows ({frac:.1%}; max {mx:.1%})", affected=int(d.sum()),
                samples=[int(i) for i in df.index[d][:5]], observed=frac,
                remediation="Add a `dedupe` pipeline step or fix duplicate extraction upstream.")


@rule("range", "Numeric values fall within [min, max]")
def _range(df, p):
    col = p["column"]
    if col not in df.columns:
        return _res(False, f"column {col} missing", columns=[col])
    s = pd.to_numeric(df[col], errors="coerce")
    mask = pd.Series(False, index=df.index)
    if p.get("min") is not None:
        mask |= s < float(p["min"])
    if p.get("max") is not None:
        mask |= s > float(p["max"])
    return _res(not mask.any(), f"{int(mask.sum())} values outside [{p.get('min')}, {p.get('max')}]", columns=[col],
                affected=int(mask.sum()), samples=[int(i) for i in df.index[mask][:5]],
                remediation="Filter or correct out-of-range values; confirm the business rule.")


@rule("allowed_values", "Values belong to an allowed domain")
def _allowed(df, p):
    col = p["column"]
    if col not in df.columns:
        return _res(False, f"column {col} missing", columns=[col])
    allowed = set(map(str, p.get("values", [])))
    mask = df[col].notna() & ~df[col].astype(str).isin(allowed)
    return _res(not mask.any(), f"{int(mask.sum())} values outside allowed domain", columns=[col], affected=int(mask.sum()),
                samples=[int(i) for i in df.index[mask][:5]], observed=sorted(df.loc[mask, col].astype(str).unique()[:10].tolist()),
                remediation="Map unexpected categories or extend the allowed domain.")


@rule("regex", "String values match a regular expression")
def _regex(df, p):
    col = p["column"]
    pat = re.compile(p["pattern"])
    s = df[col].dropna().astype(str)
    bad = s[~s.str.fullmatch(pat)]
    return _res(bad.empty, f"{len(bad)} values do not match /{p['pattern']}/", columns=[col], affected=len(bad),
                samples=[int(i) for i in bad.index[:5]], remediation="Normalise the format at the source.")


@rule("outlier_fraction", "Fraction of |z|>z_max outliers per numeric column does not exceed `max`")
def _outliers(df, p):
    zmax, mx = float(p.get("z_max", 4.0)), float(p.get("max", 0.01))
    bad, observed = [], {}
    for c in _cols(df, p):
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
            s = df[c].dropna().astype(float)
            if len(s) > 2 and s.std() > 0:
                frac = float((np.abs((s - s.mean()) / s.std()) > zmax).mean())
                observed[c] = round(frac, 4)
                if frac > mx:
                    bad.append(c)
    return _res(not bad, "outlier rates acceptable" if not bad else f"high outlier rate in {bad}", columns=bad,
                observed=observed, remediation="Investigate data errors; consider clipping or robust scaling.")


@rule("target_present", "Target column exists and has no missing labels")
def _target(df, p):
    col = p["column"]
    if col not in df.columns:
        return _res(False, f"target column '{col}' not found", columns=[col],
                    remediation="Select the correct target column when registering the dataset.")
    n = int(df[col].isna().sum())
    return _res(n == 0, f"{n} rows missing a target label", columns=[col], affected=n,
                remediation="Drop unlabeled rows or obtain labels before training.")


@rule("class_balance", "Minority class share is at least `min_fraction`")
def _balance(df, p):
    col = p["column"]
    if col not in df.columns:
        return _res(False, f"target column '{col}' not found", columns=[col])
    vc = df[col].value_counts(normalize=True)
    mn = float(vc.min()) if len(vc) else 0.0
    return _res(len(vc) >= 2 and mn >= float(p.get("min_fraction", 0.05)),
                f"{len(vc)} classes; minority share {mn:.1%}", columns=[col],
                observed={str(k): round(float(v), 4) for k, v in vc.items()},
                remediation="Collect more minority samples, resample, or use class weights.")


@rule("split_integrity", "Train/validation/test split column has expected values and no overlapping keys")
def _split(df, p):
    col = p.get("column", "split")
    if col not in df.columns:
        return _res(False, f"split column '{col}' not found", columns=[col])
    vals = set(df[col].dropna().astype(str))
    expected = set(p.get("values", ["train", "test"]))
    issues = []
    if not expected.issubset(vals):
        issues.append(f"missing splits {sorted(expected - vals)}")
    key = p.get("key")
    if key and key in df.columns:
        per_key = df.groupby(key)[col].nunique()
        overlap = int((per_key > 1).sum())
        if overlap:
            issues.append(f"{overlap} keys appear in multiple splits")
    return _res(not issues, "split OK" if not issues else "; ".join(issues), columns=[col],
                remediation="Regenerate the split with group-aware splitting.")


@rule("leakage", "No feature is identical to, or perfectly correlated with, the target")
def _leakage(df, p):
    target = p["target"]
    if target not in df.columns:
        return _res(False, f"target '{target}' not found", columns=[target])
    suspects = []
    y = df[target]
    for c in df.columns:
        if c == target:
            continue
        x = df[c]
        try:
            if x.astype(str).equals(y.astype(str)):
                suspects.append(c)
                continue
            if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y) and x.std() > 0 and y.std() > 0:
                if abs(float(np.corrcoef(x.fillna(0), y.fillna(0))[0, 1])) >= float(p.get("max_abs_corr", 0.999)):
                    suspects.append(c)
        except Exception:  # noqa: BLE001
            continue
    return _res(not suspects, "no leakage detected" if not suspects else f"possible target leakage via {suspects}",
                columns=suspects, remediation="Remove features derived from the target or from post-outcome data.")


@rule("pii_scan", "Detect likely PII (email, phone, card, IBAN) in string columns")
def _pii(df, p):
    found: dict[str, list[str]] = {}
    sample = df.head(int(p.get("sample_rows", 1000)))
    for c in sample.columns:
        if pd.api.types.is_object_dtype(sample[c]) or pd.api.types.is_string_dtype(sample[c]):
            s = sample[c].dropna().astype(str)
            for kind, pat in PII_PATTERNS.items():
                if kind in p.get("kinds", list(PII_PATTERNS)) and s.str.contains(pat).mean() > 0.2:
                    found.setdefault(c, []).append(kind)
    return _res(not found, "no PII patterns found" if not found else f"possible PII: {found}", columns=list(found),
                observed=found, remediation="Mask, tokenise or drop sensitive columns before training/logging.")


def default_ruleset(df: pd.DataFrame, target: str | None = None) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = [
        {"type": "min_rows", "min": 10, "severity": "error"},
        {"type": "max_null_fraction", "max": 0.95, "severity": "error"},
        {"type": "max_null_fraction", "max": 0.2, "severity": "warning"},
        {"type": "max_duplicate_fraction", "max": 0.05, "severity": "warning"},
        {"type": "outlier_fraction", "z_max": 5.0, "max": 0.02, "severity": "warning"},
        {"type": "pii_scan", "severity": "warning"},
    ]
    if target:
        rules += [
            {"type": "target_present", "column": target, "severity": "error"},
            {"type": "leakage", "target": target, "severity": "error"},
        ]
        if df[target].nunique() <= 50:
            rules.append({"type": "class_balance", "column": target, "min_fraction": 0.02, "severity": "warning"})
    return rules


def ruleset_version(rules: list[dict[str, Any]]) -> str:
    return "rs-" + hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest()[:12]


def run_validation(df: pd.DataFrame, rules: list[dict[str, Any]]) -> dict[str, Any]:
    results = []
    for r in rules:
        rtype = r.get("type")
        sev = r.get("severity", "error")
        if rtype not in RULES:
            results.append({"rule": rtype, "type": rtype, "severity": "error", **_res(False, f"unknown rule type '{rtype}'")})
            continue
        fn, desc = RULES[rtype]
        try:
            out = fn(df, r)
        except Exception as e:  # noqa: BLE001
            out = _res(False, f"rule raised an error: {e}", remediation="Check the rule parameters.")
        results.append({"rule": r.get("name") or rtype, "type": rtype, "description": desc, "severity": sev,
                        "params": {k: v for k, v in r.items() if k not in ("type", "severity", "name")}, **out})
    errors = [x for x in results if not x["passed"] and x["severity"] == "error"]
    warnings = [x for x in results if not x["passed"] and x["severity"] != "error"]
    status = FAIL if errors else (PASS_WITH_WARNINGS if warnings else PASS)
    return {
        "status": status,
        "summary": {"rules": len(results), "passed": len(results) - len(errors) - len(warnings),
                    "errors": len(errors), "warnings": len(warnings), "rows": len(df), "columns": len(df.columns)},
        "results": results,
    }


def unreadable_report(message: str, rule_type: str = "readable") -> dict[str, Any]:
    return {
        "status": FAIL,
        "summary": {"rules": 1, "passed": 0, "errors": 1, "warnings": 0},
        "results": [{
            "rule": rule_type, "type": rule_type, "severity": "error", "description": "File is readable in a supported format",
            **_res(False, message, remediation="Check the file encoding/format, or choose a supported format: "
                   "csv, tsv, json, jsonl, parquet, avro, orc, excel, text."),
        }],
    }
