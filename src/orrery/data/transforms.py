"""Reusable preprocessing / feature-engineering steps and a DAG executor (spec §3.3).

A pipeline definition (configuration-as-code)::

    {
      "inputs":  {"raw": "<dataset_id>"},
      "steps": [
        {"id": "clean", "op": "dropna", "input": "raw", "params": {"columns": ["age"]}},
        {"id": "feat",  "op": "one_hot", "input": "clean", "params": {"columns": ["segment"]}},
        {"id": "split", "op": "train_test_split", "input": "feat", "params": {"test_size": 0.2}}
      ],
      "outputs": {"customer_features": "split"}
    }

Steps run on the execution plane (agents), never in the control plane.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

Op = Callable[[pd.DataFrame, dict[str, Any], dict[str, pd.DataFrame]], pd.DataFrame]
OPS: dict[str, tuple[Op, str]] = {}


def op(name: str, doc: str):
    def deco(fn: Op) -> Op:
        OPS[name] = (fn, doc)
        return fn

    return deco


def _cols(df: pd.DataFrame, p: dict[str, Any], numeric: bool = False) -> list[str]:
    cols = p.get("columns")
    if not cols:
        cols = list(df.select_dtypes("number").columns) if numeric else list(df.columns)
    return [c for c in cols if c in df.columns]


@op("select_columns", "Keep only the listed columns")
def _select(df, p, _):
    return df[[c for c in p["columns"] if c in df.columns]].copy()


@op("drop_columns", "Drop the listed columns")
def _drop(df, p, _):
    return df.drop(columns=[c for c in p["columns"] if c in df.columns])


@op("rename", "Rename columns: params.mapping = {old: new}")
def _rename(df, p, _):
    return df.rename(columns=p["mapping"])


@op("cast", "Cast columns: params.types = {col: 'float'|'int'|'str'|'bool'|'datetime'}")
def _cast(df, p, _):
    out = df.copy()
    for c, t in p["types"].items():
        if t == "datetime":
            out[c] = pd.to_datetime(out[c], errors="coerce")
        elif t in ("float", "int"):
            out[c] = pd.to_numeric(out[c], errors="coerce")
            if t == "int":
                out[c] = out[c].astype("Int64")
        else:
            out[c] = out[c].astype(t)
    return out


@op("dropna", "Drop rows with nulls in params.columns (or any column)")
def _dropna(df, p, _):
    return df.dropna(subset=p.get("columns") or None).reset_index(drop=True)


@op("fillna", "Impute nulls: params.strategy = mean|median|mode|value, params.value")
def _fillna(df, p, _):
    out = df.copy()
    strategy = p.get("strategy", "value")
    for c in _cols(out, p, numeric=strategy in ("mean", "median")):
        if strategy == "mean":
            out[c] = out[c].fillna(out[c].mean())
        elif strategy == "median":
            out[c] = out[c].fillna(out[c].median())
        elif strategy == "mode":
            m = out[c].mode()
            out[c] = out[c].fillna(m.iloc[0] if len(m) else None)
        else:
            out[c] = out[c].fillna(p.get("value"))
    return out


@op("filter", "Filter rows: params.column, params.op (==,!=,>,>=,<,<=,in,notnull), params.value")
def _filter(df, p, _):
    c, o, v = p["column"], p.get("op", "=="), p.get("value")
    s = df[c]
    masks = {
        "==": lambda: s == v, "!=": lambda: s != v, ">": lambda: s > v, ">=": lambda: s >= v,
        "<": lambda: s < v, "<=": lambda: s <= v, "in": lambda: s.isin(v), "notnull": lambda: s.notna(),
    }
    if o not in masks:
        raise ValueError(f"unsupported filter op {o}")
    return df[masks[o]()].reset_index(drop=True)


@op("dedupe", "Drop duplicate rows (optionally on params.columns)")
def _dedupe(df, p, _):
    return df.drop_duplicates(subset=p.get("columns") or None).reset_index(drop=True)


@op("one_hot", "One-hot encode categorical params.columns")
def _onehot(df, p, _):
    return pd.get_dummies(df, columns=_cols(df, p), dtype=int)


@op("label_encode", "Map categories to integer codes for params.columns")
def _labelenc(df, p, _):
    out = df.copy()
    for c in _cols(out, p):
        out[c] = out[c].astype("category").cat.codes
    return out


@op("standard_scale", "Standardise numeric params.columns to zero mean / unit variance")
def _std(df, p, _):
    out = df.copy()
    for c in _cols(out, p, numeric=True):
        sd = out[c].std()
        out[c] = (out[c] - out[c].mean()) / (sd if sd else 1.0)
    return out


@op("min_max_scale", "Scale numeric params.columns to [0, 1]")
def _mm(df, p, _):
    out = df.copy()
    for c in _cols(out, p, numeric=True):
        lo, hi = out[c].min(), out[c].max()
        out[c] = (out[c] - lo) / ((hi - lo) or 1.0)
    return out


@op("log_transform", "Apply log1p to numeric params.columns")
def _log(df, p, _):
    out = df.copy()
    for c in _cols(out, p, numeric=True):
        out[c] = np.log1p(out[c].clip(lower=0))
    return out


@op("clip", "Clip numeric params.columns to params.lower/params.upper")
def _clip(df, p, _):
    out = df.copy()
    for c in _cols(out, p, numeric=True):
        out[c] = out[c].clip(lower=p.get("lower"), upper=p.get("upper"))
    return out


@op("derive", "Arithmetic feature: params.name = params.left <op> params.right (column or constant)")
def _derive(df, p, _):
    out = df.copy()
    left = out[p["left"]]
    right = out[p["right"]] if isinstance(p["right"], str) and p["right"] in out.columns else p["right"]
    fn = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide}[p.get("op", "+")]
    out[p["name"]] = fn(left, right)
    return out


@op("sample", "Random sample: params.n or params.frac, params.seed")
def _sample(df, p, _):
    return df.sample(n=p.get("n"), frac=p.get("frac"), random_state=p.get("seed", 42)).reset_index(drop=True)


@op("train_test_split", "Add a `split` column (train/test[/validation]); stratify on params.stratify")
def _split(df, p, _):
    from sklearn.model_selection import train_test_split

    out = df.copy().reset_index(drop=True)
    strat = out[p["stratify"]] if p.get("stratify") else None
    train_idx, test_idx = train_test_split(out.index, test_size=p.get("test_size", 0.2),
                                           random_state=p.get("seed", 42), stratify=strat)
    out[p.get("column", "split")] = "train"
    out.loc[test_idx, p.get("column", "split")] = "test"
    if p.get("validation_size"):
        tr = out.index[out[p.get("column", "split")] == "train"]
        _, val_idx = train_test_split(tr, test_size=p["validation_size"], random_state=p.get("seed", 42))
        out.loc[val_idx, p.get("column", "split")] = "validation"
    return out


@op("join", "Join with another input: params.right (input/step id), params.on, params.how")
def _join(df, p, env):
    return df.merge(env[p["right"]], on=p["on"], how=p.get("how", "inner"))


@op("concat", "Row-wise concat with params.others (list of input/step ids)")
def _concat(df, p, env):
    return pd.concat([df] + [env[o] for o in p["others"]], ignore_index=True)


def topo_order(definition: dict[str, Any]) -> list[dict[str, Any]]:
    steps = {s["id"]: s for s in definition.get("steps", [])}
    inputs = set(definition.get("inputs", {}))
    deps: dict[str, set[str]] = {}
    for sid, s in steps.items():
        d = set(s.get("depends_on", []))
        if s.get("input"):
            d.add(s["input"])
        for k in ("right",):
            if isinstance(s.get("params", {}).get(k), str):
                d.add(s["params"][k])
        d |= set(s.get("params", {}).get("others", []))
        unknown = d - inputs - set(steps)
        if unknown:
            raise ValueError(f"step '{sid}' references unknown nodes {sorted(unknown)}")
        deps[sid] = d & set(steps)
    order, visiting, done = [], set(), set()

    def visit(n: str):
        if n in done:
            return
        if n in visiting:
            raise ValueError(f"pipeline contains a cycle at '{n}'")
        visiting.add(n)
        for m in deps[n]:
            visit(m)
        visiting.discard(n)
        done.add(n)
        order.append(steps[n])

    for sid in steps:
        visit(sid)
    return order


def validate_definition(definition: dict[str, Any]) -> None:
    for s in definition.get("steps", []):
        if s.get("op") not in OPS:
            raise ValueError(f"unknown op '{s.get('op')}' in step '{s.get('id')}'; available: {sorted(OPS)}")
    topo_order(definition)
    steps = {s["id"] for s in definition.get("steps", [])}
    for name, sid in definition.get("outputs", {}).items():
        if sid not in steps and sid not in definition.get("inputs", {}):
            raise ValueError(f"output '{name}' references unknown step '{sid}'")


def execute(definition: dict[str, Any], frames: dict[str, pd.DataFrame], log: Callable[[str], None] = print):
    env = dict(frames)
    status: dict[str, Any] = {}
    for step in topo_order(definition):
        fn, _ = OPS[step["op"]]
        src = env[step["input"]] if step.get("input") else next(iter(frames.values()))
        log(f"[step {step['id']}] {step['op']} on {len(src)} rows")
        try:
            env[step["id"]] = fn(src, step.get("params", {}), env)
        except Exception as e:
            status[step["id"]] = {"status": "failed", "error": str(e)}
            log(f"[step {step['id']}] FAILED: {e}")
            raise RuntimeError(f"step '{step['id']}' ({step['op']}) failed: {e}") from e
        status[step["id"]] = {"status": "succeeded", "rows": len(env[step["id"]]), "columns": len(env[step["id"]].columns)}
        log(f"[step {step['id']}] -> {len(env[step['id']])} rows x {len(env[step['id']].columns)} cols")
    outputs = {name: env[sid] for name, sid in definition.get("outputs", {}).items()}
    return outputs, status
