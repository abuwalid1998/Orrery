"""Dataset schema inference & profiling. Profiles double as drift baselines."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def logical_type(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_integer_dtype(s):
        return "integer"
    if pd.api.types.is_float_dtype(s):
        return "number"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    return "string"


def infer_schema(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "columns": [
            {"name": str(c), "dtype": str(df[c].dtype), "type": logical_type(df[c]), "nullable": bool(df[c].isna().any())}
            for c in df.columns
        ]
    }


def _clean(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (pd.Timestamp,)):
        return v.isoformat()
    return v


def profile_dataframe(df: pd.DataFrame, bins: int = 10) -> dict[str, Any]:
    n = len(df)
    cols: dict[str, Any] = {}
    for c in df.columns:
        s = df[c]
        t = logical_type(s)
        nulls = int(s.isna().sum())
        info: dict[str, Any] = {
            "type": t,
            "dtype": str(s.dtype),
            "null_count": nulls,
            "null_fraction": round(nulls / n, 6) if n else 0.0,
        }
        try:
            info["unique"] = int(s.nunique(dropna=True))
        except TypeError:
            info["unique"] = None
        nonnull = s.dropna()
        if t in ("integer", "number") and len(nonnull):
            arr = nonnull.astype(float).to_numpy()
            q = np.quantile(arr, [0.01, 0.25, 0.5, 0.75, 0.99])
            info.update(
                min=_clean(arr.min()),
                max=_clean(arr.max()),
                mean=_clean(arr.mean()),
                std=_clean(arr.std()),
                p01=_clean(q[0]),
                p25=_clean(q[1]),
                median=_clean(q[2]),
                p75=_clean(q[3]),
                p99=_clean(q[4]),
            )
            lo, hi = float(arr.min()), float(arr.max())
            if lo == hi:
                hi = lo + 1.0
            counts, edges = np.histogram(arr, bins=bins, range=(lo, hi))
            info["histogram"] = {"edges": [float(e) for e in edges], "counts": [int(x) for x in counts]}
        elif len(nonnull):
            vc = nonnull.astype(str).value_counts()
            info["top_values"] = {str(k): int(v) for k, v in vc.head(20).items()}
            info["other_count"] = int(vc.iloc[20:].sum()) if len(vc) > 20 else 0
            if t == "string":
                lens = nonnull.astype(str).str.len()
                info["avg_length"] = _clean(lens.mean())
        cols[str(c)] = info
    return {
        "row_count": n,
        "column_count": len(df.columns),
        "duplicate_rows": int(df.duplicated().sum()) if n else 0,
        "memory_bytes": int(df.memory_usage(deep=True).sum()),
        "columns": cols,
    }


def preview(df: pd.DataFrame, n: int = 50) -> dict[str, Any]:
    head = df.head(n)
    records = [{k: _clean(v) for k, v in row.items()} for row in head.to_dict(orient="records")]
    return {"columns": [str(c) for c in df.columns], "rows": records, "total_rows": len(df)}
