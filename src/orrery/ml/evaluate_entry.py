"""Evaluation worker entrypoint (isolated process).

    python -m orrery.ml.evaluate_entry --model-dir ./model --data data.parquet --target y --out result.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .flavors import load_predictor
from .metrics import evaluate


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--target")
    ap.add_argument("--split", default=None, help="only evaluate rows whose `split` column equals this value")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    predictor = load_predictor(a.model_dir)
    df = pd.read_parquet(a.data)
    if a.split and "split" in df.columns:
        df = df[df["split"].astype(str) == a.split]
    target = a.target or predictor.manifest.get("target")
    if predictor.task_type == "text_generation":
        from .llm import evaluate_llm

        result = evaluate_llm(predictor, df)
        Path(a.out).write_text(json.dumps(result, default=str))
        print(json.dumps(result["metrics"]), flush=True)
        return 0
    if predictor.task_type not in ("classification", "regression"):
        from .metrics import unsupervised_metrics

        y = df[target] if target and target in df.columns else None
        x = predictor.frame(df.drop(columns=[target], errors="ignore").to_dict(orient="records")) if target else \
            predictor.frame(df.to_dict(orient="records"))
        result = unsupervised_metrics(predictor.task_type, predictor.model, x, y)
        result["rows"] = len(df)
        Path(a.out).write_text(json.dumps(result, default=str))
        print(json.dumps(result["metrics"]), flush=True)
        return 0
    if target not in df.columns:
        print(f"ERROR: target column '{target}' not in evaluation dataset", file=sys.stderr)
        return 2
    x = predictor.frame(df.drop(columns=[target]).to_dict(orient="records"))
    pred, proba = predictor.predict_raw(x)
    result = evaluate(predictor.task_type, df[target].to_numpy(), pred, proba, predictor.classes)
    result["rows"] = len(df)
    Path(a.out).write_text(json.dumps(result, default=str))
    print(json.dumps(result["metrics"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
