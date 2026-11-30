"""Training worker entrypoint. Runs in an isolated process/container, never the control plane.

    python -m orrery.ml.train_entry --spec spec.json --data data.parquet --out ./model [--code train.py]

Metrics are streamed to stdout as ``::metric::{json}`` lines which the agent forwards.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .metrics import evaluate
from .package import runtime_environment, signature_from_frame, write_manifest
from .templates import TEMPLATES


def emit(kind: str, payload: dict[str, Any]) -> None:
    print(f"::{kind}::{json.dumps(payload, default=str)}", flush=True)


def log_metric(name: str, value: float, step: int = 0) -> None:
    emit("metric", {"name": name, "value": float(value), "step": int(step)})


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
    except Exception:  # noqa: BLE001
        pass


def split_frame(df: pd.DataFrame, spec: dict[str, Any]):
    split_col = spec.get("split_column", "split")
    if split_col in df.columns and set(df[split_col].astype(str)) & {"train"}:
        train = df[df[split_col].astype(str) == "train"]
        test = df[df[split_col].astype(str).isin(["test", "validation"])]
        return train.drop(columns=[split_col]), test.drop(columns=[split_col])
    from sklearn.model_selection import train_test_split

    target = spec.get("target")
    strat = None
    if spec["task_type"] == "classification" and target and df[target].value_counts().min() >= 2:
        strat = df[target]
    return train_test_split(df, test_size=spec.get("test_size", 0.2), random_state=spec.get("seed", 42), stratify=strat)


def build_preprocessor(x: pd.DataFrame):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    num = [c for c in x.columns if pd.api.types.is_numeric_dtype(x[c]) and not pd.api.types.is_bool_dtype(x[c])]
    cat = [c for c in x.columns if c not in num]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=50))]), cat),
    ])


class Context:
    """Object passed to custom ``train(ctx)`` functions."""

    def __init__(self, spec, train, test):
        self.spec = spec
        self.params = spec.get("params", {})
        self.target = spec.get("target")
        self.task_type = spec["task_type"]
        self.seed = spec.get("seed", 42)
        self.train = train
        self.test = test
        self.log_metric = log_metric

    def log(self, msg: str) -> None:
        print(msg, flush=True)


def train_pytorch(spec, x_train, y_train, out: Path, log) -> dict[str, Any]:  # pragma: no cover - optional dep
    import torch
    from torch import nn

    task = spec["task_type"]
    p = {**TEMPLATES["pytorch_mlp"].default_params, **spec.get("params", {})}
    xt = x_train.select_dtypes("number").fillna(0).to_numpy(dtype=np.float32)
    mean, std = xt.mean(axis=0), xt.std(axis=0) + 1e-8
    xn = (xt - mean) / std
    classes = sorted(pd.unique(y_train).tolist(), key=str) if task == "classification" else None
    yt = np.array([classes.index(v) for v in y_train]) if classes else y_train.to_numpy(dtype=np.float32)
    layers, dim = [], xn.shape[1]
    for h in p["hidden"]:
        layers += [nn.Linear(dim, h), nn.ReLU()]
        dim = h
    layers.append(nn.Linear(dim, len(classes) if classes else 1))
    model = nn.Sequential(*layers)
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"])
    loss_fn = nn.CrossEntropyLoss() if classes else nn.MSELoss()
    X = torch.from_numpy(xn)
    Y = torch.from_numpy(yt).long() if classes else torch.from_numpy(yt).view(-1, 1)
    for epoch in range(p["epochs"]):
        perm = torch.randperm(len(X))
        total = 0.0
        for i in range(0, len(X), p["batch_size"]):
            idx = perm[i : i + p["batch_size"]]
            opt.zero_grad()
            loss = loss_fn(model(X[idx]), Y[idx])
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        log_metric("train_loss", total / len(X), epoch)
    scripted = torch.jit.trace(model.eval(), X[:1])
    scripted.save(str(out / "model.pt"))
    return {"flavor": "pytorch", "framework": "pytorch", "model_file": "model.pt", "classes": classes,
            "normalization": {"mean": mean.tolist(), "std": std.tolist()},
            "feature_columns": list(x_train.select_dtypes("number").columns)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--code")
    a = ap.parse_args(argv)

    spec = json.loads(Path(a.spec).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seed = int(spec.get("seed", 42))
    set_seeds(seed)
    t0 = time.time()

    df = pd.read_parquet(a.data)
    target, task = spec.get("target"), spec["task_type"]
    exclude = set(spec.get("exclude_columns", []))
    if target is None or target not in df.columns:
        print(f"ERROR: target column '{target}' not found in dataset", file=sys.stderr)
        return 2
    df = df[[c for c in df.columns if c not in exclude]]
    train, test = split_frame(df, spec)
    features = [c for c in train.columns if c != target]
    x_train, y_train = train[features], train[target]
    x_test, y_test = test[features], test[target]
    print(f"dataset: {len(df)} rows | train={len(train)} test={len(test)} | {len(features)} features | task={task}", flush=True)
    emit("progress", {"stage": "fit", "pct": 10})

    template = spec["template"]
    manifest: dict[str, Any] = {}
    if template == "custom":
        if not a.code:
            print("ERROR: custom template requires training code", file=sys.stderr)
            return 2
        mspec = importlib.util.spec_from_file_location("orrery_user_train", a.code)
        mod = importlib.util.module_from_spec(mspec)  # type: ignore[arg-type]
        mspec.loader.exec_module(mod)  # type: ignore[union-attr]
        model = mod.train(Context(spec, train, test))
        import joblib

        joblib.dump(model, out / "model.joblib")
        manifest = {"flavor": "sklearn", "framework": "custom", "model_file": "model.joblib"}
    elif template == "pytorch_mlp":
        manifest = train_pytorch(spec, x_train, y_train, out, print)
        features = manifest.pop("feature_columns")
        x_train, x_test = x_train[features], x_test[features]
    else:
        tpl = TEMPLATES.get(template)
        if tpl is None or tpl.factory is None:
            print(f"ERROR: unknown template '{template}'", file=sys.stderr)
            return 2
        if not tpl.available:
            print(f"ERROR: template '{template}' requires `pip install orrery[{tpl.framework}]`", file=sys.stderr)
            return 2
        from sklearn.pipeline import Pipeline

        params = {**tpl.default_params, **spec.get("params", {})}
        if "hidden_layer_sizes" in params:
            params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
        estimator = tpl.factory(task, params, seed)
        model = Pipeline([("preprocess", build_preprocessor(x_train)), ("model", estimator)])
        model.fit(x_train, y_train)
        est = model.named_steps["model"]
        for attr, name in (("loss_curve_", "train_loss"), ("validation_scores_", "validation_score"),
                           ("validation_score_", "validation_score"), ("train_score_", "train_score")):
            values = getattr(est, attr, None)
            if values is not None:
                for i, v in enumerate(np.asarray(values, dtype=float).ravel()[:1000]):
                    log_metric(name, v, i)
        import joblib

        joblib.dump(model, out / "model.joblib")
        manifest = {"flavor": tpl.framework if tpl.framework in ("xgboost", "lightgbm") else "sklearn",
                    "framework": tpl.framework, "model_file": "model.joblib"}
    emit("progress", {"stage": "evaluate", "pct": 80})

    # Evaluate through the very same adapter the serving runtime will use.
    write_manifest(out, {**manifest, "task_type": task, "target": target,
                         "signature": signature_from_frame(x_train, [])})
    from .flavors import load_predictor

    predictor = load_predictor(out)
    classes = predictor.classes
    results: dict[str, Any] = {}
    for split_name, x, y in (("train", x_train, y_train), ("test", x_test, y_test)):
        if len(x) == 0:
            continue
        pred, proba = predictor.predict_raw(x)
        ev = evaluate(task, y.to_numpy(), pred, proba, classes)
        results[split_name] = ev
        for k, v in ev["metrics"].items():
            log_metric(f"{split_name}_{k}", v, 0)

    outputs = [{"name": "prediction", "type": "string" if task == "classification" and not all(
        isinstance(c, (int, float)) for c in (classes or [])) else "number"}]
    if task == "classification":
        outputs += [{"name": "probabilities", "type": "object"}, {"name": "score", "type": "number"}]
    test_pred = predictor.predict_raw(x_test)[0] if len(x_test) else np.array([])
    pred_baseline = (
        {str(k): int(v) for k, v in pd.Series(test_pred).astype(str).value_counts().items()}
        if task == "classification" else
        {"mean": float(np.mean(test_pred)) if len(test_pred) else None, "std": float(np.std(test_pred)) if len(test_pred) else None}
    )
    example = json.loads(x_test.head(1).to_json(orient="records")) if len(x_test) else []
    final = {
        **manifest,
        "task_type": task,
        "target": target,
        "classes": [c.item() if hasattr(c, "item") else c for c in classes] if classes is not None else None,
        "signature": signature_from_frame(x_train, outputs),
        "input_example": example[0] if example else None,
        "metrics": {f"test_{k}": v for k, v in results.get("test", {}).get("metrics", {}).items()},
        "evaluation": results.get("test"),
        "prediction_baseline": pred_baseline,
        "training": {"template": template, "params": spec.get("params", {}), "seed": seed,
                     "dataset_digest": spec.get("dataset_digest"), "rows_train": len(train), "rows_test": len(test),
                     "duration_s": round(time.time() - t0, 3)},
        "environment": runtime_environment(),
    }
    write_manifest(out, final)
    emit("result", {"metrics": final["metrics"], "duration_s": final["training"]["duration_s"],
                    "environment": final["environment"]})
    print(f"training complete in {final['training']['duration_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
