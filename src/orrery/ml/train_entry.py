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

from .metrics import evaluate, unsupervised_metrics
from .package import runtime_environment, signature_from_frame, write_manifest
from .templates import TEMPLATES, coerce_params, learning_of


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
    for h in _layers(p["hidden"]):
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


def _layers(v: Any) -> tuple[int, ...]:
    if isinstance(v, str):
        return tuple(int(x) for x in v.replace(" ", "").split(",") if x)
    return tuple(int(x) for x in v)


def build_estimator(tpl, task: str, params: dict[str, Any], seed: int):
    params = dict(params)
    if "hidden_layer_sizes" in params:
        params["hidden_layer_sizes"] = _layers(params["hidden_layer_sizes"])
    if task != "classification":
        params.pop("class_weight", None)  # only classifiers accept it
    return tpl.factory(task, params, seed)


SCORERS = {"accuracy": "accuracy", "f1": ("f1", "f1_macro"), "roc_auc": ("roc_auc", "roc_auc_ovr"),
           "precision": ("precision", "precision_macro"), "recall": ("recall", "recall_macro"),
           "log_loss": "neg_log_loss", "r2": "r2", "rmse": "neg_root_mean_squared_error",
           "mae": "neg_mean_absolute_error", "mse": "neg_mean_squared_error"}


def _scorer(metric: str | None, task: str, n_classes: int) -> str:
    if not metric:
        return ("roc_auc" if n_classes == 2 else "f1_macro") if task == "classification" else "neg_root_mean_squared_error"
    s = SCORERS.get(metric, metric)
    return (s[0] if n_classes == 2 else s[1]) if isinstance(s, tuple) else s


def _space(tpl, overrides: dict[str, Any] | None, grid: bool) -> dict[str, Any]:
    """Search space from the template's tune hints (or user overrides), keyed for the sklearn Pipeline."""
    from scipy import stats

    schema = {p["name"]: p for p in tpl.params}
    hints = {k: p["tune"] for k, p in schema.items() if p.get("tune") is not None}
    hints.update(overrides or {})
    space: dict[str, Any] = {}
    for name, hint in hints.items():
        p = schema.get(name, {})
        if isinstance(hint, dict):
            hint = [hint.get("min"), hint.get("max")]
        numeric_range = (isinstance(hint, list) and len(hint) == 2 and p.get("type") in ("int", "float")
                         and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in hint))
        if numeric_range:
            lo, hi = hint
            if grid:
                vals = sorted({lo, (lo + hi) / 2, hi}) if p["type"] == "float" else sorted({int(lo), int((lo + hi) // 2), int(hi)})
            elif p["type"] == "int":
                vals = stats.randint(int(lo), int(hi) + 1)
            elif p.get("log"):
                vals = stats.loguniform(lo, hi)
            else:
                vals = stats.uniform(lo, hi - lo)
        else:
            vals = list(hint) if isinstance(hint, list) else [hint]
        if name == "hidden_layer_sizes":
            vals = [_layers(v) for v in vals]
        space[f"model__{name}"] = vals
    return space


def _jsonable(v: Any) -> Any:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, tuple):
        return ",".join(str(x) for x in v)
    return v


def tune_supervised(pipeline, tpl, task: str, x, y, tuning: dict[str, Any], seed: int):
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

    grid = tuning.get("method") == "grid"
    space = _space(tpl, tuning.get("space"), grid)
    if not space:
        raise ValueError(f"template '{tpl.name}' has no tunable parameters")
    scoring = _scorer(tuning.get("metric"), task, int(pd.Series(y).nunique()))
    cv = int(tuning.get("cv", 3))
    if grid:
        search = GridSearchCV(pipeline, space, cv=cv, scoring=scoring, n_jobs=1, refit=True, error_score=np.nan)
    else:
        search = RandomizedSearchCV(pipeline, space, n_iter=int(tuning.get("trials", 20)), cv=cv, scoring=scoring,
                                    random_state=seed, n_jobs=1, refit=True, error_score=np.nan)
    print(f"tuning: {'grid' if grid else 'random'} search, {cv}-fold CV, scoring={scoring}", flush=True)
    search.fit(x, y)
    trials = []
    for i, (params, score) in enumerate(zip(search.cv_results_["params"], search.cv_results_["mean_test_score"], strict=True)):
        clean = {k.removeprefix("model__"): _jsonable(v) for k, v in params.items()}
        sc = None if np.isnan(score) else float(score)
        trials.append({"trial": i, "params": clean, "score": sc})
        if sc is not None:
            log_metric("tuning_cv_score", sc, i)
    best = {k.removeprefix("model__"): _jsonable(v) for k, v in search.best_params_.items()}
    print(f"tuning: best {scoring}={search.best_score_:.4f} with {best}", flush=True)
    return search.best_estimator_, {"method": "grid" if grid else "random", "scoring": scoring, "cv": cv,
                                    "trials": trials, "best_params": best, "best_score": float(search.best_score_)}


def fit_unsupervised(tpl, task: str, x_train, params: dict[str, Any], seed: int, tuning: dict[str, Any]):
    from sklearn.pipeline import Pipeline

    from .metrics import silhouette

    report = None
    if tuning.get("enabled") and task == "clustering" and tpl.name in ("kmeans", "gaussian_mixture", "birch"):
        kp = "n_components" if tpl.name == "gaussian_mixture" else "n_clusters"
        hint = (tuning.get("space") or {}).get(kp) or next(p["tune"] for p in tpl.params if p["name"] == kp)
        lo, hi = (hint[0], hint[-1]) if isinstance(hint, list) else (hint["min"], hint["max"])
        best, trials = None, []
        for k in range(int(lo), int(hi) + 1):
            pipe = Pipeline([("preprocess", build_preprocessor(x_train)),
                             ("model", build_estimator(tpl, task, {**params, kp: k}, seed))])
            pipe.fit(x_train)
            s = silhouette(pipe, x_train, seed)
            trials.append({"trial": len(trials), "params": {kp: k}, "score": s})
            if s is not None:
                log_metric("tuning_silhouette", s, k)
                if best is None or s > best[1]:
                    best = (k, s, pipe)
        if best is None:
            raise ValueError("could not evaluate any cluster count")
        print(f"tuning: best {kp}={best[0]} (silhouette {best[1]:.4f})", flush=True)
        return best[2], {"method": "grid", "scoring": "silhouette", "trials": trials,
                         "best_params": {kp: best[0]}, "best_score": best[1]}
    pipe = Pipeline([("preprocess", build_preprocessor(x_train)), ("model", build_estimator(tpl, task, params, seed))])
    pipe.fit(x_train)
    return pipe, report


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
    target, task, template = spec.get("target"), spec["task_type"], spec["template"]
    learning = learning_of(task)

    if template == "llm_finetune":
        from .llm import train_llm

        return train_llm(spec, df, out, log_metric=log_metric, emit=emit)

    exclude = set(spec.get("exclude_columns", []))
    if learning == "supervised" and (target is None or target not in df.columns):
        print(f"ERROR: supervised learning needs a target column; '{target}' not found in dataset", file=sys.stderr)
        return 2
    if target and target not in df.columns:
        print(f"ERROR: column '{target}' not found in dataset", file=sys.stderr)
        return 2
    df = df[[c for c in df.columns if c not in exclude]]
    train, test = split_frame(df, spec)
    features = [c for c in train.columns if c != target]
    x_train, x_test = train[features], test[features]
    y_train = train[target] if target else None
    y_test = test[target] if target else None
    print(f"dataset: {len(df)} rows | train={len(train)} test={len(test)} | {len(features)} features | "
          f"task={task} ({learning})", flush=True)
    emit("progress", {"stage": "fit", "pct": 10})

    tuning = spec.get("tuning") or {}
    manifest: dict[str, Any] = {}
    tuning_report = None
    model = None
    if template == "custom":
        if not a.code:
            print("ERROR: custom template requires training code", file=sys.stderr)
            return 2
        mspec = importlib.util.spec_from_file_location("orrery_user_train", a.code)
        mod = importlib.util.module_from_spec(mspec)  # type: ignore[arg-type]
        mspec.loader.exec_module(mod)  # type: ignore[union-attr]
        model = mod.train(Context(spec, train, test))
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
            print(f"ERROR: template '{template}' requires `pip install orrery[{tpl.framework}]` on this agent", file=sys.stderr)
            return 2
        if task not in tpl.task_types:
            print(f"ERROR: template '{template}' does not support task '{task}'", file=sys.stderr)
            return 2
        params = coerce_params(tpl, {**tpl.default_params, **spec.get("params", {})})
        if learning == "supervised":
            from sklearn.pipeline import Pipeline

            model = Pipeline([("preprocess", build_preprocessor(x_train)), ("model", build_estimator(tpl, task, params, seed))])
            if tuning.get("enabled"):
                model, tuning_report = tune_supervised(model, tpl, task, x_train, y_train, tuning, seed)
            else:
                model.fit(x_train, y_train)
        else:
            model, tuning_report = fit_unsupervised(tpl, task, x_train, params, seed, tuning)
        est = model.named_steps["model"]
        for attr, name in (("loss_curve_", "train_loss"), ("validation_scores_", "validation_score"),
                           ("validation_score_", "validation_score"), ("train_score_", "train_score")):
            values = getattr(est, attr, None)
            if values is not None:
                for i, v in enumerate(np.asarray(values, dtype=float).ravel()[:1000]):
                    log_metric(name, v, i)
        manifest = {"flavor": tpl.framework if tpl.framework in ("xgboost", "lightgbm") else "sklearn",
                    "framework": tpl.framework, "model_file": "model.joblib"}
    if model is not None:
        import joblib

        joblib.dump(model, out / "model.joblib")
    emit("progress", {"stage": "evaluate", "pct": 80})

    # Evaluate through the very same adapter the serving runtime will use.
    write_manifest(out, {**manifest, "task_type": task, "target": target,
                         "signature": signature_from_frame(x_train, [])})
    from .flavors import load_predictor

    predictor = load_predictor(out)
    classes = predictor.classes if learning == "supervised" else None
    results: dict[str, Any] = {}
    for split_name, x, y in (("train", x_train, y_train), ("test", x_test, y_test)):
        if len(x) == 0:
            continue
        if learning == "supervised":
            pred, proba = predictor.predict_raw(x)
            ev = evaluate(task, y.to_numpy(), pred, proba, classes)
        else:
            ev = unsupervised_metrics(task, predictor.model, x, y, seed=seed,
                                      anomaly_label=spec.get("params", {}).get("anomaly_label"))
        results[split_name] = ev
        for k, v in ev["metrics"].items():
            log_metric(f"{split_name}_{k}", v, 0)

    outputs = output_signature(task, classes)
    pred_baseline = prediction_baseline(task, predictor, x_test)
    example = json.loads(x_test.head(1).to_json(orient="records")) if len(x_test) else []
    final = {
        **manifest,
        "task_type": task,
        "learning": learning,
        "target": target,
        "classes": [c.item() if hasattr(c, "item") else c for c in classes] if classes is not None else None,
        "signature": signature_from_frame(x_train, outputs),
        "input_example": example[0] if example else None,
        "metrics": {f"test_{k}": v for k, v in results.get("test", {}).get("metrics", {}).items()},
        "evaluation": results.get("test"),
        "prediction_baseline": pred_baseline,
        "training": {"template": template, "params": spec.get("params", {}), "seed": seed,
                     "dataset_digest": spec.get("dataset_digest"), "rows_train": len(train), "rows_test": len(test),
                     "duration_s": round(time.time() - t0, 3), "tuning": tuning_report},
        "environment": runtime_environment(),
    }
    write_manifest(out, final)
    emit("result", {"metrics": final["metrics"], "duration_s": final["training"]["duration_s"],
                    "environment": final["environment"], "tuning": tuning_report})
    print(f"training complete in {final['training']['duration_s']}s", flush=True)
    return 0


def output_signature(task: str, classes) -> list[dict[str, Any]]:
    if task == "classification":
        kind = "string" if not all(isinstance(c, (int, float)) for c in (classes or [])) else "number"
        return [{"name": "prediction", "type": kind}, {"name": "probabilities", "type": "object"},
                {"name": "score", "type": "number"}]
    if task == "regression":
        return [{"name": "prediction", "type": "number"}]
    if task == "clustering":
        return [{"name": "cluster", "type": "integer", "description": "assigned cluster id"},
                {"name": "prediction", "type": "integer"}]
    if task == "anomaly_detection":
        return [{"name": "prediction", "type": "string", "description": "anomaly | normal"},
                {"name": "is_anomaly", "type": "boolean"},
                {"name": "anomaly_score", "type": "number", "description": "higher = more anomalous"}]
    if task == "dimensionality_reduction":
        return [{"name": "components", "type": "array"}]
    return [{"name": "prediction", "type": "string"}]


def prediction_baseline(task: str, predictor, x_test) -> dict[str, Any] | None:
    if len(x_test) == 0:
        return None
    if task == "dimensionality_reduction":
        return None
    if task in ("classification", "clustering", "anomaly_detection"):
        preds = [str(o.get("prediction")) for o in predictor.predict(json.loads(x_test.to_json(orient="records")))]
        return {k: int(v) for k, v in pd.Series(preds).value_counts().items()}
    pred = predictor.predict_raw(x_test)[0]
    return {"mean": float(np.mean(pred)), "std": float(np.std(pred))}


if __name__ == "__main__":
    sys.exit(main())
