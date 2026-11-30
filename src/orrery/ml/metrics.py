"""Task-aware evaluation metrics (spec §3.6). Each metric carries its definition."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

DEFINITIONS = {
    "accuracy": "Fraction of predictions equal to the true label.",
    "precision": "TP / (TP + FP), {avg}-averaged across classes.",
    "recall": "TP / (TP + FN), {avg}-averaged across classes.",
    "f1": "Harmonic mean of precision and recall, {avg}-averaged.",
    "roc_auc": "Area under the ROC curve (one-vs-rest for multiclass).",
    "pr_auc": "Average precision (area under precision-recall curve), binary only.",
    "log_loss": "Negative log-likelihood of the true labels under predicted probabilities.",
    "mae": "Mean absolute error.",
    "mse": "Mean squared error.",
    "rmse": "Root mean squared error.",
    "r2": "Coefficient of determination (1 - SS_res / SS_tot).",
    "mape": "Mean absolute percentage error (rows with y=0 excluded).",
}


def classification_metrics(y_true, y_pred, y_proba=None, classes=None) -> dict[str, Any]:
    from sklearn import metrics as m

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(classes) if classes is not None else sorted(set(y_true) | set(y_pred), key=str)
    binary = len(labels) == 2
    avg = "binary" if binary else "macro"
    kw = {"average": avg, "zero_division": 0}
    if binary:
        kw["pos_label"] = labels[1]
    out: dict[str, Any] = {
        "accuracy": float(m.accuracy_score(y_true, y_pred)),
        "precision": float(m.precision_score(y_true, y_pred, **kw)),
        "recall": float(m.recall_score(y_true, y_pred, **kw)),
        "f1": float(m.f1_score(y_true, y_pred, **kw)),
    }
    if y_proba is not None:
        try:
            proba = np.asarray(y_proba)
            if binary:
                pos = (y_true == labels[1]).astype(int)
                out["roc_auc"] = float(m.roc_auc_score(pos, proba[:, 1]))
                out["pr_auc"] = float(m.average_precision_score(pos, proba[:, 1]))
            else:
                out["roc_auc"] = float(m.roc_auc_score(y_true, proba, multi_class="ovr", labels=labels))
            out["log_loss"] = float(m.log_loss(y_true, proba, labels=labels))
        except Exception:  # noqa: BLE001 - metric not computable for this data
            pass
    cm = m.confusion_matrix(y_true, y_pred, labels=labels)
    per_class = m.precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "metrics": out,
        "confusion_matrix": {"labels": [str(x) for x in labels], "matrix": cm.tolist()},
        "per_class": {
            str(lbl): {"precision": float(per_class[0][i]), "recall": float(per_class[1][i]),
                       "f1": float(per_class[2][i]), "support": int(per_class[3][i])}
            for i, lbl in enumerate(labels)
        },
        "averaging": avg,
        "definitions": {k: DEFINITIONS[k].format(avg=avg) for k in out},
    }


def regression_metrics(y_true, y_pred) -> dict[str, Any]:
    from sklearn import metrics as m

    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    mse = float(m.mean_squared_error(y_true, y_pred))
    out = {
        "mae": float(m.mean_absolute_error(y_true, y_pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(m.r2_score(y_true, y_pred)),
    }
    nz = y_true != 0
    if nz.any():
        out["mape"] = float(np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])))
    return {"metrics": out, "averaging": None, "definitions": {k: DEFINITIONS[k] for k in out}}


def evaluate(task_type: str, y_true, y_pred, y_proba=None, classes=None) -> dict[str, Any]:
    if task_type == "classification":
        return classification_metrics(y_true, y_pred, y_proba, classes)
    if task_type == "regression":
        return regression_metrics(y_true, y_pred)
    raise ValueError(f"no built-in metrics for task type '{task_type}'; supply a custom evaluation function")


OPS = {
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    "==": lambda a, b: a == b,
}


def apply_gates(metrics: dict[str, float], gates: list[dict[str, Any]], baseline: dict[str, float] | None = None):
    """Quality gates: [{"metric": "f1", "op": ">=", "threshold": 0.8}] or
    {"metric": "f1", "op": ">=", "relative_to": "baseline", "tolerance": 0.01}."""
    results = []
    for g in gates:
        name, op = g["metric"], g.get("op", ">=")
        value = metrics.get(name)
        threshold = g.get("threshold")
        if g.get("relative_to") == "baseline" and not (baseline and name in baseline):
            threshold = g.get("threshold")  # optional absolute fallback when no production baseline exists
        elif g.get("relative_to") == "baseline":
            tol = float(g.get("tolerance", 0.0))
            threshold = baseline[name] - tol if op in (">", ">=") else baseline[name] + tol
        if value is None:
            results.append({**g, "value": value, "threshold": threshold, "passed": False,
                            "message": f"metric '{name}' unavailable for this evaluation"})
            continue
        if threshold is None:
            why = ("no production baseline to compare against — promote a version to production, or add an absolute "
                   "'threshold' as a fallback") if g.get("relative_to") == "baseline" else "no threshold given"
            results.append({**g, "value": value, "threshold": None, "passed": False, "message": f"{name}: {why}"})
            continue
        passed = OPS[op](float(value), float(threshold))
        results.append({**g, "value": value, "threshold": threshold, "passed": passed,
                        "message": f"{name}={value:.4f} {op} {threshold:.4f}: {'PASS' if passed else 'FAIL'}"})
    return all(r["passed"] for r in results), results


# ------------------------------------------------------------------------------------------ unsupervised

UNSUPERVISED_DEFINITIONS = {
    "silhouette": "Mean silhouette coefficient (-1..1): how much closer points are to their own cluster than to "
                  "the next one. > 0.5 strong, 0.25–0.5 reasonable, < 0.25 weak structure.",
    "davies_bouldin": "Average similarity of each cluster to its most similar cluster (lower is better, 0 is best).",
    "calinski_harabasz": "Ratio of between- to within-cluster dispersion (higher is better).",
    "n_clusters": "Number of clusters found.",
    "largest_cluster_share": "Share of rows in the largest cluster (very high values suggest one dominant blob).",
    "adjusted_rand": "Agreement between clusters and known labels, corrected for chance (1 = identical).",
    "normalized_mutual_info": "Shared information between clusters and known labels (0..1).",
    "anomaly_rate": "Share of rows flagged as anomalies.",
    "precision": "Of the flagged rows, the share that are truly anomalous (requires known labels).",
    "recall": "Of the truly anomalous rows, the share that were flagged (requires known labels).",
    "f1": "Harmonic mean of anomaly precision and recall (requires known labels).",
    "roc_auc": "Ranking quality of the anomaly score against known labels.",
    "pr_auc": "Average precision of the anomaly score against known labels.",
    "explained_variance": "Share of the (preprocessed) variance kept by the components.",
    "reconstruction_error": "Mean squared error when projecting back from the components.",
}


def _dense(m):
    return m.toarray() if hasattr(m, "toarray") else np.asarray(m)


def _features(pipeline, x):
    return _dense(pipeline[:-1].transform(x)) if hasattr(pipeline, "steps") and len(pipeline.steps) > 1 else _dense(x)


def silhouette(pipeline, x, seed: int = 42, sample: int = 5000) -> float | None:
    from sklearn.metrics import silhouette_score

    labels = np.asarray(pipeline.predict(x))
    k = len(set(labels))
    if k < 2 or k >= len(labels):
        return None
    xt = _features(pipeline, x)
    return float(silhouette_score(xt, labels, sample_size=min(sample, len(labels)), random_state=seed))


def unsupervised_metrics(task: str, pipeline, x, y=None, *, seed: int = 42, anomaly_label=None) -> dict[str, Any]:
    from sklearn import metrics as m

    out: dict[str, Any] = {}
    details: dict[str, Any] = {}
    if task == "clustering":
        labels = np.asarray(pipeline.predict(x))
        sizes = pd.Series(labels).value_counts()
        out["n_clusters"] = int(sizes.size)
        out["largest_cluster_share"] = float(sizes.max() / len(labels))
        details["cluster_sizes"] = {str(k): int(v) for k, v in sizes.sort_index().items()}
        if 2 <= sizes.size < len(labels):
            xt = _features(pipeline, x)
            out["silhouette"] = silhouette(pipeline, x, seed)
            out["davies_bouldin"] = float(m.davies_bouldin_score(xt, labels))
            out["calinski_harabasz"] = float(m.calinski_harabasz_score(xt, labels))
        if y is not None:
            yt = np.asarray(y).astype(str)
            out["adjusted_rand"] = float(m.adjusted_rand_score(yt, labels))
            out["normalized_mutual_info"] = float(m.normalized_mutual_info_score(yt, labels))
    elif task == "anomaly_detection":
        flags = np.asarray(pipeline.predict(x)) == -1
        score = -np.asarray(pipeline.decision_function(x), dtype=float)
        out["anomaly_rate"] = float(flags.mean())
        details["score_quantiles"] = {q: float(np.quantile(score, q / 100)) for q in (50, 90, 99)}
        if y is not None:
            ys = pd.Series(np.asarray(y)).astype(str)
            pos = str(anomaly_label) if anomaly_label is not None else ys.value_counts().idxmin()
            truth = (ys == pos).to_numpy()
            details["anomaly_label"] = pos
            out["precision"] = float(m.precision_score(truth, flags, zero_division=0))
            out["recall"] = float(m.recall_score(truth, flags, zero_division=0))
            out["f1"] = float(m.f1_score(truth, flags, zero_division=0))
            if 0 < truth.sum() < len(truth):
                out["roc_auc"] = float(m.roc_auc_score(truth, score))
                out["pr_auc"] = float(m.average_precision_score(truth, score))
    elif task == "dimensionality_reduction":
        est = pipeline[-1] if hasattr(pipeline, "steps") else pipeline
        xt = _features(pipeline, x)
        z = est.transform(xt)
        out["explained_variance"] = float(np.sum(getattr(est, "explained_variance_ratio_", [np.nan])))
        if hasattr(est, "inverse_transform"):
            out["reconstruction_error"] = float(np.mean((xt - est.inverse_transform(z)) ** 2))
        details["components"] = int(z.shape[1])
    else:
        raise ValueError(f"no unsupervised metrics for task '{task}'")
    out = {k: v for k, v in out.items() if v is not None}
    return {"metrics": out, "details": details, "averaging": None,
            "definitions": {k: UNSUPERVISED_DEFINITIONS[k] for k in out if k in UNSUPERVISED_DEFINITIONS}}
