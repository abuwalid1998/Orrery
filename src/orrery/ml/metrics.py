"""Task-aware evaluation metrics (spec §3.6). Each metric carries its definition."""

from __future__ import annotations

from typing import Any

import numpy as np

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
