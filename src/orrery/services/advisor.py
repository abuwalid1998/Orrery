"""Algorithm advisor: "what should I train on this dataset?"

Reads the dataset profile (no model code runs in the control plane), infers the learning problem and ranks the
catalog's algorithms with plain-language reasons and suggested parameters. Heuristics are deliberately simple and
explainable — the advisor proposes, the user decides, and automatic tuning / multi-candidate runs settle the rest.
"""

from __future__ import annotations

from typing import Any

from ..ml.templates import TASKS, TEMPLATES, learning_of

LLM_COLUMN_SETS = [("prompt", "completion"), ("prompt", "response"), ("instruction", "output"), ("question", "answer"),
                   ("input", "output"), ("messages",), ("conversations",), ("text",)]


def _summary(profile: dict[str, Any], target: str | None) -> dict[str, Any]:
    cols = profile.get("columns", {})
    features = {k: v for k, v in cols.items() if k != target}
    numeric = [k for k, v in features.items() if v.get("type") in ("integer", "number")]
    categorical = [k for k, v in features.items() if v.get("type") in ("string", "categorical", "boolean")]
    rows = int(profile.get("row_count", 0))
    high_card = [k for k in categorical if (features[k].get("unique") or 0) > max(50, rows * 0.5)]
    missing = [k for k, v in features.items() if (v.get("null_fraction") or 0) > 0]
    long_text = [k for k, v in features.items() if v.get("type") == "string" and (v.get("avg_length") or 0) > 60]
    return {"rows": rows, "features": len(features), "numeric": numeric, "categorical": categorical,
            "high_cardinality": high_card, "with_missing": missing, "long_text": long_text}


def detect_llm_format(columns: list[str]) -> str | None:
    lower = {c.lower() for c in columns}
    for combo in LLM_COLUMN_SETS:
        if all(c in lower for c in combo):
            return "+".join(combo)
    return None


def infer_task(profile: dict[str, Any], target: str | None) -> tuple[str, str]:
    cols = profile.get("columns", {})
    rows = max(1, int(profile.get("row_count", 0)))
    fmt = detect_llm_format(list(cols))
    if fmt and not target:
        return "text_generation", f"columns look like instruction data ({fmt}) — fine-tune a language model"
    if not target:
        return "clustering", "no target column — nothing to predict, so look for structure (segments) instead"
    t = cols.get(target, {})
    unique = t.get("unique") or 0
    if t.get("type") in ("integer", "number") and unique > max(20, rows * 0.05):
        return "regression", f"target '{target}' is numeric with {unique} distinct values — predict a number"
    return "classification", f"target '{target}' has {unique} distinct values — predict a category"


def _imbalance(profile: dict[str, Any], target: str | None) -> tuple[float | None, str | None]:
    t = profile.get("columns", {}).get(target or "", {})
    top = t.get("top_values") or {}
    total = sum(top.values()) + int(t.get("other_count") or 0)
    if len(top) < 2 or not total:
        return None, None
    minority = min(top, key=top.get)
    return top[minority] / total, minority


def recommend(profile: dict[str, Any], *, target: str | None = None, task_type: str | None = None,
              frameworks: dict[str, Any] | None = None, gpus: list[str] | None = None) -> dict[str, Any]:
    cols = profile.get("columns", {})
    if target and target not in cols:
        raise ValueError(f"column '{target}' is not in the dataset")
    reasons: list[str] = []
    if task_type:
        if task_type not in TASKS:
            raise ValueError(f"unknown task type '{task_type}'; choose one of {sorted(TASKS)}")
        reasons.append(f"you chose {TASKS[task_type]['title'].lower()}")
    else:
        task_type, why = infer_task(profile, target)
        reasons.append(why)
    learning = learning_of(task_type)
    if learning == "supervised" and not target:
        raise ValueError(f"{task_type} is supervised: pick the target column you want to predict")
    s = _summary(profile, target)
    n = s["rows"]
    warnings: list[str] = []
    if n and n < 200 and learning != "generative":
        warnings.append(f"only {n} rows — expect noisy metrics; prefer simple models and cross-validated tuning")
    if s["high_cardinality"]:
        warnings.append(f"high-cardinality text columns {s['high_cardinality'][:5]} look like IDs — consider excluding them")
    if s["long_text"] and learning != "generative":
        warnings.append(f"free-text columns {s['long_text'][:5]} are one-hot encoded; meaning in the text is not used")

    def avail(name: str) -> bool:
        tpl = TEMPLATES[name]
        if not tpl.requires:
            return True
        if frameworks is not None:
            return bool(frameworks.get(tpl.requires))
        return tpl.available

    recs: list[dict[str, Any]] = []

    def add(name: str, score: int, why: list[str], params: dict[str, Any] | None = None, tune: bool = False):
        if task_type not in TEMPLATES[name].task_types:
            return
        tpl = TEMPLATES[name]
        recs.append({"template": name, "title": tpl.title, "framework": tpl.framework, "score": score,
                     "available": avail(name), "requires": tpl.requires, "reasons": why,
                     "params": {**tpl.default_params, **(params or {})},
                     "tuning": {"enabled": True, "method": "random", "trials": 20 if n < 50_000 else 10, "cv": 3}
                     if tune and tpl.tunable else {"enabled": False}})

    if learning == "supervised":
        share, minority = _imbalance(profile, target) if task_type == "classification" else (None, None)
        cw: dict[str, Any] = {}
        if share is not None and share < 0.2:
            cw = {"class_weight": "balanced"}
            reasons.append(f"classes are imbalanced (minority '{minority}' ≈ {share:.0%}) — class weighting is "
                           "suggested and F1/PR-AUC matter more than accuracy")
        boost = ["usually the most accurate on tabular data", "handles missing values natively"]
        if s["with_missing"]:
            boost.append(f"{len(s['with_missing'])} feature(s) have missing values")
        add("gradient_boosting", 92 if n >= 1000 else 80, boost, cw, tune=True)
        add("random_forest", 85, ["robust with little tuning", "gives feature importances"], cw, tune=True)
        if task_type == "classification":
            add("logistic_regression", 88 if n < 1000 else 74,
                ["fast, interpretable baseline — train it first to know what 'good' means"], cw, tune=True)
        else:
            add("ridge", 86 if n < 1000 else 72, ["fast, interpretable linear baseline"], tune=True)
            add("linear_regression", 60, ["simplest possible baseline"])
        if n >= 50_000:
            add("lightgbm", 90, ["very fast on large data"], tune=True)
            add("xgboost", 84, ["battle-tested at scale"], tune=True)
        add("extra_trees", 70, ["fast; lower variance on noisy data"], cw, tune=True)
        if n >= 5_000 and len(s["numeric"]) >= len(s["categorical"]):
            add("mlp", 66, ["enough rows for a neural network on mostly numeric features"], tune=True)
        if n <= 5_000 and s["features"] <= 20:
            add("knn", 55, ["small, low-dimensional data suits similarity-based models"], tune=True)
    elif task_type == "clustering":
        add("kmeans", 90, ["fast, explainable segments (centroids)", "auto-tune picks the number of clusters by silhouette"],
            tune=True)
        add("gaussian_mixture", 78, ["soft membership probabilities, elliptical clusters"], tune=True)
        add("birch", 82 if n >= 100_000 else 60,
            ["single pass, low memory for very large data" if n >= 100_000 else "hierarchical alternative"], tune=True)
    elif task_type == "anomaly_detection":
        cont: dict[str, Any] = {}
        share, label = _imbalance(profile, target) if target else (None, None)
        if share is not None and share < 0.5:
            cont = {"contamination": round(min(0.5, max(0.001, share)), 4)}
            reasons.append(f"known labels suggest ≈{share:.1%} anomalies ('{label}') — used as the contamination "
                           "estimate; labels are only used to evaluate")
        add("isolation_forest", 92, ["scales to millions of rows", "few assumptions about the data"], cont)
        add("local_outlier_factor", 80 if n <= 50_000 else 50, ["finds local, density-based outliers"], cont)
        if n <= 20_000:
            ocs = {"nu": cont["contamination"]} if cont else {}
            add("one_class_svm", 65, ["learns a boundary around normal behaviour on small, clean data"], ocs)
    elif task_type == "dimensionality_reduction":
        k = max(1, min(len(s["numeric"]) or 2, 10))
        add("pca", 90, ["fast, deterministic linear projection"], {"n_components": min(2, k)})
    elif task_type == "text_generation":
        has_gpu = bool(gpus)
        method = "qlora" if has_gpu and (frameworks or {}).get("bitsandbytes") else "lora"
        base = "Qwen/Qwen2.5-1.5B-Instruct" if has_gpu else "Qwen/Qwen2.5-0.5B-Instruct"
        why = [f"{'GPU detected' if has_gpu else 'no GPU detected'} — {method.upper()} on {base}",
               "train small adapters, merge them, serve with an OpenAI-compatible API"]
        epochs = 3 if n >= 1000 else 5
        add("llm_finetune", 90, why, {"base_model": base, "method": method, "epochs": epochs})
        if not has_gpu:
            warnings.append("no GPU on the execution environment: CPU fine-tuning only suits small models and a few "
                            "hundred examples; register a GPU agent for real workloads")
        if n < 100:
            warnings.append(f"only {n} examples — aim for at least a few hundred high-quality examples")
        if not detect_llm_format(list(cols)):
            warnings.append("expected columns prompt/completion, instruction/output, messages or text")

    recs.sort(key=lambda r: (r["available"], r["score"]), reverse=True)
    for i, r in enumerate(recs):
        r["rank"] = i + 1
    metric = {"classification": "f1" if any("imbalanced" in x for x in reasons) else "accuracy",
              "regression": "rmse", "clustering": "silhouette", "anomaly_detection": "anomaly_rate",
              "dimensionality_reduction": "explained_variance", "text_generation": "eval_loss"}[task_type]
    return {"task_type": task_type, "learning": learning, "target": target if learning != "generative" else None,
            "task": TASKS[task_type], "reasons": reasons, "warnings": warnings, "primary_metric": metric,
            "data": {k: (v if not isinstance(v, list) else len(v)) for k, v in s.items()},
            "recommendations": recs,
            "next_steps": ["Train the top 2–3 as a comparison (multi-candidate) and compare runs in the experiment",
                           "Evaluate the best on a held-out dataset with quality gates before deploying"]}
