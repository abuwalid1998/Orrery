"""Algorithm catalog: learning types, task types, typed hyperparameters and guidance.

Every template declares:
* ``learning``      supervised | unsupervised | generative
* ``task_types``    classification, regression, clustering, anomaly_detection, dimensionality_reduction,
                    text_generation
* ``params``        a typed schema (int / float / choice / bool / str) with defaults, ranges, descriptions and a
                    search space for automatic tuning — the console renders it as a form, the API validates it.
* guidance          when to use it, strengths and caveats.

Frameworks are adapters: optional ones are listed but marked unavailable until the agent has them installed.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

TASKS: dict[str, dict[str, str]] = {
    "classification": {"learning": "supervised", "title": "Predict a category",
                       "description": "Learn from labelled examples to predict a class (e.g. default yes/no, churn, fraud)."},
    "regression": {"learning": "supervised", "title": "Predict a number",
                   "description": "Learn from labelled examples to predict a quantity (e.g. price, demand, risk score)."},
    "clustering": {"learning": "unsupervised", "title": "Find groups / segments",
                   "description": "Group similar records without labels (e.g. customer segmentation)."},
    "anomaly_detection": {"learning": "unsupervised", "title": "Detect anomalies / outliers",
                          "description": "Flag unusual records without labels (e.g. suspicious transactions). Known "
                                         "labels, if any, are used only to evaluate."},
    "dimensionality_reduction": {"learning": "unsupervised", "title": "Compress features",
                                 "description": "Project many features onto a few components (visualisation, "
                                                "denoising, embeddings)."},
    "text_generation": {"learning": "generative", "title": "Generate text (LLM fine-tuning)",
                        "description": "Fine-tune a large language model on prompt/response examples."},
}
LEARNING_TYPES = {"supervised": "Learns a mapping from inputs to a known target column (labels required).",
                  "unsupervised": "Finds structure in the data on its own — no target column needed.",
                  "generative": "Learns to produce new content (text) from examples."}


def learning_of(task_type: str) -> str:
    return TASKS.get(task_type, {}).get("learning", "supervised")


def P(name: str, type: str, default: Any, *, min: float | None = None, max: float | None = None,  # noqa: A002
      choices: list | None = None, log: bool = False, desc: str = "", tune: Any = None, nullable: bool = False,
      advanced: bool = False) -> dict[str, Any]:
    """A typed hyperparameter. ``tune`` is the search space used by automatic tuning (list or [lo, hi])."""
    return {k: v for k, v in {"name": name, "type": type, "default": default, "min": min, "max": max,
                              "choices": choices, "log": log, "description": desc, "tune": tune,
                              "nullable": nullable, "advanced": advanced}.items()
            if (v is not None and v is not False and v != "") or k in ("name", "type", "default")}


@dataclass
class Template:
    name: str
    title: str
    framework: str
    task_types: list[str]
    description: str
    params: list[dict[str, Any]] = field(default_factory=list)
    when_to_use: str = ""
    strengths: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    factory: Callable[[str, dict[str, Any], int], Any] | None = None
    requires: str | None = None  # python module required on the agent
    tunable: bool = True

    @property
    def learning(self) -> str:
        return learning_of(self.task_types[0])

    @property
    def available(self) -> bool:
        return self.requires is None or importlib.util.find_spec(self.requires) is not None

    @property
    def default_params(self) -> dict[str, Any]:
        return {p["name"]: p["default"] for p in self.params}


def _sk(cls_path_cls: str, cls_path_reg: str | None = None, seeded: bool = True, fixed: dict | None = None):
    def factory(task: str, params: dict[str, Any], seed: int):
        import importlib

        path = cls_path_reg if task == "regression" and cls_path_reg else cls_path_cls
        mod, cls = path.rsplit(".", 1)
        klass = getattr(importlib.import_module(mod), cls)
        p = {**(fixed or {}), **params}
        if seeded and "random_state" in klass().get_params():
            p.setdefault("random_state", seed)
        return klass(**p)

    return factory


TEMPLATES: dict[str, Template] = {}


def _add(t: Template) -> None:
    TEMPLATES[t.name] = t


CLASS_WEIGHT = P("class_weight", "choice", None, choices=[None, "balanced"], nullable=True,
                 desc="'balanced' re-weights classes inversely to their frequency — use for imbalanced targets.",
                 tune=[None, "balanced"])

# ------------------------------------------------------------------------------------------- supervised
_add(Template(
    "logistic_regression", "Logistic regression", "sklearn", ["classification"],
    "Linear model of class log-odds. Fast, stable, highly interpretable (coefficients).",
    [P("C", "float", 1.0, min=1e-4, max=1e4, log=True, tune=[0.001, 100.0],
       desc="Inverse regularisation strength — smaller means simpler model."),
     P("penalty", "choice", "l2", choices=["l2", "l1", "elasticnet", None], nullable=True, desc="Regularisation type."),
     P("solver", "choice", "lbfgs", choices=["lbfgs", "liblinear", "saga"], advanced=True,
       desc="Optimiser. Use 'saga' for l1/elasticnet; 'liblinear' for small data."),
     P("l1_ratio", "float", None, min=0, max=1, nullable=True, advanced=True, desc="Elastic-net mixing (only with elasticnet)."),
     CLASS_WEIGHT, P("max_iter", "int", 1000, min=100, max=100000, advanced=True, desc="Maximum optimiser iterations.")],
    when_to_use="First baseline; regulated settings where explanations matter; many sparse/one-hot features.",
    strengths=["Interpretable coefficients", "Calibrated probabilities", "Trains in seconds"],
    caveats=["Misses non-linear interactions unless you engineer them"],
    factory=_sk("sklearn.linear_model.LogisticRegression")))
_add(Template(
    "random_forest", "Random forest", "sklearn", ["classification", "regression"],
    "Averaged ensemble of decorrelated decision trees.",
    [P("n_estimators", "int", 200, min=10, max=2000, tune=[100, 600], desc="Number of trees."),
     P("max_depth", "int", None, min=1, max=100, nullable=True, tune=[None, 6, 12, 24], desc="Maximum tree depth (empty = unlimited)."),
     P("min_samples_leaf", "int", 1, min=1, max=200, tune=[1, 20], desc="Minimum samples per leaf — larger smooths the model."),
     P("max_features", "choice", "sqrt", choices=["sqrt", "log2", None], nullable=True, tune=["sqrt", "log2", None],
       desc="Features considered at each split."),
     CLASS_WEIGHT, P("n_jobs", "int", -1, advanced=True, desc="CPU cores (-1 = all).")],
    when_to_use="Robust default for tabular data with mixed feature types and little tuning time.",
    strengths=["Hard to overfit badly", "Handles non-linearity", "Feature importances"],
    caveats=["Large models on disk", "Probabilities less calibrated than logistic regression"],
    factory=_sk("sklearn.ensemble.RandomForestClassifier", "sklearn.ensemble.RandomForestRegressor")))
_add(Template(
    "gradient_boosting", "Gradient boosting (histogram)", "sklearn", ["classification", "regression"],
    "Sequential boosted trees (LightGBM-style histograms). Usually the most accurate choice for tabular data.",
    [P("learning_rate", "float", 0.1, min=0.001, max=1.0, log=True, tune=[0.02, 0.3], desc="Shrinkage per tree."),
     P("max_iter", "int", 200, min=10, max=5000, tune=[100, 800], desc="Boosting iterations (trees)."),
     P("max_leaf_nodes", "int", 31, min=2, max=512, tune=[15, 127], desc="Leaves per tree — model complexity."),
     P("min_samples_leaf", "int", 20, min=1, max=500, tune=[5, 100], desc="Minimum samples per leaf."),
     P("l2_regularization", "float", 0.0, min=0, max=100, tune=[0.0, 10.0], desc="L2 penalty on leaf values."),
     P("early_stopping", "choice", "auto", choices=["auto", True, False], advanced=True, desc="Stop when validation stops improving."),
     CLASS_WEIGHT],
    when_to_use="Best accuracy on most tabular problems; handles missing values natively.",
    strengths=["State-of-the-art on tabular data", "Native missing-value handling", "Fast on large data"],
    caveats=["More hyperparameters to tune", "Less interpretable than linear models"],
    factory=_sk("sklearn.ensemble.HistGradientBoostingClassifier", "sklearn.ensemble.HistGradientBoostingRegressor")))
_add(Template(
    "extra_trees", "Extra trees", "sklearn", ["classification", "regression"],
    "Extremely randomised trees — like random forest with random split thresholds.",
    [P("n_estimators", "int", 200, min=10, max=2000, tune=[100, 600], desc="Number of trees."),
     P("max_depth", "int", None, min=1, max=100, nullable=True, tune=[None, 8, 16], desc="Maximum depth."),
     P("min_samples_leaf", "int", 1, min=1, max=200, tune=[1, 10], desc="Minimum samples per leaf."),
     CLASS_WEIGHT, P("n_jobs", "int", -1, advanced=True, desc="CPU cores (-1 = all).")],
    when_to_use="Noisy data where random forest overfits; very fast training.",
    strengths=["Lower variance", "Very fast"], caveats=["Slightly more bias than random forest"],
    factory=_sk("sklearn.ensemble.ExtraTreesClassifier", "sklearn.ensemble.ExtraTreesRegressor")))
_add(Template(
    "mlp", "Neural network (MLP)", "sklearn", ["classification", "regression"],
    "Feed-forward neural network with early stopping.",
    [P("hidden_layer_sizes", "str", "64,32", desc="Comma-separated layer widths, e.g. '128,64'.", tune=["64", "64,32", "128,64"]),
     P("alpha", "float", 0.0001, min=1e-6, max=1.0, log=True, tune=[1e-5, 1e-2], desc="L2 regularisation."),
     P("learning_rate_init", "float", 0.001, min=1e-5, max=0.1, log=True, tune=[1e-4, 1e-2], desc="Initial learning rate."),
     P("max_iter", "int", 300, min=20, max=5000, desc="Maximum epochs."),
     P("early_stopping", "bool", True, desc="Hold out 10% to stop when validation stops improving.")],
    when_to_use="Large datasets with complex non-linear interactions; scaled numeric features.",
    strengths=["Flexible function approximator"], caveats=["Needs more data and tuning", "Less interpretable"],
    factory=_sk("sklearn.neural_network.MLPClassifier", "sklearn.neural_network.MLPRegressor")))
_add(Template(
    "linear_regression", "Linear regression", "sklearn", ["regression"],
    "Ordinary least squares.", [P("fit_intercept", "bool", True, desc="Learn an intercept term.")],
    when_to_use="Baseline for numeric targets with roughly linear relationships.",
    strengths=["Fully interpretable"], caveats=["Sensitive to outliers and collinearity"],
    factory=_sk("sklearn.linear_model.LinearRegression", "sklearn.linear_model.LinearRegression", seeded=False),
    tunable=False))
_add(Template(
    "ridge", "Ridge regression", "sklearn", ["regression"], "L2-regularised linear regression.",
    [P("alpha", "float", 1.0, min=1e-4, max=1e4, log=True, tune=[0.01, 100.0], desc="Regularisation strength.")],
    when_to_use="Linear relationships with many correlated features.", strengths=["Stable with collinearity"],
    caveats=["Linear only"], factory=_sk("sklearn.linear_model.Ridge", "sklearn.linear_model.Ridge")))
_add(Template(
    "knn", "k-nearest neighbours", "sklearn", ["classification", "regression"], "Predicts from the k most similar rows.",
    [P("n_neighbors", "int", 7, min=1, max=200, tune=[3, 31], desc="Number of neighbours."),
     P("weights", "choice", "uniform", choices=["uniform", "distance"], tune=["uniform", "distance"], desc="Neighbour weighting.")],
    when_to_use="Small, low-dimensional datasets; quick similarity-based baseline.",
    strengths=["No training phase"], caveats=["Slow predictions on large data", "Suffers in high dimensions"],
    factory=_sk("sklearn.neighbors.KNeighborsClassifier", "sklearn.neighbors.KNeighborsRegressor", seeded=False)))
_add(Template(
    "xgboost", "XGBoost", "xgboost", ["classification", "regression"], "Gradient-boosted trees (XGBoost adapter).",
    [P("n_estimators", "int", 300, min=10, max=5000, tune=[100, 800], desc="Boosting rounds."),
     P("max_depth", "int", 6, min=1, max=20, tune=[3, 10], desc="Tree depth."),
     P("learning_rate", "float", 0.1, min=0.001, max=1, log=True, tune=[0.02, 0.3], desc="Shrinkage."),
     P("subsample", "float", 1.0, min=0.1, max=1, tune=[0.6, 1.0], desc="Row sampling per tree."),
     P("colsample_bytree", "float", 1.0, min=0.1, max=1, tune=[0.6, 1.0], desc="Feature sampling per tree.")],
    when_to_use="Teams standardised on XGBoost; very large tabular data.", strengths=["Battle-tested"],
    caveats=["Requires the xgboost extra on the agent"],
    factory=_sk("xgboost.XGBClassifier", "xgboost.XGBRegressor"), requires="xgboost"))
_add(Template(
    "lightgbm", "LightGBM", "lightgbm", ["classification", "regression"], "Gradient boosting (LightGBM adapter).",
    [P("n_estimators", "int", 300, min=10, max=5000, tune=[100, 800], desc="Boosting rounds."),
     P("learning_rate", "float", 0.05, min=0.001, max=1, log=True, tune=[0.02, 0.2], desc="Shrinkage."),
     P("num_leaves", "int", 31, min=2, max=1024, tune=[15, 127], desc="Leaves per tree."),
     P("verbose", "int", -1, advanced=True, desc="Logging verbosity.")],
    when_to_use="Large datasets, fast training.", strengths=["Fast", "Memory efficient"],
    caveats=["Requires the lightgbm extra on the agent"],
    factory=_sk("lightgbm.LGBMClassifier", "lightgbm.LGBMRegressor"), requires="lightgbm"))
_add(Template(
    "pytorch_mlp", "PyTorch neural network", "pytorch", ["classification", "regression"],
    "Feed-forward network in PyTorch, exported to TorchScript.",
    [P("hidden", "str", "64,32", desc="Comma-separated layer widths."),
     P("epochs", "int", 30, min=1, max=1000, desc="Training epochs."),
     P("lr", "float", 0.001, min=1e-5, max=0.1, log=True, desc="Learning rate."),
     P("batch_size", "int", 64, min=8, max=4096, desc="Mini-batch size.")],
    when_to_use="When you need a PyTorch artifact or GPU training.", caveats=["Requires torch on the agent"],
    requires="torch", tunable=False))

# ------------------------------------------------------------------------------------------- unsupervised
_add(Template(
    "kmeans", "k-means", "sklearn", ["clustering"], "Partitions rows into k spherical clusters around centroids.",
    [P("n_clusters", "int", 5, min=2, max=100, tune=[2, 12], desc="Number of clusters (auto-tune picks it by silhouette)."),
     P("init", "choice", "k-means++", choices=["k-means++", "random"], advanced=True, desc="Centroid initialisation."),
     P("n_init", "int", 10, min=1, max=100, advanced=True, desc="Restarts; best is kept."),
     P("max_iter", "int", 300, min=10, max=10000, advanced=True, desc="Maximum iterations.")],
    when_to_use="Customer/product segmentation with numeric features and roughly equal-sized groups.",
    strengths=["Fast and scalable", "Easy to explain (centroids)"],
    caveats=["You choose k (or let auto-tune)", "Assumes spherical clusters"],
    factory=_sk("sklearn.cluster.KMeans")))
_add(Template(
    "gaussian_mixture", "Gaussian mixture", "sklearn", ["clustering"],
    "Probabilistic clusters with elliptical shapes and soft membership probabilities.",
    [P("n_components", "int", 5, min=1, max=100, tune=[2, 12], desc="Number of clusters."),
     P("covariance_type", "choice", "full", choices=["full", "tied", "diag", "spherical"], desc="Cluster shape flexibility.")],
    when_to_use="Overlapping or elongated clusters; when you need membership probabilities.",
    strengths=["Soft assignments", "Flexible shapes"], caveats=["Slower than k-means", "Can overfit with 'full'"],
    factory=_sk("sklearn.mixture.GaussianMixture")))
_add(Template(
    "birch", "BIRCH", "sklearn", ["clustering"], "Memory-efficient hierarchical clustering for large datasets.",
    [P("n_clusters", "int", 5, min=2, max=100, tune=[2, 12], desc="Final number of clusters."),
     P("threshold", "float", 0.5, min=0.01, max=10, desc="Sub-cluster radius.")],
    when_to_use="Very large datasets where k-means is slow.", strengths=["Single pass", "Low memory"],
    caveats=["Sensitive to threshold"], factory=_sk("sklearn.cluster.Birch", seeded=False)))
_add(Template(
    "isolation_forest", "Isolation forest", "sklearn", ["anomaly_detection"],
    "Isolates anomalies with random splits — anomalies need fewer splits.",
    [P("n_estimators", "int", 200, min=10, max=2000, desc="Number of trees."),
     P("contamination", "float", 0.02, min=0.0001, max=0.5, desc="Expected share of anomalies (sets the alert threshold)."),
     P("max_samples", "choice", "auto", choices=["auto", 256, 1024, 4096], advanced=True, desc="Rows sampled per tree.")],
    when_to_use="Fraud / suspicious-activity screening on mixed tabular features; scales to millions of rows.",
    strengths=["Scales well", "Few assumptions"], caveats=["Contamination must be estimated"],
    factory=_sk("sklearn.ensemble.IsolationForest"), tunable=False))
_add(Template(
    "local_outlier_factor", "Local outlier factor", "sklearn", ["anomaly_detection"],
    "Flags points much less dense than their neighbours (novelty mode, so it can score new data).",
    [P("n_neighbors", "int", 20, min=2, max=500, desc="Neighbourhood size."),
     P("contamination", "float", 0.02, min=0.0001, max=0.5, desc="Expected share of anomalies.")],
    when_to_use="Local anomalies in small/medium datasets with varying density.", strengths=["Detects local outliers"],
    caveats=["Slower on large data"], factory=_sk("sklearn.neighbors.LocalOutlierFactor", seeded=False,
                                                  fixed={"novelty": True}), tunable=False))
_add(Template(
    "one_class_svm", "One-class SVM", "sklearn", ["anomaly_detection"], "Learns a boundary around normal data.",
    [P("nu", "float", 0.05, min=0.001, max=0.5, desc="Upper bound on the share of anomalies."),
     P("kernel", "choice", "rbf", choices=["rbf", "linear", "poly", "sigmoid"], desc="Kernel."),
     P("gamma", "choice", "scale", choices=["scale", "auto"], desc="Kernel coefficient.")],
    when_to_use="Small, clean numeric datasets of mostly normal behaviour.", strengths=["Flexible boundary"],
    caveats=["Does not scale beyond ~100k rows"], factory=_sk("sklearn.svm.OneClassSVM", seeded=False), tunable=False))
_add(Template(
    "pca", "Principal component analysis", "sklearn", ["dimensionality_reduction"],
    "Linear projection onto the directions of greatest variance.",
    [P("n_components", "int", 2, min=1, max=1000, desc="Number of components to keep."),
     P("whiten", "bool", False, desc="Scale components to unit variance.")],
    when_to_use="Visualising high-dimensional data, compressing correlated features, denoising.",
    strengths=["Fast", "Deterministic"], caveats=["Linear only"], factory=_sk("sklearn.decomposition.PCA"),
    tunable=False))

# ------------------------------------------------------------------------------------------- generative
_add(Template(
    "llm_finetune", "LLM fine-tuning (LoRA / QLoRA)", "transformers", ["text_generation"],
    "Parameter-efficient fine-tuning of a Hugging Face causal language model on prompt/response examples.",
    [P("base_model", "str", "Qwen/Qwen2.5-0.5B-Instruct",
       desc="Hugging Face model id (downloaded by the agent) or a local directory on the agent."),
     P("method", "choice", "lora", choices=["lora", "qlora", "full"],
       desc="lora: train small adapters · qlora: 4-bit base + adapters (NVIDIA GPU) · full: all weights (needs most memory)."),
     P("epochs", "int", 3, min=1, max=100, desc="Passes over the training data."),
     P("learning_rate", "float", 0.0002, min=1e-6, max=0.01, log=True, desc="Optimiser step size."),
     P("batch_size", "int", 4, min=1, max=512, desc="Examples per step (per device)."),
     P("gradient_accumulation", "int", 1, min=1, max=256, desc="Steps to accumulate before an update."),
     P("max_seq_len", "int", 512, min=32, max=32768, desc="Maximum tokens per example."),
     P("lora_r", "int", 16, min=1, max=512, desc="Adapter rank — capacity of the adapters."),
     P("lora_alpha", "int", 32, min=1, max=1024, desc="Adapter scaling."),
     P("lora_dropout", "float", 0.05, min=0, max=0.5, desc="Adapter dropout."),
     P("target_modules", "str", "auto", advanced=True, desc="Comma-separated module names, or 'auto'/'all-linear'."),
     P("train_on_completion_only", "bool", True, desc="Compute loss only on the response, not the prompt."),
     P("merge_adapter", "bool", True, desc="Merge adapters into the base weights for simpler serving."),
     P("max_new_tokens", "int", 256, min=1, max=8192, desc="Default generation length when serving."),
     P("system_prompt", "str", "", advanced=True, desc="Optional system prompt baked into the chat template.")],
    when_to_use="Teach a model your domain's tone, format or task from a few hundred to many thousand examples.",
    strengths=["Small adapters, cheap to train", "Serves with an OpenAI-compatible API"],
    caveats=["Needs torch + transformers + peft on the agent", "A GPU is strongly recommended beyond toy sizes",
             "Fine-tuning teaches behaviour, not new facts — use retrieval for knowledge"],
    requires="peft", tunable=False))

_add(Template(
    "custom", "Your own code", "custom", ["classification", "regression", "clustering", "anomaly_detection"],
    "Upload train.py defining train(ctx) that returns a fitted estimator (any sklearn-compatible object).", [],
    when_to_use="Algorithms not in the catalog, custom feature logic, or proprietary code.", tunable=False))


def coerce_params(template: Template, params: dict[str, Any]) -> dict[str, Any]:
    """Validate/coerce user parameters against the template schema (unknown keys pass through for experts)."""
    schema = {p["name"]: p for p in template.params}
    out: dict[str, Any] = {}
    for k, v in (params or {}).items():
        p = schema.get(k)
        if p is None:
            out[k] = v
            continue
        if v in (None, "") and p.get("nullable"):
            out[k] = None
            continue
        t = p["type"]
        try:
            if t == "int":
                v = int(v)
            elif t == "float":
                v = float(v)
            elif t == "bool":
                v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")
            elif t == "str":
                v = str(v)
        except (TypeError, ValueError) as e:
            raise ValueError(f"parameter '{k}' must be {t}, got {v!r}") from e
        if t in ("int", "float"):
            if p.get("min") is not None and v < p["min"]:
                raise ValueError(f"parameter '{k}'={v} is below the minimum {p['min']}")
            if p.get("max") is not None and v > p["max"]:
                raise ValueError(f"parameter '{k}'={v} is above the maximum {p['max']}")
        if t == "choice" and p.get("choices") is not None and v not in p["choices"]:
            raise ValueError(f"parameter '{k}' must be one of {p['choices']}, got {v!r}")
        out[k] = v
    return out


def catalog() -> list[dict[str, Any]]:
    importlib.invalidate_caches()  # notice libraries installed while the server runs
    return [{"name": t.name, "title": t.title, "framework": t.framework, "task_types": t.task_types,
             "learning": t.learning, "description": t.description, "params": t.params,
             "default_params": t.default_params, "when_to_use": t.when_to_use, "strengths": t.strengths,
             "caveats": t.caveats, "tunable": t.tunable, "available": t.available, "requires": t.requires}
            for t in TEMPLATES.values()]
