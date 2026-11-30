"""Built-in training templates. Frameworks are adapters; optional ones register only when installed."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Template:
    name: str
    framework: str
    task_types: list[str]
    description: str
    default_params: dict[str, Any] = field(default_factory=dict)
    factory: Callable[[str, dict[str, Any], int], Any] | None = None
    available: bool = True


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def _sk(cls_path_cls: str, cls_path_reg: str | None = None, seeded: bool = True):
    def factory(task: str, params: dict[str, Any], seed: int):
        import importlib

        path = cls_path_cls if task == "classification" or not cls_path_reg else cls_path_reg
        mod, cls = path.rsplit(".", 1)
        klass = getattr(importlib.import_module(mod), cls)
        p = dict(params)
        if seeded and "random_state" in klass().get_params():
            p.setdefault("random_state", seed)
        return klass(**p)

    return factory


TEMPLATES: dict[str, Template] = {}


def _add(t: Template) -> None:
    TEMPLATES[t.name] = t


_add(Template("logistic_regression", "sklearn", ["classification"], "Regularised logistic regression (linear baseline).",
              {"C": 1.0, "max_iter": 1000}, _sk("sklearn.linear_model.LogisticRegression")))
_add(Template("random_forest", "sklearn", ["classification", "regression"], "Random forest ensemble of decision trees.",
              {"n_estimators": 200, "max_depth": None, "n_jobs": -1},
              _sk("sklearn.ensemble.RandomForestClassifier", "sklearn.ensemble.RandomForestRegressor")))
_add(Template("gradient_boosting", "sklearn", ["classification", "regression"], "Histogram gradient boosting (fast, handles NaN).",
              {"max_iter": 200, "learning_rate": 0.1},
              _sk("sklearn.ensemble.HistGradientBoostingClassifier", "sklearn.ensemble.HistGradientBoostingRegressor")))
_add(Template("extra_trees", "sklearn", ["classification", "regression"], "Extremely randomised trees.",
              {"n_estimators": 200, "n_jobs": -1},
              _sk("sklearn.ensemble.ExtraTreesClassifier", "sklearn.ensemble.ExtraTreesRegressor")))
_add(Template("mlp", "sklearn", ["classification", "regression"], "Multi-layer perceptron (sklearn neural network).",
              {"hidden_layer_sizes": [64, 32], "max_iter": 300, "early_stopping": True},
              _sk("sklearn.neural_network.MLPClassifier", "sklearn.neural_network.MLPRegressor")))
_add(Template("linear_regression", "sklearn", ["regression"], "Ordinary least squares.", {},
              _sk("sklearn.linear_model.LinearRegression", "sklearn.linear_model.LinearRegression", seeded=False)))
_add(Template("ridge", "sklearn", ["regression"], "L2-regularised linear regression.", {"alpha": 1.0},
              _sk("sklearn.linear_model.Ridge", "sklearn.linear_model.Ridge")))
_add(Template("knn", "sklearn", ["classification", "regression"], "k-nearest neighbours.", {"n_neighbors": 7},
              _sk("sklearn.neighbors.KNeighborsClassifier", "sklearn.neighbors.KNeighborsRegressor", seeded=False)))
_add(Template("xgboost", "xgboost", ["classification", "regression"], "XGBoost gradient-boosted trees (adapter).",
              {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.1},
              _sk("xgboost.XGBClassifier", "xgboost.XGBRegressor"), available=_has("xgboost")))
_add(Template("lightgbm", "lightgbm", ["classification", "regression"], "LightGBM gradient boosting (adapter).",
              {"n_estimators": 300, "learning_rate": 0.05, "verbose": -1},
              _sk("lightgbm.LGBMClassifier", "lightgbm.LGBMRegressor"), available=_has("lightgbm")))
_add(Template("pytorch_mlp", "pytorch", ["classification", "regression"], "PyTorch feed-forward network exported to TorchScript.",
              {"hidden": [64, 32], "epochs": 30, "lr": 0.001, "batch_size": 64}, None, available=_has("torch")))
_add(Template("custom", "custom", ["classification", "regression", "other"],
              "Your own train.py: define train(ctx) and return a fitted estimator.", {}, None))


def catalog() -> list[dict[str, Any]]:
    return [
        {"name": t.name, "framework": t.framework, "task_types": t.task_types, "description": t.description,
         "default_params": t.default_params, "available": t.available}
        for t in TEMPLATES.values()
    ]
