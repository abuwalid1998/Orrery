"""Built-in example datasets for the Getting Started guide, tours and demos.

All samples work fully offline: four are classic real-world datasets bundled with scikit-learn and one is a
synthetic (but realistic) credit-risk table. Column names are normalised to snake_case so the serving
contract is friendly to call from any language.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Sample:
    key: str
    title: str
    description: str
    task_type: str
    target: str
    loader: Callable[[], pd.DataFrame]
    recommended_template: str
    suggested_gate: dict
    source: str


def _snake(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(name)).strip("_").lower()


def _sk(fn_name: str, target: str, labels: dict | None = None) -> Callable[[], pd.DataFrame]:
    def load() -> pd.DataFrame:
        from sklearn import datasets

        bunch = getattr(datasets, fn_name)(as_frame=True)
        df = bunch.frame.copy()
        df.columns = [_snake(c) for c in df.columns]
        df = df.rename(columns={"target": target})
        if labels is not None:
            df[target] = df[target].map(labels)
        return df

    return load


def credit_risk(n: int = 3000, seed: int = 7) -> pd.DataFrame:
    """Synthetic retail credit applications with a realistic default mechanism (same as `orrery demo`)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(19, 75, n),
        "income": np.round(rng.lognormal(10.3, 0.5, n), 2),
        "loan_amount": np.round(rng.lognormal(9.2, 0.7, n), 2),
        "tenure_months": rng.integers(0, 240, n),
        "transactions_30d": rng.poisson(18, n),
        "segment": rng.choice(["retail", "sme", "premium"], n, p=[0.6, 0.3, 0.1]),
    })
    logit = (-2.2 + 1.6 * (df.loan_amount / df.income) - 0.02 * (df.age - 40) - 0.004 * df.tenure_months
             - 0.03 * (df.transactions_30d - 18) + np.where(df.segment == "premium", -0.8, 0))
    df["default"] = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "yes", "no")
    return df


SAMPLES: dict[str, Sample] = {s.key: s for s in [
    Sample("breast-cancer", "Breast cancer diagnosis", "569 tumour biopsies described by 30 cell-nucleus measurements; "
           "predict malignant vs benign. A clean, well-separated first classification problem.", "classification",
           "diagnosis", _sk("load_breast_cancer", "diagnosis", {0: "malignant", 1: "benign"}), "gradient_boosting",
           {"metric": "roc_auc", "op": ">=", "threshold": 0.95}, "UCI ML / scikit-learn"),
    Sample("credit-risk", "Credit default risk", "3,000 synthetic retail credit applications (age, income, loan amount, "
           "tenure, activity, segment); predict default. Imbalanced, like real credit data.", "classification",
           "default", credit_risk, "gradient_boosting", {"metric": "roc_auc", "op": ">=", "threshold": 0.65},
           "Orrery (synthetic)"),
    Sample("iris", "Iris species", "150 flowers, 4 measurements, 3 species. The 'hello world' of machine learning.",
           "classification", "species", _sk("load_iris", "species", {0: "setosa", 1: "versicolor", 2: "virginica"}),
           "logistic_regression", {"metric": "accuracy", "op": ">=", "threshold": 0.9}, "Fisher 1936 / scikit-learn"),
    Sample("wine", "Wine cultivar", "178 wines, 13 chemical measurements, 3 cultivars.", "classification", "cultivar",
           _sk("load_wine", "cultivar", {0: "cultivar_a", 1: "cultivar_b", 2: "cultivar_c"}), "random_forest",
           {"metric": "accuracy", "op": ">=", "threshold": 0.9}, "UCI ML / scikit-learn"),
    Sample("diabetes", "Diabetes progression", "442 patients, 10 baseline variables; predict disease progression one "
           "year later. A first regression problem.", "regression", "progression",
           _sk("load_diabetes", "progression"), "ridge", {"metric": "r2", "op": ">=", "threshold": 0.3},
           "Efron et al. 2004 / scikit-learn"),
]}


def catalog() -> list[dict]:
    out = []
    for s in SAMPLES.values():
        df = s.loader()
        out.append({"key": s.key, "title": s.title, "description": s.description, "task_type": s.task_type,
                    "target": s.target, "rows": len(df), "columns": len(df.columns) - 1, "source": s.source,
                    "recommended_template": s.recommended_template, "suggested_gate": s.suggested_gate,
                    "example": {k: (v.item() if hasattr(v, "item") else v)
                                for k, v in df.drop(columns=[s.target]).iloc[0].items()}})
    return out
