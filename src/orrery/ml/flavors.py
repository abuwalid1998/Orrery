"""Runtime adapters ("flavors") that load an Orrery Model Package and predict.

IMPORTANT (spec §7.1): pickle/joblib artifacts can execute code on load. Flavors are
only ever invoked inside isolated execution-plane processes (training workers,
evaluation workers, serving runtimes) — never inside the control plane.
"""

from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .package import read_manifest


class Predictor(ABC):
    def __init__(self, model_dir: Path, manifest: dict[str, Any]):
        self.model_dir = Path(model_dir)
        self.manifest = manifest
        self.task_type = manifest.get("task_type", "classification")
        self.classes = manifest.get("classes")
        self.feature_columns = [f["name"] for f in manifest.get("signature", {}).get("inputs", [])]

    def frame(self, records: list[dict[str, Any]]) -> pd.DataFrame:
        df = pd.DataFrame.from_records(records)
        for c in self.feature_columns:
            if c not in df.columns:
                df[c] = np.nan
        return df[self.feature_columns] if self.feature_columns else df

    @abstractmethod
    def predict_raw(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]: ...

    def predict(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        df = self.frame(records)
        pred, proba = self.predict_raw(df)
        out = []
        for i in range(len(df)):
            p = pred[i]
            p = p.item() if hasattr(p, "item") else p
            row: dict[str, Any] = {"prediction": p}
            if proba is not None and self.classes:
                row["probabilities"] = {str(c): round(float(proba[i][j]), 6) for j, c in enumerate(self.classes)}
                row["score"] = round(float(np.max(proba[i])), 6)
            out.append(row)
        return out


class SklearnPredictor(Predictor):
    """scikit-learn, and any sklearn-API estimator (XGBoost/LightGBM sklearn wrappers)."""

    def __init__(self, model_dir, manifest):
        super().__init__(model_dir, manifest)
        import joblib

        self.model = joblib.load(self.model_dir / manifest.get("model_file", "model.joblib"))
        if self.classes is None and hasattr(self.model, "classes_"):
            self.classes = [c.item() if hasattr(c, "item") else c for c in self.model.classes_]

    def predict(self, records):
        """Supervised models use the shared path; unsupervised tasks return task-specific outputs."""
        if self.task_type in ("classification", "regression"):
            return super().predict(records)
        df = self.frame(records)
        if self.task_type == "clustering":
            labels = np.asarray(self.model.predict(df))
            proba = None
            final = self.model[-1] if hasattr(self.model, "steps") else self.model
            if hasattr(final, "predict_proba"):
                proba = np.asarray(self.model.predict_proba(df))
            out = []
            for i, c in enumerate(labels):
                row = {"cluster": int(c), "prediction": int(c)}
                if proba is not None:
                    row["probability"] = round(float(proba[i].max()), 6)
                out.append(row)
            return out
        if self.task_type == "anomaly_detection":
            flags = np.asarray(self.model.predict(df)) == -1
            score = -np.asarray(self.model.decision_function(df), dtype=float)
            return [{"prediction": "anomaly" if f else "normal", "is_anomaly": bool(f), "anomaly_score": round(float(s), 6)}
                    for f, s in zip(flags, score, strict=True)]
        if self.task_type == "dimensionality_reduction":
            z = np.asarray(self.model.transform(df))
            return [{"components": [round(float(v), 6) for v in row]} for row in z]
        return super().predict(records)

    def predict_raw(self, df):
        pred = np.asarray(self.model.predict(df))
        proba = None
        if self.task_type == "classification" and hasattr(self.model, "predict_proba"):
            try:
                proba = np.asarray(self.model.predict_proba(df))
            except Exception:  # noqa: BLE001
                proba = None
        return pred, proba


class OnnxPredictor(Predictor):
    def __init__(self, model_dir, manifest):
        super().__init__(model_dir, manifest)
        import onnxruntime as ort  # optional

        self.sess = ort.InferenceSession(str(self.model_dir / manifest.get("model_file", "model.onnx")))

    def predict_raw(self, df):
        name = self.sess.get_inputs()[0].name
        outs = self.sess.run(None, {name: df.to_numpy(dtype=np.float32)})
        pred = np.asarray(outs[0]).reshape(len(df), -1)
        pred = pred[:, 0] if pred.shape[1] == 1 else pred.argmax(axis=1)
        proba = None
        if len(outs) > 1:
            p = outs[1]
            proba = np.asarray([[d[k] for k in sorted(d)] for d in p]) if isinstance(p, list) else np.asarray(p)
        return pred, proba


class TorchPredictor(Predictor):
    """TorchScript model (``model.pt``) consuming a float32 feature matrix."""

    def __init__(self, model_dir, manifest):
        super().__init__(model_dir, manifest)
        import torch  # optional

        self.torch = torch
        self.model = torch.jit.load(str(self.model_dir / manifest.get("model_file", "model.pt")))
        self.model.eval()
        self.norm = manifest.get("normalization")

    def predict_raw(self, df):
        x = df.to_numpy(dtype=np.float32)
        if self.norm:
            x = (x - np.asarray(self.norm["mean"], dtype=np.float32)) / np.asarray(self.norm["std"], dtype=np.float32)
        with self.torch.no_grad():
            out = self.model(self.torch.from_numpy(np.nan_to_num(x))).numpy()
        if self.task_type == "classification":
            e = np.exp(out - out.max(axis=1, keepdims=True))
            proba = e / e.sum(axis=1, keepdims=True)
            classes = np.asarray(self.classes)
            return classes[proba.argmax(axis=1)], proba
        return out.reshape(-1), None


class PythonFunctionPredictor(Predictor):
    """Custom code: ``predict.py`` exposing ``load(model_dir)`` and ``predict(model, df) -> list|array``."""

    def __init__(self, model_dir, manifest):
        super().__init__(model_dir, manifest)
        spec = importlib.util.spec_from_file_location("orrery_user_predict", self.model_dir / manifest.get("entrypoint", "predict.py"))
        mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        self.mod = mod
        self.model = mod.load(str(self.model_dir)) if hasattr(mod, "load") else None

    def predict_raw(self, df):
        res = self.mod.predict(self.model, df)
        if isinstance(res, tuple):
            return np.asarray(res[0]), (np.asarray(res[1]) if res[1] is not None else None)
        return np.asarray(res), None


FLAVORS: dict[str, type[Predictor]] = {
    "sklearn": SklearnPredictor,
    "xgboost": SklearnPredictor,
    "lightgbm": SklearnPredictor,
    "onnx": OnnxPredictor,
    "pytorch": TorchPredictor,
    "python_function": PythonFunctionPredictor,
}


def load_predictor(model_dir: str | Path) -> Predictor:
    manifest = read_manifest(Path(model_dir))
    flavor = manifest.get("flavor", "sklearn")
    if flavor == "transformers":  # imported lazily: torch/transformers are optional
        from .llm import TransformersPredictor

        return TransformersPredictor(Path(model_dir), manifest)  # type: ignore[return-value]
    if flavor not in FLAVORS:
        raise ValueError(f"no runtime adapter for flavor '{flavor}'")
    return FLAVORS[flavor](Path(model_dir), manifest)
