"""The Orrery Model Package (OMP) — a portable, self-describing model artifact.

Layout (packed as ``model.tar.gz``; its SHA-256 is the immutable model digest)::

    orrery-model.json     manifest: flavor, task, signature, provenance, baselines
    model.joblib | model.onnx | model.pt | predict.py ...   flavor-specific payload
    requirements.txt      captured dependency pins

The manifest's ``signature`` becomes the versioned serving contract (JSON Schema).
"""

from __future__ import annotations

import json
import platform
import sys
import tarfile
from importlib import metadata
from pathlib import Path
from typing import Any

MANIFEST = "orrery-model.json"
FORMAT_VERSION = 1
TRACKED_LIBS = ["orrery", "scikit-learn", "numpy", "pandas", "joblib", "xgboost", "lightgbm", "torch", "onnxruntime", "scipy",
                "transformers", "peft", "accelerate", "tokenizers", "bitsandbytes"]

JSON_TYPES = {"integer": "integer", "number": "number", "boolean": "boolean", "string": "string", "datetime": "string"}


def library_versions() -> dict[str, str]:
    out = {}
    for lib in TRACKED_LIBS:
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            pass
    return out


def runtime_environment() -> dict[str, Any]:
    import os

    env: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "libraries": library_versions(),
    }
    try:
        import psutil

        env["memory_gb"] = round(psutil.virtual_memory().total / 2**30, 2)
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            env["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001
        pass
    return env


def write_manifest(model_dir: Path, manifest: dict[str, Any]) -> None:
    manifest = {"format_version": FORMAT_VERSION, **manifest}
    (model_dir / MANIFEST).write_text(json.dumps(manifest, indent=2, default=str))
    reqs = manifest.get("requirements") or [f"{k}=={v}" for k, v in library_versions().items() if k != "orrery"]
    (model_dir / "requirements.txt").write_text("\n".join(reqs) + "\n")


def read_manifest(model_dir: Path) -> dict[str, Any]:
    p = Path(model_dir) / MANIFEST
    if not p.exists():
        raise FileNotFoundError(f"{MANIFEST} not found in {model_dir}; not an Orrery model package")
    return json.loads(p.read_text())


def pack(model_dir: Path, out_file: Path) -> Path:
    with tarfile.open(out_file, "w:gz") as tar:
        for p in sorted(Path(model_dir).rglob("*")):
            if p.is_file():
                info = tar.gettarinfo(str(p), arcname=str(p.relative_to(model_dir)))
                info.mtime = 0
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                with open(p, "rb") as f:
                    tar.addfile(info, f)
    return out_file


def unpack(archive: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for m in tar.getmembers():
            target = (dest / m.name).resolve()
            if dest.resolve() not in target.parents and target != dest.resolve():
                raise ValueError(f"unsafe path in model archive: {m.name}")
            if m.issym() or m.islnk():
                raise ValueError(f"links are not allowed in model archives: {m.name}")
        if sys.version_info >= (3, 12):
            tar.extractall(dest, filter="data")  # noqa: S202 - members validated above
        else:  # pragma: no cover
            tar.extractall(dest)  # noqa: S202
    return dest


def signature_from_frame(df, outputs: list[dict[str, Any]]) -> dict[str, Any]:
    from ..data.profiling import logical_type

    return {
        "inputs": [
            {"name": str(c), "type": logical_type(df[c]), "required": not bool(df[c].isna().any())} for c in df.columns
        ],
        "outputs": outputs,
    }


def contract_from_signature(signature: dict[str, Any], version: str = "1") -> dict[str, Any]:
    """Build the versioned JSON-Schema serving contract (spec §3.7 "Model input/output contract")."""
    props, required = {}, []
    for f in signature.get("inputs", []):
        t = JSON_TYPES.get(f.get("type", "string"), "string")
        schema: dict[str, Any] = {"type": [t, "null"] if not f.get("required") else t}
        if t == "integer":
            schema = {"type": ["integer", "number"] + ([] if f.get("required") else ["null"])}
        if f.get("enum"):
            schema["enum"] = f["enum"] + ([] if f.get("required") else [None])
        for k in ("minimum", "maximum", "description"):
            if k in f:
                schema[k] = f[k]
        if f.get("shape"):
            schema = {"type": "array", "x-shape": f["shape"], "x-dtype": f.get("dtype")}
        props[f["name"]] = schema
        if f.get("required"):
            required.append(f["name"])
    record = {"type": "object", "properties": props, "required": required, "additionalProperties": False}
    out_props = {o["name"]: {"type": JSON_TYPES.get(o.get("type", "string"), "string"), "description": o.get("description", "")}
                 for o in signature.get("outputs", [])}
    return {
        "contract_version": version,
        "content_types": ["application/json"],
        "max_batch_size": 1000,
        "max_payload_bytes": 5 * 1024 * 1024,
        "request_schema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "inputs": {"oneOf": [record, {"type": "array", "items": record, "minItems": 1, "maxItems": 1000}]},
                "request_id": {"type": "string", "maxLength": 80},
            },
            "required": ["inputs"],
            "additionalProperties": False,
        },
        "record_schema": record,
        "response_schema": {
            "type": "object",
            "properties": {
                "deployment": {"type": "string"},
                "model_version": {"type": "string"},
                "request_id": {"type": "string"},
                "outputs": {"oneOf": [{"type": "object", "properties": out_props},
                                      {"type": "array", "items": {"type": "object", "properties": out_props}}]},
                "latency_ms": {"type": "number"},
            },
        },
        "error_schema": {
            "type": "object",
            "properties": {"error": {"type": "object", "properties": {
                "code": {"type": "string"}, "message": {"type": "string"},
                "details": {}, "request_id": {"type": "string"}}}},
        },
    }
