"""Per-model serving environments and library compatibility checks (execution plane).

A model package records the exact library versions it was trained with. Before serving, the agent compares them
with what is installed and can *prepare* an isolated environment for the model:

    <agent workdir>/envs/<digest>/        a virtual environment layered on the agent's own environment
                                          (anything it does not install itself is inherited, so only the
                                           libraries that differ are downloaded)

Deployments opt in with ``serving.environment = "isolated"``; the process adapter then runs the model server with
that environment's interpreter. Containers/Kubernetes get the same isolation from their image.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import sysconfig
import time
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any

SKIP = {"orrery"}  # the platform itself is always provided by the agent


def env_dir(workdir: Path, digest: str) -> Path:
    return Path(workdir) / "envs" / digest.replace(":", "-")[:80]


def venv_python(path: Path) -> Path:
    return path / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def is_prepared(workdir: Path, digest: str) -> bool:
    d = env_dir(workdir, digest)
    return (d / "orrery-env.json").exists() and venv_python(d).exists()


def installed_version(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def _major_minor(v: str) -> tuple[str, str]:
    parts = v.split("+")[0].split(".")
    return parts[0], ".".join(parts[:2])


def compare_libraries(required: dict[str, str]) -> list[dict[str, Any]]:
    """Compare the training-time library versions with this agent's: match | patch | minor | major | missing."""
    out = []
    for name, want in sorted((required or {}).items()):
        if name in SKIP:
            continue
        have = installed_version(name)
        if have is None:
            status = "missing"
        elif have.split("+")[0] == want.split("+")[0]:
            status = "match"
        elif _major_minor(have)[0] != _major_minor(want)[0]:
            status = "major"
        elif _major_minor(have)[1] != _major_minor(want)[1]:
            status = "minor"
        else:
            status = "patch"
        out.append({"library": name, "required": want, "installed": have, "status": status})
    return out


def _parent_site_paths() -> list[str]:
    paths = {sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]}
    paths |= {p for p in sys.path if p.endswith(("site-packages", "dist-packages")) and Path(p).is_dir()}
    src_root = Path(__file__).resolve().parents[2]  # editable/source checkouts of orrery
    if (src_root / "orrery").is_dir():
        paths.add(str(src_root))
    return sorted(p for p in paths if p)


def prepare(workdir: Path, model_dir: Path, digest: str, log: Callable[[str], None] = print,
            timeout_s: int = 1800, extra_pip_args: list[str] | None = None) -> dict[str, Any]:
    """Create (or reuse) the isolated environment for a model and install the libraries it needs."""
    target = env_dir(workdir, digest)
    marker = target / "orrery-env.json"
    if marker.exists() and venv_python(target).exists():
        info = json.loads(marker.read_text())
        log(f"isolated environment already prepared at {target}")
        return {**info, "reused": True}
    manifest = json.loads((Path(model_dir) / "orrery-model.json").read_text())
    libs = (manifest.get("environment") or {}).get("libraries") or {}
    comparison = compare_libraries(libs)
    pins = [f"{c['library']}=={c['required']}" for c in comparison if c["status"] != "match"]
    t0 = time.time()
    target.parent.mkdir(parents=True, exist_ok=True)
    log(f"creating virtual environment {target}")
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(target)], check=True, capture_output=True,
                   timeout=300)
    py = venv_python(target)
    site = subprocess.run([str(py), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                          check=True, capture_output=True, text=True, timeout=60).stdout.strip()
    Path(site).mkdir(parents=True, exist_ok=True)
    # Layer on the agent's environment: the model's own pins (installed below) take precedence.
    (Path(site) / "orrery-parent-env.pth").write_text("\n".join(_parent_site_paths()) + "\n")
    installed: list[str] = []
    if pins:
        log(f"installing {len(pins)} pinned librar{'y' if len(pins) == 1 else 'ies'}: {' '.join(pins)}")
        cmd = [sys.executable, "-m", "pip", "--python", str(py), "install", "--disable-pip-version-check",
               "--no-input", *(extra_pip_args or []), *pins]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        log(r.stdout[-4000:] + r.stderr[-4000:])
        if r.returncode != 0:
            raise RuntimeError(f"pip could not install {pins} (exit {r.returncode}); check network access to your "
                               "package index (PIP_INDEX_URL) or pre-build a container image for this model")
        installed = pins
    else:
        log("all libraries already match the training environment — nothing to install")
    check = subprocess.run([str(py), "-c", "import orrery.runtime.server"], capture_output=True, text=True, timeout=300)
    if check.returncode != 0:
        raise RuntimeError(f"the prepared environment cannot import the Orrery runtime: {check.stderr[-500:]}")
    info = {"path": str(target), "python": str(py), "installed": installed, "libraries": comparison,
            "prepared_at": time.time(), "duration_s": round(time.time() - t0, 2)}
    marker.write_text(json.dumps(info))
    return {**info, "reused": False}


def python_for(workdir: Path, spec: dict[str, Any]) -> str:
    """Interpreter to run a deployment with (isolated env when requested and prepared)."""
    if (spec.get("serving") or {}).get("environment") == "isolated":
        d = env_dir(workdir, spec["model_digest"])
        if not is_prepared(workdir, spec["model_digest"]):
            raise RuntimeError("isolated environment not prepared for this model; run 'prepare environment' first")
        return str(venv_python(d))
    return sys.executable
