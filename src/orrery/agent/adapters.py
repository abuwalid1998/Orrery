"""Deployment target adapters used by the agent (FR-DEP-02).

* ``process``    — runtime as a local OS process (localhost / plain VM). Zero dependencies.
* ``docker``     — runtime as an OCI container (any host with Docker/Podman).
* ``kubernetes`` — runtime as a Deployment/Service/HPA applied with kubectl (beta).
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx

from .. import net


def kill_tree(pid: int, timeout: float = 5.0) -> None:
    """Terminate a process and all of its children, then force-kill stragglers (cross-platform)."""
    import psutil

    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    procs = parent.children(recursive=True) + [parent]
    for p in procs:
        try:
            p.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(procs, timeout=timeout)
    for p in alive:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Adapter(ABC):
    name: str

    def __init__(self, workdir: Path, advertise_host: str = "127.0.0.1"):
        self.workdir = workdir
        self.advertise_host = advertise_host

    @abstractmethod
    def start(self, spec: dict[str, Any], model_dir: Path, index: int) -> dict[str, Any]: ...

    @abstractmethod
    def stop(self, inst: dict[str, Any]) -> None: ...

    @abstractmethod
    def alive(self, inst: dict[str, Any]) -> bool: ...

    def stats(self, inst: dict[str, Any]) -> dict[str, float]:
        return {"cpu_percent": 0.0, "memory_mb": 0.0}

    @staticmethod
    def wait_ready(url: str, timeout: float = 90.0, inst: dict[str, Any] | None = None, adapter: Adapter | None = None) -> None:
        deadline = time.time() + timeout
        last = "no response"
        while time.time() < deadline:
            if inst is not None and adapter is not None and not adapter.alive(inst):
                raise RuntimeError(f"runtime exited before becoming ready ({last}); see {inst.get('log')}")
            try:
                r = net.get(f"{url}/health/ready", timeout=2)
                if r.status_code == 200:
                    return
                last = r.text[:300]
                if r.status_code == 503 and "not_ready" in r.text and "Error" in r.text:
                    raise RuntimeError(f"runtime failed to load model: {r.json()['error']['message']}")
            except httpx.HTTPError as e:
                last = str(e)
            time.sleep(0.4)
        raise TimeoutError(f"runtime at {url} not ready after {timeout}s: {last}")


class ProcessAdapter(Adapter):
    name = "process"

    def start(self, spec, model_dir, index):
        port = free_port()
        log = self.workdir / "logs" / f"{spec['name']}-r{spec['revision']}-{index}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        serving = spec.get("serving") or {}
        bind = "127.0.0.1" if self.advertise_host in ("127.0.0.1", "localhost") else "0.0.0.0"
        from .envs import python_for

        cmd = [python_for(self.workdir, spec), "-m", "orrery.runtime.server", "--model-dir", str(model_dir), "--host", bind,
               "--port", str(port), "--deployment", spec["name"], "--model-version", str(spec.get("model_version", "?")),
               "--concurrency", str(serving.get("concurrency", 8)), "--timeout", str(serving.get("timeout_s", 30))]
        env = {k: v for k, v in os.environ.items() if not k.startswith("ORRERY_AGENT") and k != "ORRERY_SECRET_KEY"}
        fh = open(log, "ab")
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        fh.close()
        return {"id": f"pid-{proc.pid}", "pid": proc.pid, "port": port, "url": f"http://{self.advertise_host}:{port}",
                "revision": spec["revision"], "adapter": self.name, "log": str(log), "started_at": time.time()}

    def stop(self, inst):
        if inst.get("pid"):
            kill_tree(inst["pid"])
            self._procs.pop(inst["pid"], None)

    def alive(self, inst):
        try:
            import psutil

            p = psutil.Process(inst["pid"])
            return p.is_running() and p.status() != psutil.STATUS_ZOMBIE
        except Exception:  # noqa: BLE001
            return False

    _procs: dict[int, Any] = {}

    def stats(self, inst):
        """CPU% needs a persistent Process handle (psutil measures between successive calls)."""
        try:
            import psutil

            pid = inst["pid"]
            p = self._procs.get(pid)
            if p is None:
                p = self._procs[pid] = psutil.Process(pid)
                p.cpu_percent(interval=None)
            return {"cpu_percent": p.cpu_percent(interval=None), "memory_mb": p.memory_info().rss / 2**20}
        except Exception:  # noqa: BLE001
            self._procs.pop(inst.get("pid"), None)
            return {"cpu_percent": 0.0, "memory_mb": 0.0}


class DockerAdapter(Adapter):
    name = "docker"

    def __init__(self, workdir, advertise_host="127.0.0.1", image: str | None = None):
        super().__init__(workdir, advertise_host)
        self.image = image or os.environ.get("ORRERY_RUNTIME_IMAGE", "ghcr.io/abuwalid1998/orrery:latest")
        self.bin = shutil.which("docker") or shutil.which("podman") or "docker"

    def start(self, spec, model_dir, index):
        port = free_port()
        res = spec.get("resources") or {}
        name = f"orrery-{spec['name']}-r{spec['revision']}-{index}"[:60]
        cmd = [self.bin, "run", "-d", "--name", name, "-p", f"{port}:9000", "-v", f"{model_dir}:/model:ro",
               "--read-only", "--tmpfs", "/tmp", "--security-opt", "no-new-privileges", "--cap-drop", "ALL",
               "-e", f"ORRERY_DEPLOYMENT={spec['name']}", "-e", f"ORRERY_MODEL_VERSION={spec.get('model_version', '?')}",
               "--label", f"orrery.deployment={spec['deployment_id']}"]
        if res.get("memory_mb"):
            cmd += ["--memory", f"{int(res['memory_mb']) * 2}m"]
        if res.get("cpu"):
            cmd += ["--cpus", str(res["cpu"])]
        if res.get("gpu"):
            cmd += ["--gpus", str(res["gpu"])]
        cmd += ["--entrypoint", "python", self.image, "-m", "orrery.runtime.server", "--model-dir", "/model", "--port", "9000"]
        cid = subprocess.check_output(cmd, text=True).strip()
        digest = subprocess.run([self.bin, "image", "inspect", "--format", "{{.Id}}", self.image],
                                capture_output=True, text=True).stdout.strip()
        return {"id": cid[:12], "container": cid, "port": port, "url": f"http://{self.advertise_host}:{port}",
                "revision": spec["revision"], "adapter": self.name, "image_digest": digest or None, "started_at": time.time()}

    def stop(self, inst):
        subprocess.run([self.bin, "rm", "-f", inst["container"]], capture_output=True)

    def alive(self, inst):
        r = subprocess.run([self.bin, "inspect", "-f", "{{.State.Running}}", inst["container"]], capture_output=True, text=True)
        return r.stdout.strip() == "true"


class KubernetesAdapter(Adapter):
    """Applies generated manifests with kubectl; Kubernetes owns replicas & restarts (beta)."""

    name = "kubernetes"

    def __init__(self, workdir, advertise_host="127.0.0.1", namespace: str | None = None):
        super().__init__(workdir, advertise_host)
        self.namespace = namespace or os.environ.get("ORRERY_K8S_NAMESPACE", "orrery-models")

    def start(self, spec, model_dir, index):
        from ..deploy.manifests import _k8s_name, kubernetes

        if index > 0:
            return {"id": f"k8s-replica-{index}", "managed": True, "revision": spec["revision"], "adapter": self.name}
        yaml_doc = kubernetes(spec, spec["model_url"], namespace=self.namespace)
        subprocess.run(["kubectl", "apply", "-f", "-"], input=yaml_doc, text=True, check=True, capture_output=True)
        name = _k8s_name(spec["name"])
        subprocess.run(["kubectl", "-n", self.namespace, "rollout", "status", f"deployment/{name}", "--timeout=180s"],
                       check=True, capture_output=True)
        return {"id": name, "k8s_name": name, "url": f"http://{name}.{self.namespace}.svc.cluster.local",
                "revision": spec["revision"], "adapter": self.name, "started_at": time.time()}

    def stop(self, inst):
        if inst.get("k8s_name"):
            subprocess.run(["kubectl", "-n", self.namespace, "delete", "deployment,service,hpa", inst["k8s_name"],
                            "--ignore-not-found"], capture_output=True)

    def alive(self, inst):
        if inst.get("managed"):
            return True
        r = subprocess.run(["kubectl", "-n", self.namespace, "get", "deployment", inst["k8s_name"], "-o",
                            "jsonpath={.status.readyReplicas}"], capture_output=True, text=True)
        return r.returncode == 0 and (r.stdout.strip() or "0") != "0"


def make_adapter(kind: str, workdir: Path, advertise_host: str) -> Adapter:
    if kind == "docker":
        return DockerAdapter(workdir, advertise_host)
    if kind == "kubernetes":
        return KubernetesAdapter(workdir, advertise_host)
    return ProcessAdapter(workdir, advertise_host)


def detect_capabilities() -> dict[str, Any]:
    import platform

    caps: dict[str, Any] = {"adapters": ["process"], "os": platform.system(), "python": sys.version.split()[0]}
    if shutil.which("docker") or shutil.which("podman"):
        caps["adapters"].append("docker")
    if shutil.which("kubectl"):
        caps["adapters"].append("kubernetes")
    try:
        import psutil

        caps["cpu_count"] = psutil.cpu_count()
        caps["memory_gb"] = round(psutil.virtual_memory().total / 2**30, 2)
    except Exception:  # noqa: BLE001
        pass
    if shutil.which("nvidia-smi"):
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True)
        caps["gpus"] = [g.strip() for g in r.stdout.splitlines() if g.strip()]
    caps["frameworks"] = detect_frameworks()
    return caps


FRAMEWORK_PACKAGES = {
    "sklearn": "scikit-learn", "xgboost": "xgboost", "lightgbm": "lightgbm", "torch": "torch",
    "transformers": "transformers", "peft": "peft", "accelerate": "accelerate", "bitsandbytes": "bitsandbytes",
    "onnxruntime": "onnxruntime", "vllm": "vllm",
}


def detect_frameworks() -> dict[str, str | None]:
    """Installed ML libraries and their versions — read from package metadata, nothing is imported."""
    from importlib import invalidate_caches, metadata

    invalidate_caches()  # see packages installed after this process started
    out: dict[str, str | None] = {}
    for module, dist in FRAMEWORK_PACKAGES.items():
        try:
            out[module] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            out[module] = None
    return out
