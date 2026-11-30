"""The Orrery Environment Agent (spec §5.3 A).

* Registers with the Control Plane using a one-time enrollment token.
* Opens only outbound connections (works behind NAT/firewalls; no inbound ports).
* Claims leased jobs, executes them in isolated subprocesses/containers, streams logs & metrics.
* Heartbeats capabilities, resource usage and workload health.
* Reconciles deployments against the desired state, so workloads self-heal after
  agent or Control Plane restarts — and keep serving while the Control Plane is down.
* Exposes no shell or arbitrary-command endpoint; only typed job kinds are executed.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from .. import __version__, net
from ..ml.package import pack, read_manifest, unpack
from ..storage import sha256_file
from .adapters import Adapter, detect_capabilities, kill_tree, make_adapter
from .client import ControlPlaneClient

log = logging.getLogger("orrery.agent")


class JobCancelled(Exception):
    pass


class Agent:
    def __init__(
        self,
        url: str,
        workdir: str | Path,
        token: str | None = None,
        enrollment_token: str | None = None,
        name: str | None = None,
        advertise_host: str = "127.0.0.1",
        max_jobs: int = 2,
        isolation: str = "process",
        poll_interval: float = 1.0,
        heartbeat_interval: float = 5.0,
        verify: bool | str = True,
    ):
        self.workdir = Path(workdir).expanduser()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.name = name or socket.gethostname()
        self.advertise_host = advertise_host
        self.isolation = isolation
        self.poll_interval = poll_interval
        self.heartbeat_interval = heartbeat_interval
        self.max_jobs = max_jobs
        self.client = ControlPlaneClient(url, token, verify=verify)
        self.enrollment_token = enrollment_token
        self.capabilities = detect_capabilities()
        self.capabilities["isolation"] = isolation
        self._stop = threading.Event()
        self._pool = ThreadPoolExecutor(max_workers=max_jobs, thread_name_prefix="orrery-job")
        self._active: dict[str, str] = {}  # job_id -> kind
        self._busy_deployments: set[str] = set()
        self._cancel: set[str] = set()
        self._lock = threading.RLock()
        self._adapters: dict[str, Adapter] = {}
        self.state_file = self.workdir / "state.json"
        self.state: dict[str, Any] = self._load_state()
        self.threads: list[threading.Thread] = []

    # ------------------------------------------------------------------ lifecycle
    def _load_state(self) -> dict[str, Any]:
        if self.state_file.exists():
            try:
                return json.loads(self.state_file.read_text())
            except json.JSONDecodeError:
                pass
        return {"deployments": {}}

    def _save_state(self) -> None:
        with self._lock:
            tmp = self.state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.state, indent=2, default=str))
            tmp.replace(self.state_file)

    def adapter(self, kind: str) -> Adapter:
        kind = kind or "process"
        if kind not in self._adapters:
            self._adapters[kind] = make_adapter(kind, self.workdir, self.advertise_host)
        return self._adapters[kind]

    def ensure_registered(self) -> None:
        cred = self.workdir / "agent.json"
        if self.client.token:
            return
        if cred.exists():
            self.client.token = json.loads(cred.read_text())["agent_token"]
            return
        if not self.enrollment_token:
            raise SystemExit("agent is not registered: pass --enroll <token> (from `orrery env create` or the console)")
        data = self.client.register(self.enrollment_token, self.name,
                                     {"version": __version__, "hostname": socket.gethostname(), "capabilities": self.capabilities})
        cred.write_text(json.dumps({"agent_id": data["agent_id"], "agent_token": data["agent_token"],
                                    "environment_id": data["environment_id"]}))
        try:
            cred.chmod(0o600)
        except OSError:
            pass
        log.info("registered agent %s in environment %s", data["agent_id"], data["environment_id"])

    def start(self, block: bool = False) -> None:
        self.ensure_registered()
        for target, nm in ((self._heartbeat_loop, "orrery-heartbeat"), (self._job_loop, "orrery-jobs")):
            t = threading.Thread(target=target, name=nm, daemon=True)
            t.start()
            self.threads.append(t)
        if block:
            try:
                while not self._stop.is_set():
                    time.sleep(0.5)
            except KeyboardInterrupt:
                self.stop()

    def stop(self, stop_workloads: bool = False) -> None:
        self._stop.set()
        self._pool.shutdown(wait=False, cancel_futures=True)
        if stop_workloads:
            for dep in list(self.state["deployments"].values()):
                for inst in dep.get("instances", []):
                    self.adapter(inst.get("adapter", "process")).stop(inst)
            self.state["deployments"] = {}
            self._save_state()

    # ------------------------------------------------------------------ heartbeat & reconcile
    def _deployment_report(self) -> dict[str, Any]:
        report = {}
        with self._lock:
            deps = json.loads(json.dumps(self.state["deployments"]))
        for dep_id, dep in deps.items():
            insts, cpu, mem = [], 0.0, 0.0
            for inst in dep.get("instances", []):
                ad = self.adapter(inst.get("adapter", "process"))
                alive = ad.alive(inst)
                healthy = False
                if alive and inst.get("url") and not inst.get("managed"):
                    try:
                        healthy = net.get(f"{inst['url']}/health/ready", timeout=1.5).status_code == 200
                    except httpx.HTTPError:
                        healthy = False
                elif alive:
                    healthy = True
                st = ad.stats(inst) if alive else {"cpu_percent": 0.0, "memory_mb": 0.0}
                cpu += st["cpu_percent"]
                mem += st["memory_mb"]
                insts.append({k: inst.get(k) for k in ("id", "url", "revision", "adapter", "image_digest")} |
                             {"alive": alive, "healthy": healthy})
            report[dep_id] = {"instances": insts, "cpu_percent": round(cpu, 2), "memory_mb": round(mem, 2),
                              "restarts": dep.get("restarts", 0)}
        return report

    def heartbeat_once(self) -> dict[str, Any]:
        import psutil

        if time.time() - getattr(self, "_frameworks_checked", 0) > 30:
            # pick up libraries installed while the agent runs (e.g. `pip install "orrery[llm]"`) without a restart
            from .adapters import detect_frameworks

            self.capabilities["frameworks"] = detect_frameworks()
            self._frameworks_checked = time.time()

        payload = {
            "version": __version__,
            "hostname": socket.gethostname(),
            "capabilities": self.capabilities,
            "resources": {"cpu_percent": psutil.cpu_percent(interval=None),
                          "memory_percent": psutil.virtual_memory().percent,
                          "disk_free_gb": round(shutil.disk_usage(self.workdir).free / 2**30, 2)},
            "running_jobs": list(self._active),
            "deployments": self._deployment_report(),
        }
        resp = self.client.heartbeat(payload)
        with self._lock:
            self._cancel |= set(resp.get("cancel", []))
        self.reconcile(resp.get("desired", {}))
        return resp

    def _heartbeat_loop(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            try:
                self.heartbeat_once()
                backoff = 1.0
                self._stop.wait(self.heartbeat_interval)
            except Exception as e:  # noqa: BLE001 - control plane may be down; workloads keep running
                log.warning("heartbeat failed (%s); retrying in %.0fs — running workloads are unaffected", e, backoff)
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 30)

    def reconcile(self, desired: dict[str, Any]) -> None:
        """Converge local workloads to the desired state reported by the Control Plane."""
        changed = False
        with self._lock:
            busy = set(self._busy_deployments)
            local = self.state["deployments"]
        for dep_id, want in desired.items():
            if dep_id in busy:
                continue
            dep = local.setdefault(dep_id, {"instances": [], "restarts": 0, "specs": {}})
            wanted_revs = {str(s["revision"]): s for s in want.get("specs", [])}
            keep = []
            for inst in dep["instances"]:
                ad = self.adapter(inst.get("adapter", "process"))
                if str(inst.get("revision")) not in wanted_revs:
                    ad.stop(inst)
                    changed = True
                elif ad.alive(inst):
                    keep.append(inst)
                else:
                    dep["restarts"] = dep.get("restarts", 0) + 1
                    log.warning("instance %s of %s died; restarting", inst.get("id"), dep_id)
                    changed = True
            dep["instances"] = keep
            for rev, spec in wanted_revs.items():
                have = [i for i in keep if str(i.get("revision")) == rev]
                need = int(spec.get("replicas", 1)) - len(have)
                if need > 0:
                    try:
                        model_dir = self.fetch_model(spec["model_uri"], spec["model_digest"])
                        ad = self.adapter(spec.get("adapter", "process"))
                        for i in range(need):
                            inst = ad.start(spec, model_dir, len(have) + i)
                            Adapter.wait_ready(inst["url"], 60, inst, ad) if inst.get("url") and not inst.get("managed") else None
                            dep["instances"].append(inst)
                        dep["specs"][rev] = spec
                        changed = True
                    except Exception as e:  # noqa: BLE001
                        log.error("reconcile failed for %s r%s: %s", dep_id, rev, e)
                elif need < 0:
                    for inst in have[need:]:
                        self.adapter(inst.get("adapter", "process")).stop(inst)
                        dep["instances"].remove(inst)
                    changed = True
        for dep_id in list(local):
            if dep_id not in desired and dep_id not in busy:
                for inst in local[dep_id].get("instances", []):
                    self.adapter(inst.get("adapter", "process")).stop(inst)
                del local[dep_id]
                changed = True
        if changed:
            self._save_state()

    # ------------------------------------------------------------------ jobs
    def _job_loop(self) -> None:
        while not self._stop.is_set():
            try:
                if len(self._active) >= self.max_jobs:
                    self._stop.wait(self.poll_interval)
                    continue
                job = self.client.claim()
                if job is None:
                    self._stop.wait(self.poll_interval)
                    continue
                with self._lock:
                    self._active[job["id"]] = job["kind"]
                self._pool.submit(self._execute, job)
            except Exception as e:  # noqa: BLE001
                log.debug("claim failed: %s", e)
                self._stop.wait(min(self.poll_interval * 3, 5))

    def _execute(self, job: dict[str, Any]) -> None:
        jid, kind = job["id"], job["kind"]
        handler = getattr(self, f"job_{kind}", None)
        dep_id = job["payload"].get("deployment_id")
        if dep_id:
            with self._lock:
                self._busy_deployments.add(dep_id)
        try:
            if handler is None:
                raise ValueError(f"unsupported job kind '{kind}'")
            with tempfile.TemporaryDirectory(prefix=f"orrery-{kind}-", dir=self.workdir) as d:
                result = handler(job, Path(d))
            self.client.complete(jid, result or {})
        except JobCancelled:
            self.client.fail(jid, "cancelled by user", {"cancelled": True})
        except Exception as e:  # noqa: BLE001
            tb = traceback.format_exc(limit=6)
            try:
                self.client.log(jid, f"\nERROR: {e}\n{tb}")
                self.client.fail(jid, f"{type(e).__name__}: {e}")
            except Exception:  # noqa: BLE001
                log.exception("could not report failure of job %s", jid)
        finally:
            with self._lock:
                self._active.pop(jid, None)
                self._cancel.discard(jid)
                if dep_id:
                    self._busy_deployments.discard(dep_id)

    def _log(self, jid: str, text: str) -> None:
        resp = self.client.log(jid, text)
        if resp.get("cancel"):
            with self._lock:
                self._cancel.add(jid)

    def _check_cancel(self, jid: str) -> None:
        if jid in self._cancel:
            raise JobCancelled()

    def run_process(self, job: dict[str, Any], cmd: list[str], cwd: Path, timeout_s: int, memory_mb: int | None = None):
        """Run a worker process, streaming logs/metrics; enforce timeout, memory limit & cancellation."""
        jid = job["id"]
        if self.isolation == "docker":
            image = os.environ.get("ORRERY_WORKER_IMAGE", "ghcr.io/abuwalid1998/orrery:latest")
            dcmd = ["docker", "run", "--rm", "--network", "none", "-v", f"{cwd}:/work", "-w", "/work",
                    "--security-opt", "no-new-privileges", "--cap-drop", "ALL"]
            if memory_mb:
                dcmd += ["--memory", f"{memory_mb}m"]
            cmd = dcmd + ["--entrypoint", "python", image] + [c.replace(str(cwd), "/work") for c in cmd[1:]]
        preexec = None
        if memory_mb and sys.platform.startswith("linux") and self.isolation != "docker":
            def preexec():  # pragma: no cover - runs in child
                import resource

                lim = int(memory_mb) * 2**20
                resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
        env = {k: v for k, v in os.environ.items() if not k.startswith("ORRERY_") and k not in ("AWS_SECRET_ACCESS_KEY",)}
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                                encoding="utf-8", errors="replace", preexec_fn=preexec,
                                start_new_session=sys.platform != "win32")
        buf: list[str] = []
        metrics: list[dict[str, Any]] = []
        result: dict[str, Any] = {}
        last_flush = time.time()
        deadline = time.time() + timeout_s
        lines: list[str] = []
        reader_done = threading.Event()

        def reader():
            assert proc.stdout is not None
            for line in proc.stdout:
                lines.append(line)
            reader_done.set()

        threading.Thread(target=reader, daemon=True).start()
        while True:
            while lines:
                line = lines.pop(0)
                if line.startswith("::metric::"):
                    metrics.append(json.loads(line[10:]))
                elif line.startswith("::result::"):
                    result = json.loads(line[10:])
                elif line.startswith("::progress::"):
                    self.client.event(jid, "progress", json.loads(line[12:]))
                else:
                    buf.append(line)
            done = reader_done.is_set() and proc.poll() is not None and not lines
            if time.time() - last_flush > 1.0 or done:
                if buf:
                    self._log(jid, "".join(buf))
                    buf.clear()
                if metrics:
                    self.client.event(jid, "metrics", {"metrics": metrics})
                    metrics = []
                last_flush = time.time()
            if done:
                break
            if jid in self._cancel or time.time() > deadline:
                reason = "cancelled" if jid in self._cancel else f"timed out after {timeout_s}s"
                kill_tree(proc.pid, timeout=2)
                proc.wait()
                if reason == "cancelled":
                    raise JobCancelled()
                raise TimeoutError(reason)
            time.sleep(0.1)
        return proc.returncode, result

    def fetch_model(self, uri: str, digest: str) -> Path:
        """Download, verify (SHA-256) and unpack a model package into the local cache."""
        cache = self.workdir / "models" / digest.replace(":", "-")
        if (cache / "orrery-model.json").exists():
            return cache
        with tempfile.TemporaryDirectory(dir=self.workdir) as d:
            archive = self.client.download(uri, Path(d) / "model.tar.gz")
            actual = sha256_file(archive)
            if actual != digest:
                raise ValueError(f"model integrity check failed: expected {digest}, got {actual}")
            tmp = Path(d) / "unpacked"
            unpack(archive, tmp)
            cache.parent.mkdir(parents=True, exist_ok=True)
            if not cache.exists():
                shutil.move(str(tmp), str(cache))
        return cache

    # --- job kinds ---------------------------------------------------------------
    def job_train(self, job, wd: Path) -> dict[str, Any]:
        p = job["payload"]
        self._log(job["id"], f"[agent {self.name}] preparing training run {p['run_id']} (isolation={self.isolation})\n")
        data = self.client.download(p["dataset_uri"], wd / "data.parquet")
        if sha256_file(data) != p["dataset_digest"]:
            raise ValueError("dataset integrity check failed (digest mismatch)")
        (wd / "spec.json").write_text(json.dumps(p["spec"]))
        cmd = [sys.executable, "-m", "orrery.ml.train_entry", "--spec", str(wd / "spec.json"),
               "--data", str(data), "--out", str(wd / "model")]
        if p.get("code_uri"):
            self.client.download(p["code_uri"], wd / "train.py")
            cmd += ["--code", str(wd / "train.py")]
        res = p.get("resources") or {}
        rc, result = self.run_process(job, cmd, wd, int(res.get("timeout_s", job.get("timeout_s", 3600))), res.get("memory_mb"))
        if rc != 0:
            raise RuntimeError(f"training process exited with code {rc}")
        archive = pack(wd / "model", wd / "model.tar.gz")
        up = self.client.upload(archive, "model", job["id"])
        return {"artifact_uri": up["uri"], "digest": up["digest"], "manifest": read_manifest(wd / "model"),
                "summary": result}

    def job_evaluate(self, job, wd: Path) -> dict[str, Any]:
        p = job["payload"]
        model_dir = self.fetch_model(p["model_uri"], p["model_digest"])
        data = self.client.download(p["dataset_uri"], wd / "eval.parquet")
        cmd = [sys.executable, "-m", "orrery.ml.evaluate_entry", "--model-dir", str(model_dir), "--data", str(data),
               "--out", str(wd / "result.json")]
        if p.get("target"):
            cmd += ["--target", p["target"]]
        if p.get("split"):
            cmd += ["--split", p["split"]]
        rc, _ = self.run_process(job, cmd, wd, int(p.get("timeout_s", 1800)))
        if rc != 0:
            raise RuntimeError(f"evaluation process exited with code {rc}")
        result = json.loads((wd / "result.json").read_text())
        if p.get("baseline_model_uri"):  # champion/challenger on identical data
            base_dir = self.fetch_model(p["baseline_model_uri"], p["baseline_model_digest"])
            bcmd = [c if c != str(model_dir) else str(base_dir) for c in cmd]
            bcmd[bcmd.index("--out") + 1] = str(wd / "baseline.json")
            rc, _ = self.run_process(job, bcmd, wd, int(p.get("timeout_s", 1800)))
            if rc != 0:
                raise RuntimeError(f"baseline evaluation exited with code {rc}")
            result["baseline"] = json.loads((wd / "baseline.json").read_text())
        return result

    def job_pipeline(self, job, wd: Path) -> dict[str, Any]:
        import pandas as pd

        from ..data.transforms import execute

        p = job["payload"]
        frames = {}
        for name, ref in p["inputs"].items():
            path = self.client.download(ref["uri"], wd / f"in-{name}.parquet")
            if sha256_file(path) != ref["digest"]:
                raise ValueError(f"input '{name}' failed integrity check")
            frames[name] = pd.read_parquet(path)
            self._check_cancel(job["id"])
        outputs, status = execute(p["definition"], frames, log=lambda m: self._log(job["id"], m + "\n"))
        result: dict[str, Any] = {"outputs": {}, "step_status": status}
        for name, df in outputs.items():
            out = wd / f"out-{name}.parquet"
            df.to_parquet(out, index=False)
            up = self.client.upload(out, "dataset", job["id"])
            result["outputs"][name] = {"uri": up["uri"], "digest": up["digest"], "rows": len(df)}
        return result

    def _smoke(self, url: str, example: dict[str, Any] | None) -> None:
        if not example:
            return
        r = net.post(f"{url}/v1/predict", json={"inputs": example, "request_id": "orrery-smoke"}, timeout=30)
        if r.status_code != 200:
            raise RuntimeError(f"smoke test failed with HTTP {r.status_code}: {r.text[:300]}")

    def job_deploy(self, job, wd: Path) -> dict[str, Any]:
        """Start the new revision next to the old one; switch only after health + smoke tests pass."""
        spec = job["payload"]
        jid = job["id"]
        dep_id = spec["deployment_id"]
        self._log(jid, f"[agent {self.name}] deploying {spec['name']} revision {spec['revision']} "
                       f"({spec['replicas']} replica(s), adapter={spec.get('adapter', 'process')})\n")
        if spec.get("simulate_failure"):
            raise RuntimeError("simulated deployment failure (requested for testing)")
        model_dir = self.fetch_model(spec["model_uri"], spec["model_digest"])
        self._log(jid, f"model {spec['model_digest'][:19]}… verified and unpacked\n")
        if (spec.get("serving") or {}).get("environment") == "isolated" and spec.get("adapter", "process") == "process":
            from . import envs

            envs.prepare(self.workdir, model_dir, spec["model_digest"], log=lambda m: self._log(jid, m + "\n"))
        ad = self.adapter(spec.get("adapter", "process"))
        example = read_manifest(model_dir).get("input_example")
        started: list[dict[str, Any]] = []
        try:
            for i in range(int(spec["replicas"])):
                self._check_cancel(jid)
                inst = ad.start(spec, model_dir, i)
                started.append(inst)
                if inst.get("url") and not inst.get("managed"):
                    Adapter.wait_ready(inst["url"], float(spec.get("ready_timeout_s", 90)), inst, ad)
                    self._smoke(inst["url"], example)
                self._log(jid, f"replica {i} ready at {inst.get('url')} — health & smoke tests passed\n")
        except Exception:
            for inst in started:
                ad.stop(inst)
            self._log(jid, "new revision failed; previous revision left untouched\n")
            raise
        with self._lock:
            dep = self.state["deployments"].setdefault(dep_id, {"instances": [], "restarts": 0, "specs": {}})
            keep_revs = {str(r) for r in spec.get("keep_revisions", [])}
            old = [i for i in dep["instances"] if str(i.get("revision")) not in keep_revs]
            dep["instances"] = [i for i in dep["instances"] if str(i.get("revision")) in keep_revs] + started
            dep["specs"] = {k: v for k, v in dep.get("specs", {}).items() if k in keep_revs}
            dep["specs"][str(spec["revision"])] = spec
        for inst in old:
            ad_old = self.adapter(inst.get("adapter", "process"))
            ad_old.stop(inst)
        self._save_state()
        if old:
            self._log(jid, f"retired {len(old)} instance(s) of the previous revision\n")
        return {"instances": [{k: v for k, v in i.items() if k in ("id", "url", "revision", "adapter", "image_digest")}
                              for i in started],
                "image_digest": next((i.get("image_digest") for i in started if i.get("image_digest")), None)}

    def job_scale(self, job, wd: Path) -> dict[str, Any]:
        p = job["payload"]
        dep_id, target, rev = p["deployment_id"], int(p["replicas"]), str(p["revision"])
        with self._lock:
            dep = self.state["deployments"].get(dep_id)
        if not dep or rev not in dep.get("specs", {}):
            raise RuntimeError("deployment is not running on this agent")
        spec = {**dep["specs"][rev], "replicas": target}
        ad = self.adapter(spec.get("adapter", "process"))
        have = [i for i in dep["instances"] if str(i.get("revision")) == rev]
        if len(have) < target:
            model_dir = self.fetch_model(spec["model_uri"], spec["model_digest"])
            for i in range(len(have), target):
                inst = ad.start(spec, model_dir, i)
                if inst.get("url") and not inst.get("managed"):
                    Adapter.wait_ready(inst["url"], 90, inst, ad)
                dep["instances"].append(inst)
                self._log(job["id"], f"started replica {i} at {inst.get('url')}\n")
        elif len(have) > target:
            for inst in have[target:]:
                ad.stop(inst)
                dep["instances"].remove(inst)
                self._log(job["id"], f"stopped replica {inst.get('id')}\n")
        dep["specs"][rev] = spec
        self._save_state()
        return {"instances": [{k: v for k, v in i.items() if k in ("id", "url", "revision", "adapter")} for i in dep["instances"]]}

    def job_retire(self, job, wd: Path) -> dict[str, Any]:
        """Stop the instances of specific revisions (canary promote/abort)."""
        p = job["payload"]
        revs = {str(r) for r in p["revisions"]}
        with self._lock:
            dep = self.state["deployments"].get(p["deployment_id"], {"instances": [], "specs": {}})
            for inst in [i for i in dep["instances"] if str(i.get("revision")) in revs]:
                self.adapter(inst.get("adapter", "process")).stop(inst)
                dep["instances"].remove(inst)
            for r in revs:
                dep.get("specs", {}).pop(r, None)
        self._save_state()
        return {"instances": [{k: v for k, v in i.items() if k in ("id", "url", "revision", "adapter")} for i in dep["instances"]]}

    def job_undeploy(self, job, wd: Path) -> dict[str, Any]:
        dep_id = job["payload"]["deployment_id"]
        with self._lock:
            dep = self.state["deployments"].pop(dep_id, None)
        for inst in (dep or {}).get("instances", []):
            self.adapter(inst.get("adapter", "process")).stop(inst)
        self._save_state()
        return {"stopped": len((dep or {}).get("instances", []))}

    # --- environment preparation & readiness ---------------------------------------
    def job_prepare_env(self, job, wd: Path) -> dict[str, Any]:
        """Fetch + verify the model and build its isolated serving environment ahead of deployment."""
        from . import envs

        p, jid = job["payload"], job["id"]
        model_dir = self.fetch_model(p["model_uri"], p["model_digest"])
        self._log(jid, f"model {p['model_digest'][:19]}… verified\n")
        info = envs.prepare(self.workdir, model_dir, p["model_digest"], log=lambda m: self._log(jid, m + "\n"),
                            timeout_s=int(p.get("timeout_s", 1800)))
        return {k: v for k, v in info.items() if k != "python"} | {"agent": self.name}

    def job_preflight(self, job, wd: Path) -> dict[str, Any]:
        """Check that this machine can run the model *before* deploying it (see services/preflight.py)."""
        from . import envs

        p, jid = job["payload"], job["id"]
        checks: list[dict[str, Any]] = []

        def add(cid: str, category: str, title: str, status: str, detail: str, remediation: str | None = None, **data):
            checks.append({"id": cid, "category": category, "title": title, "status": status, "detail": detail,
                           "remediation": remediation, **({"data": data} if data else {})})
            self._log(jid, f"[{status.upper():4}] {title}: {detail}\n")

        adapter = p.get("adapter", "process")
        serving = p.get("serving") or {}
        replicas = int(p.get("replicas", 1))
        res = p.get("resources") or {}
        caps = detect_capabilities()
        # 1. serving tooling
        if adapter not in caps.get("adapters", []):
            add("adapter", "environment", f"{adapter} adapter", "fail", f"'{adapter}' is not available on agent {self.name}",
                "install Docker/kubectl on this machine, or choose the process adapter / another environment")
        elif adapter == "docker":
            tool = shutil.which("docker") or shutil.which("podman")
            r = subprocess.run([tool, "info", "--format", "{{.ServerVersion}}"], capture_output=True, text=True, timeout=30)
            add("adapter", "environment", "container engine", "pass" if r.returncode == 0 else "fail",
                f"{Path(tool).name} {r.stdout.strip()}" if r.returncode == 0 else (r.stderr.strip()[:300] or "engine not running"),
                None if r.returncode == 0 else "start the Docker daemon (or Podman) and make sure this user may use it")
        elif adapter == "kubernetes":
            r = subprocess.run(["kubectl", "auth", "can-i", "create", "deployments"], capture_output=True, text=True, timeout=30)
            ok = r.returncode == 0 and r.stdout.strip() == "yes"
            add("adapter", "environment", "Kubernetes access", "pass" if ok else "fail",
                "kubectl may create deployments" if ok else (r.stderr.strip() or r.stdout.strip())[:300],
                None if ok else "grant the agent's service account RBAC to manage deployments/services in its namespace")
        else:
            add("adapter", "environment", "process adapter", "pass", f"model servers run as local processes on {self.name}")
        # 2. model artifact
        t0 = time.time()
        try:
            model_dir = self.fetch_model(p["model_uri"], p["model_digest"])
        except Exception as e:  # noqa: BLE001
            add("artifact", "model", "model package", "fail", f"{type(e).__name__}: {e}",
                "re-register the model version; the stored artifact does not match its recorded digest")
            return {"checks": checks, "agent": self.name}
        size_mb = sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file()) / 2**20
        add("artifact", "model", "model package", "pass",
            f"downloaded and SHA-256 verified ({size_mb:.1f} MB) in {time.time() - t0:.1f}s", size_mb=round(size_mb, 2))
        manifest = read_manifest(model_dir)
        # 3. disk
        free_gb = shutil.disk_usage(self.workdir).free / 2**30
        need_gb = max(1.0, size_mb * 3 / 1024)
        add("disk", "environment", "free disk space", "pass" if free_gb >= need_gb else "fail",
            f"{free_gb:.1f} GB free in {self.workdir} (needs ≈{need_gb:.1f} GB)",
            None if free_gb >= need_gb else "free disk space or point the agent workdir at a larger volume", free_gb=round(free_gb, 2))
        # 4. libraries
        isolated = serving.get("environment") == "isolated"
        cmp = envs.compare_libraries((manifest.get("environment") or {}).get("libraries") or {})
        bad = [c for c in cmp if c["status"] in ("missing", "major")]
        drift = [c for c in cmp if c["status"] == "minor"]
        listing = ", ".join(f"{c['library']} {c['installed'] or '—'}≠{c['required']}" for c in (bad + drift)[:6])
        if bad and not isolated:
            add("libraries", "environment", "library compatibility", "fail", f"incompatible libraries: {listing}",
                "deploy with serving.environment='isolated' (Orrery installs the exact versions), install them on the "
                "agent, or use a container image built for this model", libraries=cmp)
        elif bad or drift:
            add("libraries", "environment", "library compatibility", "warn",
                f"versions differ from training: {listing}" + (" — the isolated environment will pin them" if isolated else ""),
                None if isolated else "consider serving.environment='isolated' to pin the training versions", libraries=cmp)
        else:
            add("libraries", "environment", "library compatibility", "pass",
                f"{len(cmp)} libraries match the training environment", libraries=cmp)
        if isolated:
            ready = envs.is_prepared(self.workdir, p["model_digest"])
            add("isolated_env", "environment", "isolated environment", "pass" if ready else "warn",
                "prepared and cached" if ready else "not prepared yet — it will be built during deployment (slower rollout)",
                None if ready else "run 'Prepare environment' first so the rollout does not wait for package installs")
        # 5. accelerators
        gpus = caps.get("gpus") or []
        wants_gpu = bool(res.get("gpu")) or manifest.get("method") == "qlora"
        if wants_gpu and not gpus:
            add("gpu", "environment", "GPU", "fail", "the model/resources require a GPU but none was detected",
                "deploy to an environment whose agent runs on a GPU machine (nvidia-smi must work)")
        elif manifest.get("flavor") == "transformers":
            add("gpu", "environment", "accelerator", "pass" if gpus else "warn",
                ", ".join(gpus) if gpus else "no GPU — text generation will run on CPU (slow for large models)",
                None if gpus else "use a GPU environment for production LLM serving")
        if dry := bool(p.get("dry_run", True)):
            self._dry_run(job, model_dir, manifest, add, replicas, res, isolated)
        return {"checks": checks, "agent": self.name, "dry_run": dry,
                "capabilities": {k: caps.get(k) for k in ("os", "python", "cpu_count", "memory_gb", "gpus", "adapters")}}

    def _dry_run(self, job, model_dir: Path, manifest: dict[str, Any], add, replicas: int, res: dict[str, Any],
                 isolated: bool) -> None:
        """Start a throw-away model server, smoke-test it, measure load time / memory / latency, then stop it."""
        jid = job["id"]
        p = job["payload"]
        spec = {"name": f"preflight-{jid[-8:]}", "revision": 0, "model_digest": p["model_digest"],
                "serving": {**(p.get("serving") or {}), **({"environment": "isolated"} if isolated else {})},
                "model_version": "preflight"}
        if isolated:
            from . import envs

            try:
                envs.prepare(self.workdir, model_dir, p["model_digest"], log=lambda m: self._log(jid, m + "\n"))
            except Exception as e:  # noqa: BLE001
                add("dry_run", "runtime", "dry run", "fail", f"could not prepare isolated environment: {e}",
                    "check network access to the package index or install the libraries on the agent")
                return
        ad = self.adapter("process")
        inst = None
        t0 = time.time()
        try:
            inst = ad.start(spec, model_dir, 0)
            Adapter.wait_ready(inst["url"], float(p.get("ready_timeout_s", 180)), inst, ad)
            load_s = time.time() - t0
            add("load", "runtime", "model loads", "pass", f"runtime ready in {load_s:.1f}s", load_s=round(load_s, 2))
        except Exception as e:  # noqa: BLE001
            add("load", "runtime", "model loads", "fail", f"{type(e).__name__}: {str(e)[:400]}",
                "open the runtime log in the preflight details; usually a missing library or not enough memory")
            if inst:
                ad.stop(inst)
            return
        try:
            example = manifest.get("input_example")
            t1 = time.perf_counter()
            if example:
                self._smoke(inst["url"], example)
                add("smoke", "runtime", "smoke test", "pass",
                    f"input example answered in {(time.perf_counter() - t1) * 1000:.0f} ms")
            else:
                add("smoke", "runtime", "smoke test", "warn", "the model has no input example, so no test prediction ran",
                    "register the model with an input example")
            try:
                self.client.event(jid, "reachability_probe", {"url": inst["url"]})
            except Exception as e:  # noqa: BLE001
                log.debug("probe event failed: %s", e)
            st = ad.stats(inst) or {}
            mem = float(st.get("memory_mb") or 0)
            if mem:
                try:
                    import psutil

                    avail = psutil.virtual_memory().available / 2**20
                except Exception:  # noqa: BLE001
                    avail = 0
                limit = float(res.get("memory_mb") or 0)
                need = mem * replicas
                status, rem = "pass", None
                if limit and mem > limit:
                    status, rem = "fail", f"raise resources.memory_mb above {mem * 1.3:.0f}"
                elif avail and need > avail * 0.9:
                    status, rem = "fail", "reduce replicas or use a machine with more memory"
                elif avail and need > avail * 0.6:
                    status, rem = "warn", "little memory headroom for the requested replicas"
                add("memory", "runtime", "memory fit", status,
                    f"one replica uses ≈{mem:.0f} MB; {replicas} replica(s) need ≈{need:.0f} MB of {avail:.0f} MB available"
                    + (f" (limit {limit:.0f} MB)" if limit else ""), rem, replica_mb=round(mem, 1))
        finally:
            ad.stop(inst)
