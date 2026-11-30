"""Agent → Control Plane client. All traffic is outbound HTTPS initiated by the agent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from .. import __version__


class ControlPlaneClient:
    def __init__(self, base_url: str, token: str | None = None, verify: bool | str = True, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.http = httpx.Client(base_url=self.base_url, timeout=timeout, verify=verify,
                                 headers={"User-Agent": f"orrery-agent/{__version__}"})

    def _h(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def register(self, enrollment_token: str, name: str, info: dict[str, Any]) -> dict[str, Any]:
        r = self.http.post("/api/v1/agents/register",
                           json={"enrollment_token": enrollment_token, "name": name, **info})
        r.raise_for_status()
        data = r.json()
        self.token = data["agent_token"]
        return data

    def heartbeat(self, payload: dict[str, Any]) -> dict[str, Any]:
        r = self.http.post("/api/v1/agent/heartbeat", json=payload, headers=self._h())
        r.raise_for_status()
        return r.json()

    def claim(self) -> dict[str, Any] | None:
        r = self.http.post("/api/v1/agent/jobs/claim", headers=self._h())
        r.raise_for_status()
        return r.json().get("job")

    def log(self, job_id: str, text: str) -> dict[str, Any]:
        r = self.http.post(f"/api/v1/agent/jobs/{job_id}/log", json={"text": text}, headers=self._h())
        r.raise_for_status()
        return r.json()

    def event(self, job_id: str, kind: str, payload: dict[str, Any]) -> None:
        r = self.http.post(f"/api/v1/agent/jobs/{job_id}/event", json={"kind": kind, "payload": payload}, headers=self._h())
        r.raise_for_status()

    def complete(self, job_id: str, result: dict[str, Any]) -> None:
        r = self.http.post(f"/api/v1/agent/jobs/{job_id}/complete", json={"result": result}, headers=self._h())
        r.raise_for_status()

    def fail(self, job_id: str, error: str, result: dict[str, Any] | None = None) -> None:
        r = self.http.post(f"/api/v1/agent/jobs/{job_id}/fail", json={"error": error[-8000:], "result": result or {}},
                           headers=self._h())
        r.raise_for_status()

    def download(self, uri: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self.http.stream("GET", "/api/v1/agent/artifacts", params={"uri": uri}, headers=self._h(), timeout=600) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        return dest

    def upload(self, path: Path, kind: str, job_id: str) -> dict[str, Any]:
        with open(path, "rb") as f:
            r = self.http.post("/api/v1/agent/artifacts", headers=self._h(), timeout=600,
                               data={"kind": kind, "job_id": job_id}, files={"file": (path.name, f)})
        r.raise_for_status()
        return r.json()
