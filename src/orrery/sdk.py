"""Orrery Python SDK — a small, stable client for both application developers and ML engineers.

Application developers::

    from orrery.sdk import Client
    client = Client("https://ml.example.org", api_key="ork_...")
    result = client.predict("customer-risk", {"age": 35, "transactions_30d": 18})
    print(result.outputs, result.model_version)

ML engineers (management API)::

    client = Client("http://localhost:8600", username="admin", password="...")
    ds = client.upload_dataset(project_id, "customers", "customers.csv", target_column="churn")
    run = client.train(project_id, ds["id"], template="gradient_boosting", register_as="churn")
    client.wait_run(run["id"])
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from . import net


class OrreryError(Exception):
    def __init__(self, status: int, code: str, message: str, details: Any = None, request_id: str | None = None):
        super().__init__(f"[{status} {code}] {message}")
        self.status, self.code, self.message, self.details, self.request_id = status, code, message, details, request_id


@dataclass
class Prediction:
    outputs: Any
    model_version: str | None
    request_id: str
    latency_ms: float | None
    revision: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def output(self) -> Any:  # alias used in the BRD example
        return self.outputs


class Client:
    RETRY_STATUS = {429, 502, 503, 504}

    def __init__(self, endpoint: str, api_key: str | None = None, *, username: str | None = None,
                 password: str | None = None, token: str | None = None, timeout: float = 32.0, retries: int = 3,
                 verify: bool | str = True):
        self.endpoint = endpoint.rstrip("/")
        self.retries = retries
        self.http = net.client(self.endpoint, timeout=timeout, verify=verify,
                                 headers={"User-Agent": "orrery-sdk/0.1"})
        self._token = api_key or token
        if username and password and not self._token:
            self.login(username, password)

    # -- plumbing ---------------------------------------------------------------------------
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}"} if self._token else {}

    def _request(self, method: str, path: str, *, retry: bool = False, **kw) -> httpx.Response:
        attempts = self.retries + 1 if retry else 1
        for i in range(attempts):
            try:
                r = self.http.request(method, path, headers=self._headers() | kw.pop("headers", {}), **kw)
            except httpx.TransportError:
                if i + 1 >= attempts:
                    raise
                time.sleep(min(2**i, 8) * (0.5 + random.random()))
                continue
            if r.status_code in self.RETRY_STATUS and i + 1 < attempts:
                time.sleep(min(2**i, 8) * (0.5 + random.random()))
                continue
            if r.status_code >= 400:
                try:
                    e = r.json().get("error", {})
                except ValueError:
                    e = {"code": "http_error", "message": r.text[:300]}
                raise OrreryError(r.status_code, e.get("code", "error"), e.get("message", ""), e.get("details"),
                                  e.get("request_id"))
            return r
        raise RuntimeError("unreachable")

    def _json(self, method: str, path: str, **kw) -> Any:
        return self._request(method, path, **kw).json()

    # -- inference --------------------------------------------------------------------------
    def predict(self, deployment: str, payload: dict[str, Any] | list[dict[str, Any]], request_id: str | None = None
                ) -> Prediction:
        body: dict[str, Any] = {"inputs": payload}
        if request_id:
            body["request_id"] = request_id
        d = self._json("POST", f"/inference/v1/deployments/{deployment}/predict", json=body, retry=True)
        return Prediction(d["outputs"], d.get("model_version"), d.get("request_id"), d.get("latency_ms"),
                          d.get("revision"), d)

    def chat(self, model: str, prompt: str | list[dict[str, Any]], *, system: str | None = None,
             raw: bool = False, **params: Any) -> Any:
        """Call any LLM through the gateway (an LLM connection or a fine-tuned deployment) and return the reply text.

        ``prompt`` is a string or a list of OpenAI-style messages; extra params (max_tokens, temperature, …) pass
        through. ``raw=True`` returns the full OpenAI-format response, including ``orrery`` metadata.
        """
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
        if system:
            messages = [{"role": "system", "content": system}, *messages]
        d = self._json("POST", "/llm/v1/chat/completions", json={"model": model, "messages": messages, **params},
                       retry=True)
        return d if raw else d["choices"][0]["message"]["content"]

    # -- knowledge bases (RAG) ---------------------------------------------------------------
    def create_knowledge_base(self, project_id: str, name: str, **kw: Any) -> dict[str, Any]:
        """kw: embedding={provider, model|dims|connection}, chunking={strategy, chunk_size, overlap, redact_pii},
        store={type: builtin|qdrant|pgvector, url, collection, table, secret_ref}, description, validation."""
        return self._json("POST", "/api/v1/knowledge-bases", json={"project_id": project_id, "name": name, **kw})

    def add_documents(self, kb_id: str, paths: list[str | Path]) -> dict[str, Any]:
        files = [("files", (Path(p).name, Path(p).read_bytes())) for p in paths]
        return self._json("POST", f"/api/v1/knowledge-bases/{kb_id}/documents", files=files)

    def add_text(self, kb_id: str, name: str, text: str, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._json("POST", f"/api/v1/knowledge-bases/{kb_id}/documents/text",
                          json={"name": name, "text": text, "meta": meta or {}})

    def build_knowledge_base(self, kb_id: str, wait: bool = True, timeout: float = 900) -> dict[str, Any]:
        v = self._json("POST", f"/api/v1/knowledge-bases/{kb_id}/build")
        if not wait:
            return v
        return self._wait(lambda: self._json("GET", f"/api/v1/knowledge-bases/{kb_id}/versions/{v['version']}"),
                          lambda x: x["status"] in ("ready", "failed"), timeout, 1.0)

    def search(self, kb_id: str, query: str, top_k: int = 5, mode: str = "hybrid", **kw: Any) -> dict[str, Any]:
        return self._json("POST", f"/api/v1/knowledge-bases/{kb_id}/search",
                          json={"query": query, "top_k": top_k, "mode": mode, **kw})

    def connect_llm(self, kb_id: str, name: str, llm: str, **kw: Any) -> dict[str, Any]:
        """Create a RAG route: chat with `model=name` through /llm/v1 to get grounded answers with citations."""
        return self._json("POST", f"/api/v1/knowledge-bases/{kb_id}/connect", json={"name": name, "llm": llm, **kw})

    def ask(self, rag_route: str, question: str, **params: Any) -> dict[str, Any]:
        """Ask a RAG route. Returns {"answer", "citations", "retrieval", "raw"}."""
        d = self.chat(rag_route, question, raw=True, **params)
        meta = d.get("orrery", {})
        return {"answer": d["choices"][0]["message"]["content"], "citations": meta.get("citations", []),
                "retrieval": meta.get("retrieval"), "raw": d}

    def evaluate_knowledge_base(self, kb_id: str, wait: bool = True, timeout: float = 1800, **kw: Any) -> dict[str, Any]:
        """kw: questions=[{question, expected_answer?, expected_sources?, unanswerable?}] | dataset_id | generate={n, route?},
        rag_route, judge_route, top_k, mode, gates."""
        ev = self._json("POST", f"/api/v1/knowledge-bases/{kb_id}/evaluations", json=kw)
        if not wait:
            return ev
        return self._wait(lambda: self._json("GET", f"/api/v1/kb-evaluations/{ev['id']}"),
                          lambda x: x["status"] in ("passed", "failed", "error"), timeout, 1.0)

    def chat_stream(self, model: str, prompt: str | list[dict[str, Any]], **params: Any):
        """Stream an answer token by token: yields text pieces; the final item is the Orrery summary dict
        (request_id, usage, citations for RAG routes…)."""
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
        with self.http.stream("POST", "/llm/v1/chat/completions", headers=self._headers(),
                              json={"model": model, "messages": messages, "stream": True, **params}) as r:
            if r.status_code >= 400:
                r.read()
                e = r.json().get("error", {})
                raise OrreryError(r.status_code, e.get("code", "error"), e.get("message", ""))
            for line in r.iter_lines():
                if not line.startswith("data:") or line.strip() == "data: [DONE]":
                    continue
                ev = json.loads(line[5:])
                if "error" in ev:
                    raise OrreryError(502, ev["error"].get("code", "stream_error"), ev["error"].get("message", ""))
                if ev.get("orrery"):
                    yield {**ev["orrery"], "usage": ev.get("usage")}
                for ch in ev.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content")
                    if piece:
                        yield piece

    def llm_feedback(self, request_id: str, rating: str | int, comment: str | None = None) -> dict[str, Any]:
        """Record an end user's rating ('up' / 'down' or 1-5) for an answer."""
        return self._json("POST", "/llm/v1/feedback", json={"request_id": request_id, "rating": rating, "comment": comment})

    def add_knowledge_source(self, kb_id: str, type: str, name: str, config: dict[str, Any], **kw: Any) -> dict[str, Any]:  # noqa: A002
        return self._json("POST", f"/api/v1/knowledge-bases/{kb_id}/sources", json={"type": type, "name": name,
                                                                                    "config": config, **kw})

    def refresh_knowledge_base(self, kb_id: str, build: bool = True) -> dict[str, Any]:
        return self._json("POST", f"/api/v1/knowledge-bases/{kb_id}/refresh", json={"build": build})

    def create_llm_connection(self, name: str, provider: str, model: str, **kw: Any) -> dict[str, Any]:
        return self._json("POST", "/api/v1/llm/connections", json={"name": name, "provider": provider, "model": model, **kw})

    def feedback(self, deployment: str, request_id: str, label: Any) -> dict[str, Any]:
        return self._json("POST", f"/inference/v1/deployments/{deployment}/feedback",
                          json={"request_id": request_id, "label": label})

    def health(self, deployment: str) -> dict[str, Any]:
        return self.http.get(f"/inference/v1/deployments/{deployment}/health").json()

    # -- management -------------------------------------------------------------------------
    def login(self, username: str, password: str) -> dict[str, Any]:
        d = self._json("POST", "/api/v1/auth/login", json={"username": username, "password": password})
        self._token = d["token"]
        return d

    def projects(self) -> list[dict[str, Any]]:
        return self._json("GET", "/api/v1/projects")

    def create_project(self, name: str, description: str | None = None, tags: list[str] | None = None) -> dict[str, Any]:
        return self._json("POST", "/api/v1/projects", json={"name": name, "description": description, "tags": tags or []})

    def get_or_create_project(self, name: str, description: str | None = None) -> dict[str, Any]:
        for p in self.projects():
            if p["name"] == name:
                return p
        return self.create_project(name, description)

    def upload_dataset(self, project_id: str, name: str, path: str | Path, *, target_column: str | None = None,
                       description: str | None = None, fmt: str | None = None) -> dict[str, Any]:
        p = Path(path)
        data = {"project_id": project_id, "name": name}
        for k, v in (("target_column", target_column), ("description", description), ("format", fmt)):
            if v:
                data[k] = v
        with open(p, "rb") as f:
            return self._json("POST", "/api/v1/datasets/upload", data=data, files={"file": (p.name, f)})

    def validate(self, dataset_id: str, rules: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        return self._json("POST", f"/api/v1/datasets/{dataset_id}/validate", json={"rules": rules})

    def train(self, project_id: str, dataset_id: str, template: str, **kw) -> dict[str, Any]:
        return self._json("POST", "/api/v1/training-runs",
                          json={"project_id": project_id, "dataset_id": dataset_id, "template": template, **kw})

    def recommend(self, dataset_id: str, target: str | None = None, task_type: str | None = None,
                  environment_id: str | None = None) -> dict[str, Any]:
        """Ask the algorithm advisor what to train on a dataset."""
        return self._json("POST", "/api/v1/training/recommend", json={
            "dataset_id": dataset_id, "target": target, "task_type": task_type, "environment_id": environment_id})

    def run(self, run_id: str) -> dict[str, Any]:
        return self._json("GET", f"/api/v1/training-runs/{run_id}")

    def wait_run(self, run_id: str, timeout: float = 900, poll: float = 1.0) -> dict[str, Any]:
        return self._wait(lambda: self.run(run_id), lambda r: r["status"] in ("succeeded", "failed", "cancelled"),
                          timeout, poll)

    def models(self, project_id: str) -> list[dict[str, Any]]:
        return self._json("GET", "/api/v1/models", params={"project_id": project_id})

    def versions(self, model_id: str) -> list[dict[str, Any]]:
        return self._json("GET", f"/api/v1/models/{model_id}/versions")

    def evaluate(self, model_version_id: str, dataset_id: str, gates: list[dict[str, Any]] | None = None,
                 split: str | None = None) -> dict[str, Any]:
        return self._json("POST", f"/api/v1/model-versions/{model_version_id}/evaluate",
                          json={"dataset_id": dataset_id, "gates": gates or [], "split": split})

    def wait_evaluation(self, eval_id: str, timeout: float = 600) -> dict[str, Any]:
        return self._wait(lambda: self._json("GET", f"/api/v1/evaluations/{eval_id}"),
                          lambda e: e["status"] in ("passed", "failed", "error"), timeout, 1.0)

    def deploy(self, project_id: str, name: str, model_version_id: str, **kw) -> dict[str, Any]:
        return self._json("POST", "/api/v1/deployments",
                          json={"project_id": project_id, "name": name, "model_version_id": model_version_id, **kw})

    def deployment(self, dep_id: str) -> dict[str, Any]:
        return self._json("GET", f"/api/v1/deployments/{dep_id}")

    def wait_deployment(self, dep_id: str, timeout: float = 300, revision: int | None = None) -> dict[str, Any]:
        def done(d):
            if revision is not None:
                rev = next((r for r in d["revisions"] if r["revision"] == revision), None)
                return rev is not None and rev["status"] in ("active", "failed", "superseded")
            return d["status"] in ("running", "failed", "degraded") and d["current_revision"] > 0 or d["status"] == "failed"

        return self._wait(lambda: self.deployment(dep_id), done, timeout, 1.0)

    def scale(self, dep_id: str, replicas: int, reason: str | None = None) -> dict[str, Any]:
        return self._json("POST", f"/api/v1/deployments/{dep_id}/scale", json={"replicas": replicas, "reason": reason})

    def rollback(self, dep_id: str, to_revision: int | None = None, reason: str | None = None) -> dict[str, Any]:
        return self._json("POST", f"/api/v1/deployments/{dep_id}/rollback",
                          json={"to_revision": to_revision, "reason": reason})

    def metrics(self, dep_id: str, window_s: int = 3600) -> dict[str, Any]:
        return self._json("GET", f"/api/v1/deployments/{dep_id}/metrics", params={"window_s": window_s})

    def create_api_key(self, name: str, project_id: str | None = None, scopes: list[str] | None = None) -> dict[str, Any]:
        return self._json("POST", "/api/v1/api-keys",
                          json={"name": name, "project_id": project_id, "scopes": scopes or ["inference"]})

    @staticmethod
    def _wait(fetch, done, timeout: float, poll: float):
        deadline = time.time() + timeout
        while True:
            obj = fetch()
            if done(obj):
                return obj
            if time.time() > deadline:
                raise TimeoutError(json.dumps(obj, default=str)[:500])
            time.sleep(poll)
