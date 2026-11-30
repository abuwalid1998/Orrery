"""Hugging Face & Kaggle imports (against local fakes of their public APIs) and the Getting Started flow."""

import base64
import http.server
import io
import json
import threading
import zipfile
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from orrery.sdk import Client, OrreryError

LOANS = pd.DataFrame({"amount": [1000.0 + i * 37 for i in range(60)], "term": [12, 24, 36] * 20,
                      "grade": ["A", "B", "C", "D"] * 15, "defaulted": ["no", "yes", "no", "no", "yes", "no"] * 10})
HF_TOKEN, KAGGLE_AUTH = "hf_test_secret", "Basic " + base64.b64encode(b"kaggle-user:kaggle-key").decode()


def _parquet(df: pd.DataFrame) -> bytes:
    b = io.BytesIO()
    df.to_parquet(b, index=False)
    return b.getvalue()


def _zip(files: dict[str, bytes]) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
    return b.getvalue()


class _Fake:
    """One local server playing both the HF Dataset Viewer/Hub and the Kaggle API."""

    def __init__(self):
        fake = self
        self.seen_auth: list[str | None] = []

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body: bytes, ctype="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                u = urlparse(self.path)
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                auth = self.headers.get("Authorization")
                fake.seen_auth.append(auth)
                base = f"http://127.0.0.1:{fake.port}"
                ds = q.get("dataset", "")
                if ds == "acme/gated" and auth != f"Bearer {HF_TOKEN}":
                    return self._send(401, b'{"error":"gated"}')
                if u.path == "/splits":
                    if ds not in ("acme/loans", "acme/gated"):
                        return self._send(404, b'{"error":"not found"}')
                    return self._send(200, json.dumps({"splits": [
                        {"dataset": ds, "config": "default", "split": s} for s in ("train", "test")]}).encode())
                if u.path == "/parquet":
                    return self._send(200, json.dumps({"parquet_files": [
                        {"dataset": ds, "config": "default", "split": "train", "url": f"{base}/files/train-0.parquet",
                         "filename": "0000.parquet", "size": 1234},
                        {"dataset": ds, "config": "default", "split": "train", "url": f"{base}/files/train-1.parquet",
                         "filename": "0001.parquet", "size": 1234},
                        {"dataset": ds, "config": "default", "split": "test", "url": f"{base}/files/test-0.parquet",
                         "filename": "0000.parquet", "size": 99}]}).encode())
                if u.path == "/first-rows":
                    return self._send(200, json.dumps({"features": [{"name": c} for c in LOANS.columns],
                                                       "rows": [{"row_idx": i, "row": r} for i, r in
                                                                enumerate(LOANS.head(5).to_dict(orient="records"))]}).encode())
                if u.path == "/files/train-0.parquet":
                    return self._send(200, _parquet(LOANS.iloc[:40]), "application/octet-stream")
                if u.path == "/files/train-1.parquet":
                    return self._send(200, _parquet(LOANS.iloc[40:]), "application/octet-stream")
                if u.path == "/files/test-0.parquet":
                    return self._send(200, _parquet(LOANS.iloc[:12]), "application/octet-stream")
                if u.path == "/datasets/acme/loans/resolve/main/raw/loans.csv":
                    return self._send(200, LOANS.to_csv(index=False).encode(), "text/csv")
                # ---- Kaggle
                if u.path.startswith("/api/v1/") and auth != KAGGLE_AUTH:
                    return self._send(401, b'{"message":"Unauthenticated"}')
                if u.path == "/api/v1/datasets/list/owner/loans":
                    return self._send(200, json.dumps({"datasetFiles": [
                        {"name": "loans.csv", "totalBytes": 2000}, {"name": "extra.parquet", "totalBytes": 900},
                        {"name": "NOTES.md", "totalBytes": 10}]}).encode())
                if u.path == "/api/v1/datasets/download/owner/loans":
                    return self._send(200, _zip({"NOTES.md": b"# notes", "loans.csv": LOANS.to_csv(index=False).encode(),
                                                 "extra.parquet": _parquet(LOANS.head(7))}), "application/zip")
                if u.path == "/api/v1/datasets/download/owner/loans/extra.parquet":
                    return self._send(200, _zip({"extra.parquet": _parquet(LOANS.head(7))}), "application/zip")
                if u.path == "/api/v1/datasets/download/owner/images":
                    return self._send(200, _zip({"cat.png": b"\x89PNG", "dog.png": b"\x89PNG"}), "application/zip")
                return self._send(404, b'{"error":"not found"}')

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.port}"


@pytest.fixture(scope="module")
def fake():
    f = _Fake()
    yield f
    f.server.shutdown()


@pytest.fixture(scope="module")
def project(client):
    return client.create_project("imports-and-guide", "hub imports + getting started")["id"]


def test_sample_catalog_and_import(client, project):
    cat = client._json("GET", "/api/v1/samples")
    keys = {s["key"] for s in cat}
    assert {"breast-cancer", "credit-risk", "iris", "wine", "diabetes"} <= keys
    bc = next(s for s in cat if s["key"] == "breast-cancer")
    assert bc["rows"] == 569 and bc["target"] == "diagnosis" and "mean_radius" in bc["example"]
    ds = client._json("POST", "/api/v1/samples/breast-cancer/import", json={"project_id": project})
    assert ds["row_count"] == 569 and ds["target_column"] == "diagnosis" and ds["lineage"]["origin"] == "sample"
    assert ds["validation_status"] in ("PASS", "PASS_WITH_WARNINGS")


def test_huggingface_browse_preview_and_import(client, project, fake):
    cfg = {"repo": "acme/loans", "endpoint": fake.url, "hub_endpoint": fake.url}
    b = client._json("POST", "/api/v1/datasets/import/browse", json={"project_id": project, "provider": "huggingface", "config": cfg})
    assert [s["split"] for s in b["splits"]] == ["train", "test"] and b["splits"][0]["parquet_bytes"] == 2468
    pv = client._json("POST", "/api/v1/datasets/import/preview", json={"project_id": project, "provider": "huggingface", "config": cfg})
    assert pv["columns"] == list(LOANS.columns) and len(pv["rows"]) == 5
    ds = client._json("POST", "/api/v1/datasets/import", json={"project_id": project, "provider": "huggingface",
                                                               "config": cfg, "name": "hf-loans", "target_column": "defaulted"})
    assert ds["row_count"] == 60  # two train shards concatenated
    assert ds["lineage"]["provider"] == "huggingface" and ds["lineage"]["reference"] == "acme/loans"
    test = client._json("POST", "/api/v1/datasets/import", json={"project_id": project, "provider": "huggingface",
                                                                 "config": {**cfg, "split": "test"}, "name": "hf-loans-test"})
    assert test["row_count"] == 12
    raw = client._json("POST", "/api/v1/datasets/import", json={"project_id": project, "provider": "huggingface",
                                                                "config": {**cfg, "file": "raw/loans.csv"}, "name": "hf-raw"})
    assert raw["row_count"] == 60 and raw["original_format"] == "huggingface"
    srcs = client._json("GET", "/api/v1/data-sources", params={"project_id": project})
    assert any(s["connector_type"] == "huggingface" for s in srcs)  # saved: re-runnable & schedulable


def test_huggingface_gated_dataset_needs_token(client, project, fake):
    cfg = {"repo": "acme/gated", "endpoint": fake.url}
    with pytest.raises(OrreryError) as e:
        client._json("POST", "/api/v1/datasets/import/browse", json={"project_id": project, "provider": "huggingface", "config": cfg})
    assert e.value.code == "import_failed" and "access denied" in e.value.message
    b = client._json("POST", "/api/v1/datasets/import/browse",
                     json={"project_id": project, "provider": "huggingface", "config": cfg, "token": HF_TOKEN})
    assert b["secret_ref"] == "secret://huggingface-token" and b["splits"]
    secrets = client._json("GET", "/api/v1/secrets", params={"project_id": project})
    assert any(s["name"] == "huggingface-token" for s in secrets) and HF_TOKEN not in json.dumps(secrets)
    ds = client._json("POST", "/api/v1/datasets/import", json={"project_id": project, "provider": "huggingface",
                                                               "config": cfg, "secret_ref": b["secret_ref"], "name": "gated"})
    assert ds["row_count"] == 60
    assert f"Bearer {HF_TOKEN}" in fake.seen_auth


def test_kaggle_browse_and_import(client, project, fake):
    cfg = {"dataset": "https://www.kaggle.com/datasets/owner/loans", "username": "kaggle-user", "endpoint": f"{fake.url}/api/v1"}
    b = client._json("POST", "/api/v1/datasets/import/browse",
                     json={"project_id": project, "provider": "kaggle", "config": cfg, "token": "kaggle-key"})
    assert b["dataset"] == "owner/loans" and [f["tabular"] for f in b["files"]] == [True, True, False]
    ds = client._json("POST", "/api/v1/datasets/import", json={"project_id": project, "provider": "kaggle", "config": cfg,
                                                               "secret_ref": b["secret_ref"], "name": "kg-loans",
                                                               "target_column": "defaulted"})
    assert ds["row_count"] == 60  # CSV preferred among tabular members; markdown ignored
    one = client._json("POST", "/api/v1/datasets/import", json={"project_id": project, "provider": "kaggle",
                                                                "config": {**cfg, "file": "extra.parquet"},
                                                                "secret_ref": b["secret_ref"], "name": "kg-extra"})
    assert one["row_count"] == 7
    with pytest.raises(OrreryError) as e:
        client._json("POST", "/api/v1/datasets/import", json={"project_id": project, "provider": "kaggle",
                                                              "config": {**cfg, "dataset": "owner/images"},
                                                              "secret_ref": b["secret_ref"], "name": "imgs"})
    assert "no tabular files" in e.value.message
    with pytest.raises(OrreryError) as e:
        client._json("POST", "/api/v1/datasets/import/browse",
                     json={"project_id": project, "provider": "kaggle", "config": {**cfg, "username": "wrong"},
                           "secret_ref": b["secret_ref"]})
    assert "access denied" in e.value.message


def test_getting_started_flow_end_to_end(client, project):
    """Exactly what the in-app guide does: sample → validate → train → gate → deploy → call."""
    sample = next(s for s in client._json("GET", "/api/v1/samples") if s["key"] == "iris")
    ds = client._json("POST", "/api/v1/samples/iris/import", json={"project_id": project, "name": "iris"})
    run = client.wait_run(client.train(project, ds["id"], sample["recommended_template"], task_type=sample["task_type"],
                                       register_as="iris-model", experiment="getting-started",
                                       allow_warnings=ds["validation_status"] == "PASS_WITH_WARNINGS",
                                       override_reason="getting started guide")["id"], timeout=300)
    assert run["status"] == "succeeded"
    ev = client.wait_evaluation(client._json("POST", f"/api/v1/model-versions/{run['model_version_id']}/evaluate",
                                             json={"dataset_id": ds["id"], "gates": [sample["suggested_gate"]],
                                                   "allow_warnings": True})["id"])
    assert ev["status"] == "passed"
    dep = client.wait_deployment(client.deploy(project, "iris", run["model_version_id"])["id"])
    assert dep["status"] == "running"
    key = client.create_api_key("guide", project)["key"]
    res = Client(client.endpoint, api_key=key).predict("iris", sample["example"])
    assert res.outputs["prediction"] in ("setosa", "versicolor", "virginica")
