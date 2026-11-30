"""Hugging Face Hub and Kaggle dataset connectors.

Both are ordinary connectors (common contract, ``secret://`` credentials), so they work for one-off imports,
saved data sources and scheduled ingestion alike. Endpoints are configurable for internal mirrors
(``config.endpoint`` / ``HF_ENDPOINT``) and traffic follows the platform proxy rules (``orrery.net``).

Hugging Face (``connector_type="huggingface"``)
    config: {"repo": "scikit-learn/iris", "config": "default", "split": "train", "revision": "main",
             "file": "optional/path/in/repo.csv", "max_rows": 100000}
    secret: an HF access token (only for private or gated datasets)
    Uses the public Dataset Viewer API (``/splits``, ``/parquet``, ``/first-rows``) and reads the auto-converted
    Parquet shards; ``file`` downloads a raw file from the repo instead.

Kaggle (``connector_type="kaggle"``)
    config: {"dataset": "owner/dataset-slug", "file": "optional.csv", "username": "your-kaggle-user",
             "version": optional int, "max_rows": 100000}
    secret: the Kaggle API key (or the whole ``kaggle.json`` content)
    Uses the Kaggle public API (``datasets/list`` and ``datasets/download``); zip archives are read in memory —
    members are never extracted to disk paths.
"""

from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd

from .. import net
from .connectors import FILE_FORMATS, Connector, UnsupportedFormat, read_file, register_connector

DEFAULT_MAX_ROWS = 100_000
DEFAULT_MAX_BYTES = 1024 * 1024 * 1024  # 1 GiB per download


class HubError(Exception):
    pass


def _download(url: str, headers: dict[str, str], max_bytes: int, dest: Path) -> Path:
    with net.client(url).stream("GET", url, headers=headers, timeout=600, follow_redirects=True) as r:
        if r.status_code in (401, 403):
            raise HubError(f"access denied ({r.status_code}) — the dataset may be private/gated or the credential is wrong")
        if r.status_code == 404:
            raise HubError("not found (404) — check the dataset name / file path")
        r.raise_for_status()
        size = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_bytes():
                size += len(chunk)
                if size > max_bytes:
                    raise HubError(f"download exceeds the {max_bytes // 2**20} MiB limit (config.max_bytes)")
                f.write(chunk)
    return dest


def _json(url: str, headers: dict[str, str], params: dict[str, Any] | None = None) -> Any:
    r = net.get(url, headers=headers, params=params, timeout=60, follow_redirects=True)
    if r.status_code in (401, 403):
        raise HubError(f"access denied ({r.status_code}) — the dataset may be private/gated or the credential is wrong")
    if r.status_code == 404:
        raise HubError("dataset not found (404)")
    r.raise_for_status()
    return r.json()


def _fmt_for(name: str) -> str:
    ext = Path(name).suffix.lower()
    if ext not in FILE_FORMATS:
        raise UnsupportedFormat(f"'{name}' is not a supported tabular format ({', '.join(sorted(set(FILE_FORMATS)))})")
    return FILE_FORMATS[ext]


@register_connector("huggingface")
class HuggingFaceConnector(Connector):
    """Hugging Face Hub datasets (Dataset Viewer Parquet shards, or a raw file from the repo)."""

    @property
    def viewer(self) -> str:
        return (self.config.get("endpoint") or os.environ.get("HF_DATASETS_SERVER")
                or "https://datasets-server.huggingface.co").rstrip("/")

    @property
    def hub(self) -> str:
        return (self.config.get("hub_endpoint") or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")

    @property
    def repo(self) -> str:
        repo = (self.config.get("repo") or "").strip().strip("/")
        if repo.startswith(("http://", "https://")):
            repo = repo.split("/datasets/", 1)[-1].split("?")[0].strip("/")
        if not repo or repo.count("/") > 1:
            raise HubError("config.repo must look like 'owner/dataset' (or a single-name dataset)")
        return repo

    def _h(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.secret}"} if self.secret else {}

    def browse(self) -> dict[str, Any]:
        splits = _json(f"{self.viewer}/splits", self._h(), {"dataset": self.repo}).get("splits", [])
        try:
            files = _json(f"{self.viewer}/parquet", self._h(), {"dataset": self.repo}).get("parquet_files", [])
        except Exception:  # noqa: BLE001 - sizes are informative only
            files = []
        sizes: dict[tuple[str, str], int] = {}
        for f in files:
            k = (f.get("config"), f.get("split"))
            sizes[k] = sizes.get(k, 0) + int(f.get("size") or 0)
        return {"provider": "huggingface", "dataset": self.repo,
                "splits": [{"config": s["config"], "split": s["split"], "parquet_bytes": sizes.get((s["config"], s["split"]))}
                           for s in splits]}

    def _pick(self) -> tuple[str, str]:
        cfg, split = self.config.get("config"), self.config.get("split")
        if cfg and split:
            return cfg, split
        splits = self.browse()["splits"]
        if not splits:
            raise HubError("the Dataset Viewer has no splits for this dataset; set config.file to import a raw file")
        cfg = cfg or splits[0]["config"]
        cands = [s for s in splits if s["config"] == cfg]
        names = [s["split"] for s in cands]
        split = split or ("train" if "train" in names else names[0])
        return cfg, split

    def preview(self, n: int = 20) -> dict[str, Any]:
        if self.config.get("file"):
            df = self.read(limit=n)
            return {"columns": list(map(str, df.columns)), "rows": json.loads(df.head(n).to_json(orient="records"))}
        cfg, split = self._pick()
        data = _json(f"{self.viewer}/first-rows", self._h(), {"dataset": self.repo, "config": cfg, "split": split})
        cols = [f["name"] for f in data.get("features", [])]
        return {"columns": cols, "rows": [r["row"] for r in data.get("rows", [])][:n], "config": cfg, "split": split}

    def validate_connection(self) -> None:
        self.browse()

    def read(self, limit: int | None = None) -> pd.DataFrame:
        max_rows = int(limit or self.config.get("max_rows") or DEFAULT_MAX_ROWS)
        max_bytes = int(self.config.get("max_bytes") or DEFAULT_MAX_BYTES)
        with tempfile.TemporaryDirectory() as d:
            if self.config.get("file"):
                path = self.config["file"].lstrip("/")
                rev = quote(str(self.config.get("revision") or "main"), safe="")
                url = f"{self.hub}/datasets/{self.repo}/resolve/{rev}/{quote(path)}"
                local = _download(url, self._h(), max_bytes, Path(d) / Path(path).name)
                return read_file(local, _fmt_for(path)).head(max_rows)
            cfg, split = self._pick()
            files = [f for f in _json(f"{self.viewer}/parquet", self._h(), {"dataset": self.repo}).get("parquet_files", [])
                     if f.get("config") == cfg and f.get("split") == split]
            if not files:
                raise HubError(f"no Parquet shards for config '{cfg}' split '{split}'")
            frames, rows = [], 0
            for i, f in enumerate(sorted(files, key=lambda x: x.get("filename", ""))):
                local = _download(f["url"], self._h(), max_bytes, Path(d) / f"shard-{i}.parquet")
                part = pd.read_parquet(local)
                frames.append(part)
                rows += len(part)
                if rows >= max_rows:
                    break
            return pd.concat(frames, ignore_index=True).head(max_rows)


@register_connector("kaggle")
class KaggleConnector(Connector):
    """Kaggle datasets via the public Kaggle API (owner/dataset-slug)."""

    @property
    def api(self) -> str:
        return (self.config.get("endpoint") or "https://www.kaggle.com/api/v1").rstrip("/")

    @property
    def ref(self) -> str:
        ref = (self.config.get("dataset") or "").strip().strip("/")
        if ref.startswith(("http://", "https://")):
            ref = ref.split("/datasets/", 1)[-1].split("?")[0].strip("/")
        if ref.count("/") != 1:
            raise HubError("config.dataset must look like 'owner/dataset-slug' (as in kaggle.com/datasets/owner/slug)")
        return ref

    def _h(self) -> dict[str, str]:
        username, key = self.config.get("username"), self.secret
        if key and key.strip().startswith("{"):  # whole kaggle.json pasted into the secret
            creds = json.loads(key)
            username, key = creds.get("username", username), creds.get("key")
        if not key:
            return {}
        if not username:
            return {"Authorization": f"Bearer {key}"}  # newer Kaggle API tokens
        return {"Authorization": "Basic " + base64.b64encode(f"{username}:{key}".encode()).decode()}

    def browse(self) -> dict[str, Any]:
        owner, slug = self.ref.split("/")
        data = _json(f"{self.api}/datasets/list/{owner}/{slug}", self._h())
        files = data.get("datasetFiles", data if isinstance(data, list) else [])
        out = []
        for f in files:
            name = f.get("name") or f.get("nameNullable")
            if name:
                out.append({"name": name, "bytes": f.get("totalBytes") or f.get("totalBytesNullable"),
                            "tabular": Path(name).suffix.lower() in FILE_FORMATS})
        return {"provider": "kaggle", "dataset": self.ref, "files": out}

    def validate_connection(self) -> None:
        self.browse()

    def preview(self, n: int = 20) -> dict[str, Any]:
        df = self.read(limit=n)
        return {"columns": list(map(str, df.columns)), "rows": json.loads(df.head(n).to_json(orient="records"))}

    def read(self, limit: int | None = None) -> pd.DataFrame:
        max_rows = int(limit or self.config.get("max_rows") or DEFAULT_MAX_ROWS)
        max_bytes = int(self.config.get("max_bytes") or DEFAULT_MAX_BYTES)
        owner, slug = self.ref.split("/")
        wanted = self.config.get("file")
        url = f"{self.api}/datasets/download/{owner}/{slug}" + (f"/{quote(wanted)}" if wanted else "")
        if self.config.get("version"):
            url += f"?datasetVersionNumber={int(self.config['version'])}"
        with tempfile.TemporaryDirectory() as d:
            local = _download(url, self._h(), max_bytes, Path(d) / "download")
            if zipfile.is_zipfile(local):
                with zipfile.ZipFile(local) as z:
                    members = [m for m in z.infolist() if not m.is_dir()]
                    if wanted:
                        pick = next((m for m in members if m.filename == wanted or Path(m.filename).name == Path(wanted).name), None)
                        if pick is None:
                            raise HubError(f"'{wanted}' not found in the archive; files: {[m.filename for m in members][:20]}")
                    else:
                        tabular = [m for m in members if Path(m.filename).suffix.lower() in FILE_FORMATS]
                        if not tabular:
                            raise UnsupportedFormat(f"no tabular files in this dataset (found: {[m.filename for m in members][:20]})")
                        order = {".csv": 0, ".parquet": 1, ".tsv": 2, ".jsonl": 3, ".json": 4, ".xlsx": 5}
                        pick = sorted(tabular, key=lambda m: (order.get(Path(m.filename).suffix.lower(), 9), -m.file_size))[0]
                    if pick.file_size > max_bytes:
                        raise HubError(f"'{pick.filename}' is larger than the {max_bytes // 2**20} MiB limit")
                    return read_file(io.BytesIO(z.read(pick)), _fmt_for(pick.filename)).head(max_rows)
            if not wanted:
                raise HubError("unexpected (non-zip) response for a whole-dataset download")
            return read_file(local, _fmt_for(wanted)).head(max_rows)
