"""Artifact storage abstraction: local filesystem (localhost) or S3/MinIO (enterprise).

Artifacts are written once and never overwritten (FR-REG-07). Keys embed the
content digest so an accidental re-upload can never mutate an existing version.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from abc import ABC, abstractmethod
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

from .config import get_settings

CHUNK = 1024 * 1024


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def file_uri_to_path(uri: str) -> Path:
    """Inverse of ``Path.as_uri()`` that works for POSIX (/data/x) and Windows (C:\\data\\x) paths."""
    u = urlparse(uri)
    path = url2pathname(unquote(u.path))
    if u.netloc and u.netloc not in ("", "localhost"):
        path = f"//{u.netloc}{path}"  # UNC share: file://server/share/x
    return Path(path)


class ArtifactExists(Exception):
    pass


class ArtifactStore(ABC):
    scheme: str

    @abstractmethod
    def put_file(self, key: str, src: str | Path, *, overwrite: bool = False) -> str: ...

    @abstractmethod
    def get_file(self, uri: str, dest: str | Path) -> Path: ...

    @abstractmethod
    def exists(self, uri: str) -> bool: ...

    @abstractmethod
    def delete(self, uri: str) -> None: ...

    def put_bytes(self, key: str, data: bytes, *, overwrite: bool = False) -> str:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            return self.put_file(key, tmp_path, overwrite=overwrite)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def read_bytes(self, uri: str) -> bytes:
        with tempfile.TemporaryDirectory() as d:
            p = self.get_file(uri, Path(d) / "blob")
            return p.read_bytes()


class LocalArtifactStore(ArtifactStore):
    scheme = "file"

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, uri_or_key: str) -> Path:
        if uri_or_key.startswith("file:"):
            p = file_uri_to_path(uri_or_key)
        else:
            p = self.root / uri_or_key
        p = p.resolve()
        if self.root.resolve() not in p.parents and p != self.root.resolve():
            raise ValueError("artifact path escapes the store root")
        return p

    def put_file(self, key: str, src, *, overwrite=False) -> str:
        dest = self._path(key)
        if dest.exists() and not overwrite:
            raise ArtifactExists(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        return dest.resolve().as_uri()

    def get_file(self, uri, dest) -> Path:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self._path(uri), dest)
        return dest

    def local_path(self, uri: str) -> Path:
        return self._path(uri)

    def exists(self, uri) -> bool:
        return self._path(uri).exists()

    def delete(self, uri) -> None:
        self._path(uri).unlink(missing_ok=True)


class S3ArtifactStore(ArtifactStore):
    scheme = "s3"

    def __init__(self, bucket: str, prefix: str = ""):
        import boto3  # optional dependency: pip install orrery[s3]

        s = get_settings()
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.client = boto3.client("s3", endpoint_url=s.s3_endpoint_url, region_name=s.s3_region)
        try:
            self.client.head_bucket(Bucket=bucket)
        except Exception:
            self.client.create_bucket(Bucket=bucket)

    def _key(self, uri_or_key: str) -> str:
        if uri_or_key.startswith("s3://"):
            return urlparse(uri_or_key).path.lstrip("/")
        return f"{self.prefix}/{uri_or_key}".lstrip("/")

    def put_file(self, key, src, *, overwrite=False) -> str:
        k = self._key(key)
        if not overwrite and self.exists(f"s3://{self.bucket}/{k}"):
            raise ArtifactExists(key)
        self.client.upload_file(str(src), self.bucket, k, ExtraArgs={"ServerSideEncryption": "AES256"})
        return f"s3://{self.bucket}/{k}"

    def get_file(self, uri, dest) -> Path:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(self.bucket, self._key(uri), str(dest))
        return dest

    def exists(self, uri) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=self._key(uri))
            return True
        except Exception:
            return False

    def delete(self, uri) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=self._key(uri))


@lru_cache
def get_store() -> ArtifactStore:
    url = get_settings().artifact_store
    parsed = urlparse(url)
    if parsed.scheme == "s3":
        return S3ArtifactStore(parsed.netloc, parsed.path)
    if parsed.scheme in ("file", "") or (len(parsed.scheme) == 1 and url[1:3] in (":\\", ":/")):  # C:\path
        return LocalArtifactStore(file_uri_to_path(url) if parsed.scheme == "file" else Path(url))
    raise ValueError(f"Unsupported artifact store: {url}")
