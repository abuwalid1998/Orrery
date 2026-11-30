"""Connector / adapter architecture for data ingestion (spec §3.2 "Data connector design").

"Any format" is delivered through pluggable connectors that all honour one contract.
New connectors register themselves with ``@register_connector("name")``.
"""

from __future__ import annotations

import io
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import pandas as pd

from .profiling import infer_schema, profile_dataframe

FILE_FORMATS = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".tab": "tsv",
    ".json": "json",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".parquet": "parquet",
    ".pq": "parquet",
    ".avro": "avro",
    ".orc": "orc",
    ".xlsx": "excel",
    ".xls": "excel",
    ".txt": "text",
    ".feather": "feather",
}
SUPPORTED_FORMATS = sorted(set(FILE_FORMATS.values()))


class UnsupportedFormat(Exception):
    pass


def detect_format(filename: str, explicit: str | None = None) -> str:
    if explicit:
        if explicit not in SUPPORTED_FORMATS:
            raise UnsupportedFormat(f"format '{explicit}' is not supported; supported: {', '.join(SUPPORTED_FORMATS)}")
        return explicit
    ext = Path(filename).suffix.lower()
    if ext not in FILE_FORMATS:
        raise UnsupportedFormat(
            f"cannot infer a supported format from extension '{ext or '(none)'}'; supported: {', '.join(SUPPORTED_FORMATS)}"
        )
    return FILE_FORMATS[ext]


def read_file(source: str | Path | io.BytesIO, fmt: str, options: dict[str, Any] | None = None) -> pd.DataFrame:
    o = dict(options or {})
    if fmt == "csv":
        return pd.read_csv(source, **o)
    if fmt == "tsv":
        return pd.read_csv(source, sep="\t", **o)
    if fmt == "json":
        try:
            return pd.read_json(source, **o)
        except ValueError:
            if hasattr(source, "seek"):
                source.seek(0)
            return pd.read_json(source, lines=True, **o)
    if fmt == "jsonl":
        return pd.read_json(source, lines=True, **o)
    if fmt == "parquet":
        return pd.read_parquet(source, **o)
    if fmt == "feather":
        return pd.read_feather(source, **o)
    if fmt == "orc":
        return pd.read_orc(source, **o)
    if fmt == "excel":
        return pd.read_excel(source, **o)
    if fmt == "avro":
        try:
            import fastavro  # optional
        except ImportError as e:  # pragma: no cover
            raise UnsupportedFormat("Avro support requires `pip install fastavro`") from e
        fh = open(source, "rb") if isinstance(source, (str, Path)) else source
        return pd.DataFrame.from_records(list(fastavro.reader(fh)))
    if fmt == "text":
        if isinstance(source, (str, Path)):
            lines = Path(source).read_text(errors="replace").splitlines()
        else:
            lines = source.read().decode(errors="replace").splitlines()
        return pd.DataFrame({"text": lines})
    raise UnsupportedFormat(fmt)


class Connector(ABC):
    """Common contract every connector must implement."""

    name: str = "base"
    supports_incremental: bool = False

    def __init__(self, config: dict[str, Any], secret: str | None = None):
        self.config = config
        self.secret = secret

    @abstractmethod
    def validate_connection(self) -> None: ...

    @abstractmethod
    def read(self, limit: int | None = None) -> pd.DataFrame: ...

    def discover_schema(self) -> dict[str, Any]:
        return infer_schema(self.read(limit=500))

    def read_incremental(self, cursor: Any) -> tuple[pd.DataFrame, Any]:
        raise NotImplementedError(f"connector '{self.name}' does not support incremental reads")

    def profile(self) -> dict[str, Any]:
        return profile_dataframe(self.read(limit=10_000))

    def health_check(self) -> dict[str, Any]:
        try:
            self.validate_connection()
            return {"healthy": True}
        except Exception as e:  # noqa: BLE001
            return {"healthy": False, "error": str(e)}

    def close(self) -> None:  # noqa: B027 - optional hook
        pass


CONNECTORS: dict[str, type[Connector]] = {}


def register_connector(name: str):
    def deco(cls: type[Connector]) -> type[Connector]:
        cls.name = name
        CONNECTORS[name] = cls
        return cls

    return deco


def get_connector(name: str, config: dict[str, Any], secret: str | None = None) -> Connector:
    if name not in CONNECTORS:
        raise UnsupportedFormat(f"unknown connector '{name}'; available: {', '.join(sorted(CONNECTORS))}")
    return CONNECTORS[name](config, secret)


@register_connector("file")
class FileConnector(Connector):
    """Reads a file from a path visible to the control plane (file share / mounted volume)."""

    def validate_connection(self) -> None:
        p = Path(self.config["path"])
        if not p.exists():
            raise FileNotFoundError(str(p))

    def read(self, limit=None) -> pd.DataFrame:
        fmt = detect_format(self.config["path"], self.config.get("format"))
        df = read_file(self.config["path"], fmt, self.config.get("options"))
        return df.head(limit) if limit else df


@register_connector("sql")
class SQLConnector(Connector):
    """Any SQLAlchemy-supported relational database (PostgreSQL, MySQL, SQL Server, Oracle, SQLite…).

    config: {"url": "postgresql+psycopg://user@host/db", "query": "...", or "table": "...",
             "incremental_column": "updated_at"}
    The password is injected from the secret store, never stored in config.
    """

    supports_incremental = True

    def _engine(self):
        from sqlalchemy import create_engine
        from sqlalchemy.engine import make_url

        url = make_url(self.config["url"])
        if self.secret:
            url = url.set(password=self.secret)
        return create_engine(url)

    def _query(self) -> str:
        if self.config.get("query"):
            return self.config["query"]
        table = self.config["table"]
        if not table.replace("_", "").replace(".", "").isalnum():
            raise ValueError("invalid table name")
        return f"SELECT * FROM {table}"

    def validate_connection(self) -> None:
        from sqlalchemy import text

        with self._engine().connect() as c:
            c.execute(text("SELECT 1"))

    def read(self, limit=None) -> pd.DataFrame:
        df = pd.read_sql(self._query(), self._engine())
        return df.head(limit) if limit else df

    def read_incremental(self, cursor):
        col = self.config.get("incremental_column")
        if not col:
            raise NotImplementedError("set config.incremental_column to enable incremental ingestion")
        df = self.read()
        if cursor is not None:
            df = df[df[col] > cursor]
        new_cursor = df[col].max() if len(df) else cursor
        return df, (new_cursor.isoformat() if hasattr(new_cursor, "isoformat") else new_cursor)


@register_connector("http")
class HTTPConnector(Connector):
    """Pull a CSV/JSON/Parquet file from an HTTP(S) endpoint (e.g. an upstream pipeline export)."""

    def _fetch(self) -> bytes:
        from .. import net

        headers = {"Authorization": f"Bearer {self.secret}"} if self.secret else {}
        r = net.get(self.config["url"], headers=headers, timeout=60, follow_redirects=True)
        r.raise_for_status()
        return r.content

    def validate_connection(self) -> None:
        self._fetch()

    def read(self, limit=None) -> pd.DataFrame:
        fmt = detect_format(self.config["url"].split("?")[0], self.config.get("format"))
        df = read_file(io.BytesIO(self._fetch()), fmt, self.config.get("options"))
        return df.head(limit) if limit else df


@register_connector("s3")
class S3Connector(Connector):
    """Object storage (S3, MinIO, Ceph…). config: {"bucket","key","endpoint_url","access_key_id"}."""

    def _client(self):
        import boto3

        return boto3.client(
            "s3",
            endpoint_url=self.config.get("endpoint_url"),
            aws_access_key_id=self.config.get("access_key_id"),
            aws_secret_access_key=self.secret,
        )

    def validate_connection(self) -> None:
        self._client().head_object(Bucket=self.config["bucket"], Key=self.config["key"])

    def read(self, limit=None) -> pd.DataFrame:
        obj = self._client().get_object(Bucket=self.config["bucket"], Key=self.config["key"])
        fmt = detect_format(self.config["key"], self.config.get("format"))
        df = read_file(io.BytesIO(obj["Body"].read()), fmt, self.config.get("options"))
        return df.head(limit) if limit else df


from . import hub  # noqa: E402,F401  (registers the huggingface and kaggle connectors)
