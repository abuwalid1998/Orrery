"""Dataset ingestion, versioning, profiling and the mandatory validation gate."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .. import audit
from ..config import get_settings
from ..data.connectors import detect_format, get_connector, read_file
from ..data.profiling import infer_schema, profile_dataframe
from ..data.validation import FAIL, PASS_WITH_WARNINGS, default_ruleset, ruleset_version, run_validation
from ..models import Dataset, DataSource, ValidationRun
from ..secrets_store import resolve_secret
from ..storage import get_store, sha256_file


class DataError(Exception):
    def __init__(self, message: str, report: dict[str, Any] | None = None):
        super().__init__(message)
        self.report = report


def next_version(db: Session, project_id: str, name: str) -> int:
    v = db.execute(select(func.max(Dataset.version)).where(Dataset.project_id == project_id, Dataset.name == name)).scalar()
    return int(v or 0) + 1


def snapshot(db: Session, *, project_id: str, name: str, df: pd.DataFrame, original_format: str, actor: audit.Actor,
             source_id: str | None = None, target_column: str | None = None, lineage: dict[str, Any] | None = None,
             description: str | None = None) -> Dataset:
    """Persist an immutable, content-addressed Parquet snapshot as a new dataset version."""
    if df.columns.duplicated().any():
        raise DataError("dataset has duplicate column names")
    df.columns = [str(c) for c in df.columns]
    schema, profile = infer_schema(df), profile_dataframe(df)  # CPU-heavy work happens before taking DB locks
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "data.parquet"
        df.to_parquet(p, index=False)
        digest = sha256_file(p)
        size = p.stat().st_size
        version = next_version(db, project_id, name)
        uri = get_store().put_file(f"datasets/{project_id}/{name}/v{version}-{digest[7:19]}.parquet", p)
    ds = Dataset(project_id=project_id, name=name, version=version, source_id=source_id, original_format=original_format,
                 artifact_uri=uri, digest=digest, schema_=schema, profile=profile,
                 row_count=len(df), size_bytes=size, target_column=target_column, lineage=lineage or {},
                 description=description, created_by=actor.id)
    db.add(ds)
    db.flush()
    audit.record(db, actor, "dataset.created", "dataset", ds.id, project_id=project_id,
                 details={"name": name, "version": version, "rows": len(df), "digest": digest, "format": original_format})
    return ds


def ingest_upload(db: Session, *, project_id: str, name: str, filename: str, content: bytes, actor: audit.Actor,
                  fmt: str | None = None, options: dict[str, Any] | None = None, target_column: str | None = None,
                  description: str | None = None) -> Dataset:
    try:
        f = detect_format(filename, fmt)
        df = read_file(io.BytesIO(content), f, options)
    except Exception as e:  # noqa: BLE001
        from ..data.validation import unreadable_report

        report = unreadable_report(f"could not read '{filename}': {e}")
        audit.record(db, actor, "dataset.ingest_failed", "dataset", None, project_id=project_id, result="failure",
                     details={"name": name, "filename": filename, "error": str(e)[:300]})
        raise DataError(f"could not read '{filename}': {e}", report) from e
    if df.empty and len(df.columns) == 0:
        from ..data.validation import unreadable_report

        raise DataError("file contains no data", unreadable_report("file parsed but contains no columns or rows"))
    if target_column and target_column not in df.columns:
        raise DataError(f"target column '{target_column}' not found; columns: {list(df.columns)[:30]}")
    from ..storage import sha256_bytes

    return snapshot(db, project_id=project_id, name=name, df=df, original_format=f, actor=actor,
                    target_column=target_column, description=description,
                    lineage={"origin": "upload", "filename": filename, "original_digest": sha256_bytes(content)})


def ingest_source(db: Session, source: DataSource, actor: audit.Actor, name: str | None = None,
                  target_column: str | None = None) -> Dataset:
    secret = resolve_secret(db, source.secret_ref, source.project_id) if source.secret_ref else None
    conn = get_connector(source.connector_type, source.config, secret)
    try:
        cursor = (source.refresh or {}).get("cursor")
        if conn.supports_incremental and source.config.get("incremental_column"):
            df, new_cursor = conn.read_incremental(cursor)
            source.refresh = {**(source.refresh or {}), "cursor": new_cursor}
        else:
            df = conn.read()
    finally:
        conn.close()
    return snapshot(db, project_id=source.project_id, name=name or source.name, df=df,
                    original_format=source.connector_type, actor=actor, source_id=source.id, target_column=target_column,
                    lineage={"origin": "connector", "source_id": source.id, "connector": source.connector_type})


def load_frame(ds: Dataset) -> pd.DataFrame:
    store = get_store()
    with tempfile.TemporaryDirectory() as d:
        return pd.read_parquet(store.get_file(ds.artifact_uri, Path(d) / "data.parquet"))


def validate(db: Session, ds: Dataset, actor: audit.Actor, rules: list[dict[str, Any]] | None = None) -> ValidationRun:
    df = load_frame(ds)
    rules = rules or default_ruleset(df, ds.target_column)
    report = run_validation(df, rules)
    vr = ValidationRun(dataset_id=ds.id, ruleset=rules, ruleset_version=ruleset_version(rules), status=report["status"],
                       report=report, created_by=actor.id)
    db.add(vr)
    ds.validation_status = report["status"]
    db.flush()
    audit.record(db, actor, "dataset.validated", "dataset", ds.id, project_id=ds.project_id,
                 result="failure" if report["status"] == FAIL else "success",
                 details={"validation_run": vr.id, "status": report["status"], "summary": report["summary"]})
    return vr


def latest_validation(db: Session, dataset_id: str) -> ValidationRun | None:
    return db.execute(select(ValidationRun).where(ValidationRun.dataset_id == dataset_id)
                      .order_by(ValidationRun.created_at.desc()).limit(1)).scalar_one_or_none()


def require_valid(db: Session, ds: Dataset, actor: audit.Actor, *, operation: str, allow_warnings: bool = False,
                  reason: str | None = None) -> bool:
    """Enforce the validation gate. Returns True when a warning override was used (and audited)."""
    vr = latest_validation(db, ds.id)
    if vr is None:
        vr = validate(db, ds, actor)
    if vr.status == FAIL:
        raise DataError(f"dataset {ds.name} v{ds.version} failed validation; {operation} is blocked", vr.report)
    if vr.status == PASS_WITH_WARNINGS:
        if not allow_warnings:
            raise DataError(
                f"dataset {ds.name} v{ds.version} passed with warnings; set allow_warnings=true (with a reason) to proceed",
                vr.report)
        if not get_settings().allow_warning_override:
            raise DataError("policy forbids proceeding on validation warnings", vr.report)
        audit.record(db, actor, "validation.override", "dataset", ds.id, project_id=ds.project_id,
                     reason=reason or "not provided", details={"operation": operation, "validation_run": vr.id})
        return True
    return False
