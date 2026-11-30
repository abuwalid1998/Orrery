"""Backup & restore for single-node installs (SQLite + local artifact store).

* ``backup`` takes an online-consistent SQLite snapshot (sqlite3 backup API — safe while Orrery runs) and
  archives it with the artifact store and the instance secret key (needed to decrypt stored secrets).
* ``restore`` unpacks into a (new) ``ORRERY_HOME`` and rewrites artifact URIs if the home moved.

PostgreSQL / S3 installs should use their native tooling (``pg_dump``/PITR, bucket versioning) instead.
"""

from __future__ import annotations

import json
import sqlite3
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .config import get_settings
from .storage import file_uri_to_path

URI_COLUMNS = [("datasets", "artifact_uri"), ("model_versions", "artifact_uri"), ("training_runs", "artifact_uri"),
               ("training_runs", "code_ref")]


class BackupError(Exception):
    pass


def _sqlite_path(url: str) -> Path:
    if not url.startswith("sqlite:///"):
        raise BackupError("built-in backup supports SQLite installs only; for PostgreSQL use pg_dump / PITR "
                          "and object-store versioning (see docs/DEPLOYMENT.md)")
    return Path(url[len("sqlite:///"):])


def backup(out: Path | None = None, *, home: Path | None = None, database_url: str | None = None,
           artifact_store: str | None = None) -> Path:
    s = get_settings()
    home = Path(home or s.home)
    db_path = _sqlite_path(database_url or s.database_url)
    artifact_store = artifact_store or s.artifact_store
    if not artifact_store.startswith("file:"):
        raise BackupError("artifact store is not local; back it up with your object-store tooling")
    art_root = file_uri_to_path(artifact_store)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(out or Path.cwd() / f"orrery-backup-{stamp}.tar.gz")
    with tempfile.TemporaryDirectory() as d:
        snap = Path(d) / "orrery.db"
        src = sqlite3.connect(str(db_path))
        dst = sqlite3.connect(str(snap))
        with dst:
            src.backup(dst)
        src.close()
        dst.close()
        manifest = {"format": 1, "orrery_version": __version__, "created_at": stamp,
                    "artifact_root_uri": art_root.resolve().as_uri(), "database": "sqlite"}
        (Path(d) / "manifest.json").write_text(json.dumps(manifest, indent=2))
        with tarfile.open(out, "w:gz") as tar:
            tar.add(Path(d) / "manifest.json", arcname="manifest.json")
            tar.add(snap, arcname="orrery.db")
            if (home / "secret.key").exists():
                tar.add(home / "secret.key", arcname="secret.key")
            if art_root.exists():
                tar.add(art_root, arcname="artifacts")
    try:
        out.chmod(0o600)
    except OSError:
        pass
    return out


def restore(archive: Path, force: bool = False, *, home: Path | None = None) -> dict:
    """Restore into ``home`` (default ``ORRERY_HOME``) using the default SQLite + local-artifact layout."""
    home = Path(home or get_settings().home).resolve()
    home.mkdir(parents=True, exist_ok=True)
    db_path = home / "orrery.db"
    if db_path.exists() and not force:
        raise BackupError(f"{db_path} already exists — stop Orrery and pass --force to overwrite")
    with tarfile.open(archive, "r:gz") as tar:
        names = tar.getnames()
        if "manifest.json" not in names or "orrery.db" not in names:
            raise BackupError("not an Orrery backup archive")
        for m in tar.getmembers():
            target = (home / m.name).resolve()
            if home.resolve() not in target.parents and target != home.resolve():
                raise BackupError(f"unsafe path in archive: {m.name}")
            if m.issym() or m.islnk():
                raise BackupError(f"links are not allowed in backups: {m.name}")
        manifest = json.loads(tar.extractfile("manifest.json").read())
        with tempfile.TemporaryDirectory(dir=home) as d:
            try:
                tar.extractall(d, filter="data")
            except TypeError:  # pragma: no cover - Python < 3.12
                tar.extractall(d)  # noqa: S202 - members validated above
            stage = Path(d)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            (stage / "orrery.db").replace(db_path)
            if (stage / "secret.key").exists():
                (stage / "secret.key").replace(home / "secret.key")
            new_root = home / "artifacts"
            if (stage / "artifacts").exists():
                if new_root.exists():
                    import shutil

                    shutil.rmtree(new_root)
                (stage / "artifacts").replace(new_root)
    old_prefix = manifest["artifact_root_uri"].rstrip("/") + "/"
    new_prefix = (home / "artifacts").resolve().as_uri().rstrip("/") + "/"
    rewritten = 0
    if old_prefix != new_prefix:
        con = sqlite3.connect(str(db_path))
        with con:
            for table, col in URI_COLUMNS:
                cur = con.execute(f"UPDATE {table} SET {col} = REPLACE({col}, ?, ?) WHERE {col} LIKE ?",  # noqa: S608
                                  (old_prefix, new_prefix, old_prefix + "%"))
                rewritten += cur.rowcount
        con.close()
    return {"restored_to": str(home), "from_version": manifest["orrery_version"], "uris_rewritten": rewritten}
