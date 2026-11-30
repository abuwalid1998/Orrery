"""Database engine & session management (SQLite for localhost, PostgreSQL for enterprise)."""

from __future__ import annotations

import logging
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .config import get_settings


class Base(DeclarativeBase):
    pass


log = logging.getLogger("orrery.db")
SLOW_TX_S = 3.0
SLOW_TRANSACTIONS: list[dict] = []  # diagnostics: write locks held longer than SLOW_TX_S (SQLite)


_PKG = __file__.replace("\\", "/").rsplit("/", 1)[0] + "/"


def _origin() -> str:
    """The innermost Orrery frame outside the database layer that opened the transaction."""
    for fr in reversed(traceback.extract_stack(limit=60)[:-3]):
        f = fr.filename.replace("\\", "/")
        if f.startswith(_PKG) and not f.endswith("/db.py"):
            return f"{f[len(_PKG):]}:{fr.lineno} in {fr.name}"
    return "unknown"


_engine: Engine | None = None
_SessionLocal: sessionmaker | None = None


def get_engine() -> Engine:
    global _engine, _SessionLocal
    if _engine is None:
        url = get_settings().database_url
        kwargs: dict = {"pool_pre_ping": True, "future": True, "pool_size": 20, "max_overflow": 40, "pool_timeout": 15}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
        _engine = create_engine(url, **kwargs)
        if url.startswith("sqlite"):

            @event.listens_for(_engine, "connect")
            def _sqlite_pragmas(dbapi_conn, _):  # pragma: no cover - trivial
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA foreign_keys=ON")
                cur.execute("PRAGMA busy_timeout=30000")
                cur.close()
                # Let SQLAlchemy (not pysqlite) control transactions so we can BEGIN IMMEDIATE below.
                dbapi_conn.isolation_level = None

            @event.listens_for(_engine, "begin")
            def _sqlite_begin_immediate(conn):  # pragma: no cover - trivial
                # Take the write lock up front. A deferred transaction that reads and later writes fails with
                # "database is locked" (no busy wait) if another connection committed in between — a race the
                # control loops, agents and gateway would otherwise hit. Waiting writers honour busy_timeout.
                conn.exec_driver_sql("BEGIN IMMEDIATE")
                conn.info["tx_started"] = time.monotonic()
                conn.info["tx_origin"] = _origin()

            def _tx_end(conn):  # pragma: no cover - diagnostics
                started = conn.info.pop("tx_started", None)
                if started is None:
                    return
                held = time.monotonic() - started
                if held > SLOW_TX_S:
                    origin = conn.info.get("tx_origin")
                    SLOW_TRANSACTIONS.append({"seconds": round(held, 2), "origin": origin})
                    del SLOW_TRANSACTIONS[:-200]
                    log.warning("SQLite write lock held for %.1fs by a transaction opened at %s — other writers "
                                "wait meanwhile; avoid slow work inside transactions", held, origin)

            event.listen(_engine, "commit", _tx_end)
            event.listen(_engine, "rollback", _tx_end)

        _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False, future=True)
    return _engine


def is_postgres() -> bool:
    return get_engine().dialect.name == "postgresql"


def init_db() -> list[str]:
    """Create or upgrade the schema (additive and idempotent; see ``orrery.migrate``)."""
    from .migrate import upgrade

    return upgrade(get_engine())


def reset_engine() -> None:
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None


@contextmanager
def session_scope() -> Iterator[Session]:
    get_engine()
    assert _SessionLocal is not None
    s: Session = _SessionLocal()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


def get_db() -> Iterator[Session]:
    """FastAPI dependency."""
    get_engine()
    assert _SessionLocal is not None
    s: Session = _SessionLocal()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()
