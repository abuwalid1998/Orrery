"""Additive, idempotent schema migration.

Orrery only ever *adds* to its schema between releases (new tables, new nullable columns), so upgrades
are applied automatically at start-up on both SQLite and PostgreSQL:

* missing tables are created;
* missing columns are added as nullable (existing rows read as NULL, and code treats NULL as "unset");
* nothing is ever dropped, renamed or narrowed — destructive changes would require an explicit,
  documented migration step.

Each upgrade that changes the schema is recorded in ``schema_version`` and in the audit trail.
"""

from __future__ import annotations

import logging

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from . import __version__
from .db import Base

log = logging.getLogger("orrery.migrate")


def _quote(engine: Engine, name: str) -> str:
    return engine.dialect.identifier_preparer.quote(name)


def plan(engine: Engine) -> list[str]:
    """Return the DDL statements needed to bring the live schema up to the models (no side effects)."""
    insp = inspect(engine)
    existing = set(insp.get_table_names())
    stmts: list[str] = []
    for table in Base.metadata.sorted_tables:
        if table.name not in existing:
            continue  # created by create_all()
        have = {c["name"] for c in insp.get_columns(table.name)}
        for col in table.columns:
            if col.name in have:
                continue
            ddl_type = col.type.compile(dialect=engine.dialect)
            stmts.append(f"ALTER TABLE {_quote(engine, table.name)} ADD COLUMN {_quote(engine, col.name)} {ddl_type}")
    return stmts


def upgrade(engine: Engine) -> list[str]:
    """Create missing tables, add missing columns, and record the upgrade. Returns the applied changes."""
    from . import models  # noqa: F401  (register tables)

    before = set(inspect(engine).get_table_names())
    Base.metadata.create_all(engine)
    created = sorted(set(inspect(engine).get_table_names()) - before)
    stmts = plan(engine)
    with engine.begin() as conn:
        for s in stmts:
            log.warning("schema upgrade: %s", s)
            conn.execute(text(s))
    changes = [f"create table {t}" for t in created] + stmts
    fresh = not before  # brand-new database: nothing to report as an upgrade
    from sqlalchemy.orm import Session

    from . import audit
    from .models import SchemaVersion

    if fresh or changes:
        with Session(engine) as db, db.begin():
            if fresh:
                db.add(SchemaVersion(app_version=__version__, changes=["initial schema"]))
            else:
                db.add(SchemaVersion(app_version=__version__, changes=changes))
                audit.record(db, audit.SYSTEM, "schema.upgraded", "database", None,
                             details={"app_version": __version__, "changes": changes})
    return changes
