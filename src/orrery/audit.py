"""Tamper-evident audit trail.

Every event stores ``hash = sha256(prev_hash || canonical_json(event))``. Altering,
deleting, or reordering any historical row breaks the chain, which
``verify_chain()`` (and ``orrery audit verify``) detects. The chain head is
updated in the same transaction as the insert, under a row lock on PostgreSQL,
so concurrent writers serialise correctly.
"""

from __future__ import annotations

import hashlib
import json
import re
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from .models import AuditChainHead, AuditEvent, new_id, utcnow

GENESIS = "0" * 64
_SECRET_KEYS = re.compile(r"(pass(word)?|secret|token|api[_-]?key|credential|private[_-]?key)", re.I)


@dataclass
class Actor:
    id: str | None
    name: str | None
    type: str = "user"  # user | api_key | agent | system
    session_id: str | None = None
    ip: str | None = None


SYSTEM = Actor(id=None, name="system", type="system")
correlation_id_var: ContextVar[str | None] = ContextVar("correlation_id", default=None)


def redact(value: Any) -> Any:
    """Recursively redact anything that looks like a secret (never store secret values)."""
    if isinstance(value, dict):
        return {k: ("***redacted***" if _SECRET_KEYS.search(str(k)) else redact(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


def diff(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, Any]:
    before, after = redact(before or {}), redact(after or {})
    changed = {}
    for k in sorted(set(before) | set(after)):
        if before.get(k) != after.get(k):
            changed[k] = {"before": before.get(k), "after": after.get(k)}
    return changed


def _utc_naive(ts) -> str:
    """Stable timestamp encoding regardless of whether the DB preserves tz info (SQLite does not)."""
    if ts.tzinfo is not None:
        ts = ts.astimezone(timezone.utc).replace(tzinfo=None)
    return ts.isoformat(timespec="microseconds")


def _canonical(ev: AuditEvent) -> str:
    payload = {
        "id": ev.id,
        "seq": ev.seq,
        "ts": _utc_naive(ev.ts),
        "actor_id": ev.actor_id,
        "actor_type": ev.actor_type,
        "action": ev.action,
        "resource_type": ev.resource_type,
        "resource_id": ev.resource_id,
        "project_id": ev.project_id,
        "result": ev.result,
        "reason": ev.reason,
        "details": ev.details,
        "correlation_id": ev.correlation_id,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _hash(prev: str, ev: AuditEvent) -> str:
    return hashlib.sha256((prev + _canonical(ev)).encode()).hexdigest()


def record(
    db: Session,
    actor: Actor,
    action: str,
    resource_type: str,
    resource_id: str | None = None,
    *,
    project_id: str | None = None,
    result: str = "success",
    reason: str | None = None,
    details: dict[str, Any] | None = None,
) -> AuditEvent:
    """Append an audit event within the caller's transaction (durable on commit)."""
    head = db.execute(select(AuditChainHead).where(AuditChainHead.id == 1).with_for_update()).scalar_one_or_none()
    if head is None:
        head = AuditChainHead(id=1, seq=0, hash=GENESIS)
        db.add(head)
        db.flush()
    ev = AuditEvent(
        id=new_id("aud"),
        seq=head.seq + 1,
        ts=utcnow(),
        actor_id=actor.id,
        actor_name=actor.name,
        actor_type=actor.type,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        project_id=project_id,
        result=result,
        reason=reason,
        details=redact(details or {}),
        ip=actor.ip,
        session_id=actor.session_id,
        correlation_id=correlation_id_var.get(),
        prev_hash=head.hash,
    )
    ev.hash = _hash(head.hash, ev)
    head.seq = ev.seq
    head.hash = ev.hash
    db.add(ev)
    db.flush()
    return ev


def verify_chain(db: Session) -> dict[str, Any]:
    prev = GENESIS
    expected_seq = 1
    count = 0
    for ev in db.execute(select(AuditEvent).order_by(AuditEvent.seq)).scalars():
        if ev.seq != expected_seq:
            return {"valid": False, "checked": count, "broken_at_seq": expected_seq, "reason": "missing event (gap in sequence)"}
        if ev.prev_hash != prev:
            return {"valid": False, "checked": count, "broken_at_seq": ev.seq, "reason": "prev_hash mismatch"}
        if _hash(prev, ev) != ev.hash:
            return {"valid": False, "checked": count, "broken_at_seq": ev.seq, "reason": "content hash mismatch (event altered)"}
        prev = ev.hash
        expected_seq += 1
        count += 1
    head = db.get(AuditChainHead, 1)
    if head is not None and head.hash != prev:
        return {"valid": False, "checked": count, "broken_at_seq": expected_seq, "reason": "chain head mismatch (tail truncated)"}
    return {"valid": True, "checked": count, "head": prev}
