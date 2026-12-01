"""Shared API plumbing: authentication, project boundaries, serialisation, errors."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import Depends, HTTPException, Request
from sqlalchemy import inspect, select
from sqlalchemy.orm import Session

from ..audit import Actor
from ..db import get_db
from ..models import Agent, ApiKey, Project, User, UserSession, utcnow
from ..security import AGENT_TOKEN_PREFIX, API_KEY_PREFIX, token_digest

SESSION_COOKIE = "orrery_session"


class ApiError(HTTPException):
    def __init__(self, status: int, code: str, message: str, details: Any = None):
        super().__init__(status_code=status, detail={"code": code, "message": message, "details": details})


def not_found(what: str) -> ApiError:
    return ApiError(404, "not_found", f"{what} not found")


def fetch(db: Session, cls: Any, obj_id: str | None, what: str) -> Any:
    obj = db.get(cls, obj_id) if obj_id else None
    if obj is None:
        raise not_found(what)
    return obj


def serialize(obj: Any, exclude: set[str] | None = None) -> dict[str, Any]:
    exclude = (exclude or set()) | {"password_hash", "token_hash", "key_hash", "ciphertext", "enrollment_token_hash"}
    out: dict[str, Any] = {}
    for attr in inspect(obj).mapper.column_attrs:
        k = attr.key
        if k in exclude:
            continue
        v = getattr(obj, k)
        if isinstance(v, datetime):
            v = v.isoformat()
        out["schema" if k == "schema_" else k] = v
    return out


def client_ip(request: Request) -> str | None:
    fwd = request.headers.get("x-forwarded-for")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else None)


def _bearer(request: Request) -> str | None:
    h = request.headers.get("authorization", "")
    return h[7:].strip() if h.lower().startswith("bearer ") else None


def resolve_principal(request: Request, db: Session, scope: str) -> Actor | None:
    """Session cookie / session bearer token (humans) or API key (applications, CI, SDK)."""
    token = request.cookies.get(SESSION_COOKIE) or _bearer(request)
    if not token or token.startswith(AGENT_TOKEN_PREFIX):
        return None
    digest = token_digest(token)
    if token.startswith(API_KEY_PREFIX):
        key = db.execute(select(ApiKey).where(ApiKey.key_hash == digest, ApiKey.revoked_at.is_(None))).scalar_one_or_none()
        if key is None or scope not in (key.scopes or []):
            return None
        if key.expires_at is not None:
            exp = key.expires_at if key.expires_at.tzinfo else key.expires_at.replace(tzinfo=utcnow().tzinfo)
            if exp < utcnow():
                return None
        key.last_used_at = utcnow()
        a = Actor(id=key.created_by, name=f"api-key:{key.name}", type="api_key", ip=client_ip(request))
        a.api_key_id = key.id  # type: ignore[attr-defined]
        a.api_key_project = key.project_id  # type: ignore[attr-defined]
        return a
    ses = db.execute(select(UserSession).where(UserSession.token_hash == digest)).scalar_one_or_none()
    if ses is None or ses.revoked_at is not None:
        return None
    exp = ses.expires_at if ses.expires_at.tzinfo else ses.expires_at.replace(tzinfo=utcnow().tzinfo)
    if exp < utcnow():
        return None
    user = db.get(User, ses.user_id)
    if user is None or user.status != "active":
        return None
    return Actor(id=user.id, name=user.username, type="user", session_id=ses.id, ip=client_ip(request))


def current_actor(request: Request, db: Session = Depends(get_db, scope="function")) -> Actor:
    actor = resolve_principal(request, db, "management")
    if actor is None:
        raise ApiError(401, "unauthenticated", "authentication required")
    return actor


def current_agent(request: Request, db: Session = Depends(get_db, scope="function")) -> Agent:
    token = _bearer(request)
    if not token or not token.startswith(AGENT_TOKEN_PREFIX):
        raise ApiError(401, "unauthenticated", "agent token required")
    agent = db.execute(select(Agent).where(Agent.token_hash == token_digest(token))).scalar_one_or_none()
    if agent is None or agent.status == "revoked":
        raise ApiError(401, "unauthenticated", "invalid or revoked agent token")
    return agent


def project_for(db: Session, actor: Actor, project_id: str | None, need: str | None = None) -> Project:
    """Enforce project boundaries and role permissions (read | write | approve | manage)."""
    from ..access import NEED_WORDS, default_need, permissions, project_role

    if not project_id:
        raise ApiError(400, "project_required", "project_id is required")
    p = db.get(Project, project_id)
    if p is None:
        raise not_found("project")
    restricted = getattr(actor, "api_key_project", None)
    if restricted and restricted != project_id:
        raise ApiError(403, "forbidden", "this API key is scoped to a different project")
    need = need or default_need()
    role = project_role(db, actor, project_id)
    if role is None:
        raise ApiError(403, "forbidden", "you are not a member of this project")
    if need not in permissions(role):
        raise ApiError(403, "forbidden", f"your role '{role}' cannot {NEED_WORDS.get(need, need)} project '{p.name}'",
                       {"role": role, "required": need})
    return p


def member_project_ids(db: Session, actor: Actor) -> list[str]:
    from ..access import visible_project_ids

    return visible_project_ids(db, actor)


def require_admin(db: Session, actor: Actor, what: str = "this operation") -> None:
    from ..access import is_admin

    if not is_admin(db, actor):
        raise ApiError(403, "forbidden", f"only administrators can perform {what}")
