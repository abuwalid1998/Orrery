"""Authentication, sessions, users and API keys (FR-AUTH-01..04)."""

from __future__ import annotations

from datetime import timedelta

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import audit
from ..config import get_settings
from ..db import get_db
from ..models import ApiKey, User, UserSession, utcnow
from ..security import LoginThrottle, hash_password, new_api_key, new_token, token_digest, verify_password
from .common import (
    SESSION_COOKIE,
    ApiError,
    client_ip,
    current_actor,
    not_found,
    project_for,
    require_admin,
    serialize,
)

router = APIRouter(tags=["auth"])
throttle = LoginThrottle(max_attempts=get_settings().login_max_attempts)


class LoginIn(BaseModel):
    username: str
    password: str


class UserIn(BaseModel):
    username: str = Field(min_length=2, max_length=120)
    password: str = Field(min_length=8)
    display_name: str | None = None
    email: str | None = None
    role: str = "user"


class PasswordIn(BaseModel):
    current_password: str
    new_password: str = Field(min_length=8)


class ApiKeyIn(BaseModel):
    name: str
    project_id: str | None = None
    scopes: list[str] = Field(default_factory=lambda: ["inference"])
    expires_in_days: int | None = Field(None, ge=1, le=3650, description="optional expiry; rotate before it lapses")


def create_session(db: Session, user: User, request: Request) -> tuple[str, UserSession]:
    token = new_token()
    ses = UserSession(user_id=user.id, token_hash=token_digest(token), ip=client_ip(request),
                      user_agent=(request.headers.get("user-agent") or "")[:400],
                      expires_at=utcnow() + timedelta(minutes=get_settings().session_ttl_minutes))
    db.add(ses)
    db.flush()
    return token, ses


@router.post("/auth/login")
def login(body: LoginIn, request: Request, response: Response, db: Session = Depends(get_db, scope="function")):
    key = f"{body.username.lower()}|{client_ip(request)}"
    if throttle.blocked(key):
        raise ApiError(429, "too_many_attempts", "too many failed logins; try again in a few minutes")
    mode = get_settings().local_login
    if mode == "disabled":
        raise ApiError(403, "local_login_disabled", "password sign-in is disabled; use single sign-on")
    user = db.execute(select(User).where(User.username == body.username)).scalar_one_or_none()
    if user is not None and user.auth_provider and user.auth_provider != "local":
        raise ApiError(403, "use_sso", f"this account signs in with single sign-on ({user.auth_provider})")
    if user is None or user.status != "active" or not verify_password(user.password_hash, body.password):
        throttle.fail(key)
        audit.record(db, audit.Actor(user.id if user else None, body.username, "user", ip=client_ip(request)),
                     "auth.login_failed", "user", user.id if user else None, result="failure")
        db.commit()
        raise ApiError(401, "invalid_credentials", "invalid username or password")
    throttle.reset(key)
    if mode == "admins_only" and (user.role or "user") != "admin":
        raise ApiError(403, "local_login_disabled", "password sign-in is limited to administrators; use single sign-on")
    user.last_login_at = utcnow()
    token, ses = create_session(db, user, request)
    actor = audit.Actor(user.id, user.username, "user", ses.id, client_ip(request))
    audit.record(db, actor, "auth.login", "user", user.id)
    s = get_settings()
    response.set_cookie(SESSION_COOKIE, token, httponly=True, samesite="strict", secure=s.cookie_secure,
                        max_age=s.session_ttl_minutes * 60, path="/")
    return {"token": token, "expires_at": ses.expires_at.isoformat(), "user": serialize(user)}


@router.post("/auth/logout")
def logout(response: Response, actor: audit.Actor = Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    if actor.session_id:
        ses = db.get(UserSession, actor.session_id)
        if ses:
            ses.revoked_at = utcnow()
    audit.record(db, actor, "auth.logout", "user", actor.id)
    response.delete_cookie(SESSION_COOKIE, path="/")
    return {"ok": True}


@router.get("/auth/me")
def me(actor: audit.Actor = Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    from ..access import permissions, project_role, visible_project_ids

    user = db.get(User, actor.id) if actor.id else None
    roles = {pid: project_role(db, actor, pid) for pid in visible_project_ids(db, actor)}
    return {"user": serialize(user) if user else None, "actor_type": actor.type, "session_id": actor.session_id,
            "role": (user.role or "user") if user else None,
            "projects": {pid: {"role": r, "permissions": sorted(permissions(r))} for pid, r in roles.items()}}


@router.post("/auth/password")
def change_password(body: PasswordIn, actor: audit.Actor = Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    user = db.get(User, actor.id)
    if user is None or not verify_password(user.password_hash, body.current_password):
        raise ApiError(400, "invalid_credentials", "current password is incorrect")
    user.password_hash = hash_password(body.new_password)
    for s in db.execute(select(UserSession).where(UserSession.user_id == user.id, UserSession.revoked_at.is_(None),
                                                  UserSession.id != actor.session_id)).scalars():
        s.revoked_at = utcnow()
    audit.record(db, actor, "auth.password_changed", "user", user.id, details={"other_sessions_revoked": True})
    return {"ok": True}


@router.get("/auth/sessions")
def sessions(actor: audit.Actor = Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    rows = db.execute(select(UserSession).where(UserSession.user_id == actor.id).order_by(UserSession.created_at.desc())
                      .limit(50)).scalars()
    return [serialize(s) | {"current": s.id == actor.session_id} for s in rows]


@router.delete("/auth/sessions/{session_id}")
def revoke_session(session_id: str, actor: audit.Actor = Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    s = db.get(UserSession, session_id)
    if s is None or s.user_id != actor.id:
        raise not_found("session")
    s.revoked_at = utcnow()
    audit.record(db, actor, "auth.session_revoked", "session", session_id)
    return {"ok": True}


@router.get("/users")
def list_users(actor: audit.Actor = Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    from ..access import is_admin

    rows = db.execute(select(User).order_by(User.created_at)).scalars()
    if is_admin(db, actor):
        return [serialize(u) for u in rows]
    # everyone may look people up to add them to projects, without account details
    return [{"id": u.id, "username": u.username, "display_name": u.display_name} for u in rows if u.status == "active"]


@router.post("/users", status_code=201)
def create_user(body: UserIn, actor: audit.Actor = Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    require_admin(db, actor, "user management")
    if body.role not in ("admin", "user"):
        raise ApiError(400, "invalid_role", "role must be admin or user")
    if db.execute(select(User).where(User.username == body.username)).scalar_one_or_none():
        raise ApiError(409, "conflict", "username already exists")
    u = User(username=body.username, password_hash=hash_password(body.password), display_name=body.display_name,
             email=body.email, role=body.role)
    db.add(u)
    db.flush()
    audit.record(db, actor, "user.created", "user", u.id, details={"username": u.username, "role": u.role})
    return serialize(u)


class UserPatch(BaseModel):
    role: str | None = Field(None, description="admin | user")
    status: str | None = Field(None, description="active | disabled")
    display_name: str | None = None
    email: str | None = None


@router.patch("/users/{user_id}")
def patch_user(user_id: str, body: UserPatch, actor: audit.Actor = Depends(current_actor),
               db: Session = Depends(get_db, scope="function")):
    require_admin(db, actor, "user management")
    u = db.get(User, user_id)
    if u is None:
        raise not_found("user")
    ch = body.model_dump(exclude_none=True)
    if "role" in ch and ch["role"] not in ("admin", "user"):
        raise ApiError(400, "invalid_role", "role must be admin or user")
    if "status" in ch and ch["status"] not in ("active", "disabled"):
        raise ApiError(400, "invalid_status", "status must be active or disabled")
    demoting = (ch.get("role") == "user" or ch.get("status") == "disabled") and (u.role or "user") == "admin"
    if demoting:
        admins = db.execute(select(User).where(User.role == "admin", User.status == "active", User.id != u.id)).first()
        if admins is None:
            raise ApiError(409, "last_admin", "keep at least one active administrator")
    before = {k: getattr(u, k) for k in ch}
    for k, v in ch.items():
        setattr(u, k, v)
    if ch.get("status") == "disabled":
        for s_ in db.execute(select(UserSession).where(UserSession.user_id == u.id, UserSession.revoked_at.is_(None))).scalars():
            s_.revoked_at = utcnow()
    audit.record(db, actor, "user.updated", "user", u.id, details={"before": before, "after": ch, "username": u.username})
    return serialize(u)


@router.get("/api-keys")
def list_keys(actor: audit.Actor = Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    return [serialize(k) for k in db.execute(select(ApiKey).where(ApiKey.created_by == actor.id)
                                             .order_by(ApiKey.created_at.desc())).scalars()]


@router.post("/api-keys", status_code=201)
def create_key(body: ApiKeyIn, actor: audit.Actor = Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    bad = set(body.scopes) - {"inference", "management"}
    if bad:
        raise ApiError(400, "invalid_scope", f"unknown scopes {sorted(bad)}")
    if body.project_id:
        project_for(db, actor, body.project_id)
    key, prefix, digest = new_api_key()
    k = ApiKey(name=body.name, prefix=prefix, key_hash=digest, project_id=body.project_id, scopes=body.scopes,
               created_by=actor.id,
               expires_at=utcnow() + timedelta(days=body.expires_in_days) if body.expires_in_days else None)
    db.add(k)
    db.flush()
    audit.record(db, actor, "api_key.created", "api_key", k.id, project_id=body.project_id,
                 details={"name": body.name, "scopes": body.scopes, "prefix": prefix,
                          "expires_at": k.expires_at.isoformat() if k.expires_at else None})
    return serialize(k) | {"key": key, "note": "Store this key now — it is shown only once."}


@router.delete("/api-keys/{key_id}")
def revoke_key(key_id: str, actor: audit.Actor = Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    k = db.get(ApiKey, key_id)
    if k is None or k.created_by != actor.id:
        raise not_found("api key")
    k.revoked_at = utcnow()
    audit.record(db, actor, "api_key.revoked", "api_key", k.id, project_id=k.project_id)
    return {"ok": True}


@router.post("/api-keys/{key_id}/rotate", status_code=201)
def rotate_key(key_id: str, actor: audit.Actor = Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    old = db.get(ApiKey, key_id)
    if old is None or old.created_by != actor.id or old.revoked_at:
        raise not_found("api key")
    old.revoked_at = utcnow()
    key, prefix, digest = new_api_key()
    lifetime = (old.expires_at - old.created_at) if old.expires_at and old.created_at else None
    k = ApiKey(name=old.name, prefix=prefix, key_hash=digest, project_id=old.project_id, scopes=old.scopes,
               created_by=actor.id, expires_at=utcnow() + lifetime if lifetime else None)
    db.add(k)
    db.flush()
    audit.record(db, actor, "api_key.rotated", "api_key", k.id, project_id=k.project_id, details={"replaces": old.id})
    return serialize(k) | {"key": key, "note": "Store this key now — it is shown only once."}
