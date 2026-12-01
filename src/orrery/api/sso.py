"""Single sign-on (OpenID Connect) endpoints and identity-provider administration."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, Depends, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import audit
from ..config import get_settings
from ..db import get_db
from ..models import IdentityProvider
from ..services import sso
from .common import SESSION_COOKIE, ApiError, client_ip, current_actor, fetch, require_admin, serialize

router = APIRouter(tags=["auth"])


@router.get("/auth/sso/providers")
def public_providers(db: Session = Depends(get_db, scope="function")):
    """Unauthenticated: what the sign-in page should offer."""
    rows = db.execute(select(IdentityProvider).where(IdentityProvider.enabled.is_(True)).order_by(IdentityProvider.display_name)).scalars()
    return {"providers": [{"name": p.name, "display_name": p.display_name, "login_url": f"/api/v1/auth/sso/{p.name}/login"}
                          for p in rows],
            "local_login": get_settings().local_login}


def _login_error(message: str) -> RedirectResponse:
    return RedirectResponse(f"/login?sso_error={quote(message[:300])}", status_code=302)


@router.get("/auth/sso/{name}/login")
def sso_login(name: str, request: Request, redirect: str = "/", db: Session = Depends(get_db, scope="function")):
    idp = db.execute(select(IdentityProvider).where(IdentityProvider.name == name)).scalar_one_or_none()
    if idp is None or not idp.enabled:
        return _login_error(f"unknown sign-in provider '{name}'")
    try:
        url = sso.begin(db, idp, redirect, str(request.base_url))
    except sso.SSOError as e:
        return _login_error(str(e))
    return RedirectResponse(url, status_code=302)


@router.get("/auth/sso/{name}/callback")
def sso_callback(name: str, request: Request, code: str | None = None, state: str | None = None, error: str | None = None,
                 error_description: str | None = None, db: Session = Depends(get_db, scope="function")):
    from .auth import create_session

    idp = db.execute(select(IdentityProvider).where(IdentityProvider.name == name)).scalar_one_or_none()
    if idp is None:
        return _login_error(f"unknown sign-in provider '{name}'")
    if error:
        return _login_error(f"{idp.display_name}: {error_description or error}")
    if not code or not state:
        return _login_error("the identity provider did not return an authorization code")
    try:
        user, claims, redirect_to = sso.complete(db, idp, code, state)
    except sso.SSOError as e:
        db.commit()  # keep the consumed state deleted
        audit.record(db, audit.Actor(None, f"sso:{name}", "user", ip=client_ip(request)), "auth.login_failed", "identity_provider",
                     idp.id, result="failure", reason=str(e))
        return _login_error(str(e))
    token, ses = create_session(db, user, request)
    audit.record(db, audit.Actor(user.id, user.username, "user", ses.id, client_ip(request)), "auth.login", "user", user.id,
                 details={"method": "sso", "provider": idp.name, "role": user.role})
    s = get_settings()
    resp = RedirectResponse(redirect_to or "/", status_code=302)
    # lax (not strict): the browser arrives here from the identity provider's domain
    resp.set_cookie(SESSION_COOKIE, token, httponly=True, samesite="lax", secure=s.cookie_secure,
                    max_age=s.session_ttl_minutes * 60, path="/")
    return resp


class ProviderIn(BaseModel):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,58}[a-z0-9]$")
    display_name: str
    issuer: str
    client_id: str
    secret_ref: str | None = Field(None, description="secret:// reference holding the client secret")
    scopes: str = "openid profile email"
    claims: dict[str, Any] = Field(default_factory=dict, description="username, email, name, groups, authorize_params")
    group_mappings: list[dict[str, Any]] = Field(default_factory=list, description='[{"group": "…", "role": "admin"} | '
                                                 '{"group": "…", "project_id": "prj_…", "role": "viewer|approver|editor|owner"}]')
    allowed_domains: list[str] = Field(default_factory=list)
    auto_create_users: bool = True
    sync_roles: bool = True
    enabled: bool = True


class ProviderPatch(BaseModel):
    display_name: str | None = None
    issuer: str | None = None
    client_id: str | None = None
    secret_ref: str | None = None
    scopes: str | None = None
    claims: dict[str, Any] | None = None
    group_mappings: list[dict[str, Any]] | None = None
    allowed_domains: list[str] | None = None
    auto_create_users: bool | None = None
    sync_roles: bool | None = None
    enabled: bool | None = None


def _validate(p: IdentityProvider) -> None:
    from ..access import PROJECT_ROLES

    if not p.issuer.startswith(("https://", "http://localhost", "http://127.0.0.1")):
        raise ApiError(400, "insecure_issuer", "the issuer must use https://")
    if p.secret_ref and not p.secret_ref.startswith("secret://"):
        raise ApiError(400, "secret_in_config", "store the client secret as a secret and reference it as secret://<name>")
    if "openid" not in (p.scopes or "").split():
        raise ApiError(400, "invalid_scopes", "scopes must include 'openid'")
    for m in p.group_mappings or []:
        if not m.get("group") or (m.get("role") != "admin" and m.get("role") not in PROJECT_ROLES):
            raise ApiError(400, "invalid_mapping", f"invalid group mapping {m}: role must be admin or a project role")
        if m.get("role") != "admin" and not m.get("project_id"):
            raise ApiError(400, "invalid_mapping", f"project roles need a project_id: {m}")


def _public(p: IdentityProvider) -> dict[str, Any]:
    return serialize(p) | {"redirect_uri": sso.redirect_uri(p)}


@router.get("/identity-providers/presets")
def presets(actor=Depends(current_actor)):
    return [{"key": k, **v} for k, v in sso.PRESETS.items()]


@router.get("/identity-providers")
def list_providers(actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    require_admin(db, actor, "identity provider administration")
    return [_public(p) for p in db.execute(select(IdentityProvider).order_by(IdentityProvider.created_at)).scalars()]


@router.post("/identity-providers", status_code=201)
def create_provider(body: ProviderIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    require_admin(db, actor, "identity provider administration")
    if db.execute(select(IdentityProvider).where(IdentityProvider.name == body.name)).scalar_one_or_none():
        raise ApiError(409, "conflict", f"an identity provider named '{body.name}' exists")
    p = IdentityProvider(**body.model_dump(), created_by=actor.id)
    _validate(p)
    db.add(p)
    db.flush()
    audit.record(db, actor, "identity_provider.created", "identity_provider", p.id,
                 details={"name": p.name, "issuer": p.issuer, "client_id": p.client_id, "mappings": p.group_mappings})
    return _public(p)


@router.patch("/identity-providers/{idp_id}")
def update_provider(idp_id: str, body: ProviderPatch, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    require_admin(db, actor, "identity provider administration")
    p = fetch(db, IdentityProvider, idp_id, "identity provider")
    ch = body.model_dump(exclude_unset=True)
    for k, v in ch.items():
        setattr(p, k, v)
    _validate(p)
    audit.record(db, actor, "identity_provider.updated", "identity_provider", p.id, details=ch)
    return _public(p)


@router.delete("/identity-providers/{idp_id}")
def delete_provider(idp_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    require_admin(db, actor, "identity provider administration")
    p = fetch(db, IdentityProvider, idp_id, "identity provider")
    db.delete(p)
    audit.record(db, actor, "identity_provider.deleted", "identity_provider", idp_id, details={"name": p.name})
    return {"deleted": True, "note": "users created through this provider keep their accounts but can no longer sign in with it"}


@router.post("/identity-providers/{idp_id}/test")
def test_provider(idp_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    require_admin(db, actor, "identity provider administration")
    p = fetch(db, IdentityProvider, idp_id, "identity provider")
    db.commit()
    try:
        return sso.test_provider(p)
    except sso.SSOError as e:
        return {"ok": False, "error": str(e), "redirect_uri": sso.redirect_uri(p)}
