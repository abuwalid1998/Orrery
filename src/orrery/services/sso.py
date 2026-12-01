"""Single sign-on with OpenID Connect (authorization code flow + PKCE).

Works with any OIDC provider: Microsoft Entra ID (Azure AD), Okta, ADFS 2016+, Keycloak, Ping, Auth0, Google…

    issuer      e.g. https://login.microsoftonline.com/<tenant-id>/v2.0  ·  https://<org>.okta.com
                https://adfs.example.com/adfs  ·  https://keycloak.example.com/realms/<realm>
    redirect    <ORRERY_PUBLIC_URL>/api/v1/auth/sso/<name>/callback   (register this at the provider)

Security: state (CSRF) + nonce (replay) + PKCE S256; the ID token signature is verified against the provider's JWKS
(cached, refreshed on key rotation) with issuer, audience, expiry and nonce checks; login state is single-use and
expires after 10 minutes. Group/role claims map to Orrery roles at every login.
"""

from __future__ import annotations

import base64
import hashlib
import secrets
import threading
import time
from datetime import timedelta
from typing import Any
from urllib.parse import urlencode

import httpx
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from .. import audit, net
from ..config import get_settings
from ..models import IdentityProvider, Project, ProjectMember, SSOState, User, utcnow

DEFAULT_CLAIMS = {"username": "preferred_username", "email": "email", "name": "name", "groups": "groups"}
PRESETS = {
    "entra": {"title": "Microsoft Entra ID (Azure AD)", "issuer": "https://login.microsoftonline.com/<tenant-id>/v2.0",
              "claims": {"username": "preferred_username", "groups": "roles"},
              "note": "Register an app (Web), add the redirect URI, create a client secret, and define App roles "
                      "(assign them to groups); roles arrive in the 'roles' claim. Group object IDs in the 'groups' "
                      "claim also work but are capped at 200 per token."},
    "okta": {"title": "Okta", "issuer": "https://<your-org>.okta.com/oauth2/default",
             "claims": {"username": "preferred_username", "groups": "groups"},
             "note": "Create an OIDC Web app; add a 'groups' claim to the authorization server's ID token."},
    "adfs": {"title": "ADFS", "issuer": "https://<adfs-host>/adfs",
             "claims": {"username": "upn", "groups": "group"},
             "note": "Application group → Server application + Web API; issue 'upn' and 'group' claims."},
    "keycloak": {"title": "Keycloak", "issuer": "https://<host>/realms/<realm>",
                 "claims": {"username": "preferred_username", "groups": "groups"},
                 "note": "Confidential OpenID client; add a 'groups' mapper to the ID token."},
    "google": {"title": "Google Workspace", "issuer": "https://accounts.google.com",
               "claims": {"username": "email", "groups": "groups"},
               "note": "Google does not send groups; map roles manually or restrict by allowed domains."},
}
STATE_TTL = timedelta(minutes=10)
_cache: dict[str, tuple[float, Any]] = {}
_lock = threading.Lock()


class SSOError(Exception):
    pass


def _get_json(url: str, ttl: float = 3600, force: bool = False) -> dict[str, Any]:
    with _lock:
        hit = _cache.get(url)
        if hit and not force and time.time() - hit[0] < ttl:
            return hit[1]
    try:
        r = net.get(url, timeout=15)
    except httpx.HTTPError as e:
        raise SSOError(f"cannot reach the identity provider ({type(e).__name__}) at {url}") from e
    if r.status_code != 200:
        raise SSOError(f"identity provider returned HTTP {r.status_code} for {url}")
    data = r.json()
    with _lock:
        _cache[url] = (time.time(), data)
    return data


def discovery(idp: IdentityProvider, force: bool = False) -> dict[str, Any]:
    doc = _get_json(idp.issuer.rstrip("/") + "/.well-known/openid-configuration", force=force)
    for k in ("authorization_endpoint", "token_endpoint", "jwks_uri", "issuer"):
        if not doc.get(k):
            raise SSOError(f"discovery document is missing '{k}'")
    return doc


def redirect_uri(idp: IdentityProvider, base_url: str | None = None) -> str:
    """Callback URL. ORRERY_PUBLIC_URL wins when set; otherwise the address the browser used (the IdP only accepts
    redirect URIs registered with it, so a spoofed Host header cannot redirect the code anywhere else)."""
    import os

    base = get_settings().public_url if os.environ.get("ORRERY_PUBLIC_URL") or not base_url else base_url
    return f"{base.rstrip('/')}/api/v1/auth/sso/{idp.name}/callback"


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def begin(db: Session, idp: IdentityProvider, redirect_to: str = "/", base_url: str | None = None) -> str:
    """Create single-use login state and return the provider's authorization URL."""
    if not idp.enabled:
        raise SSOError("this identity provider is disabled")
    doc = discovery(idp)
    db.execute(delete(SSOState).where(SSOState.created_at < utcnow() - STATE_TTL))
    state, nonce, verifier = secrets.token_urlsafe(32), secrets.token_urlsafe(24), secrets.token_urlsafe(64)
    if not redirect_to.startswith("/") or redirect_to.startswith("//"):
        redirect_to = "/"  # never redirect off-site after login
    callback = redirect_uri(idp, base_url)
    db.add(SSOState(state=state, provider_id=idp.id, nonce=nonce, code_verifier=verifier, redirect_to=redirect_to[:300],
                    redirect_uri=callback))
    params = {"response_type": "code", "client_id": idp.client_id, "redirect_uri": callback,
              "scope": idp.scopes or "openid profile email", "state": state, "nonce": nonce,
              "code_challenge": _b64(hashlib.sha256(verifier.encode()).digest()), "code_challenge_method": "S256",
              **((idp.claims or {}).get("authorize_params") or {})}
    sep = "&" if "?" in doc["authorization_endpoint"] else "?"
    return doc["authorization_endpoint"] + sep + urlencode(params)


def _verify_id_token(idp: IdentityProvider, doc: dict[str, Any], id_token: str, nonce: str) -> dict[str, Any]:
    import jwt

    try:
        header = jwt.get_unverified_header(id_token)
    except jwt.PyJWTError as e:
        raise SSOError(f"malformed ID token: {e}") from e
    alg = header.get("alg", "")
    if alg in ("none", "") or alg.startswith("HS"):
        raise SSOError(f"refusing ID token signed with '{alg or 'none'}'")
    kid = header.get("kid")

    def find_key(force: bool):
        keys = _get_json(doc["jwks_uri"], force=force).get("keys", [])
        cands = [k for k in keys if (kid is None or k.get("kid") == kid) and k.get("use", "sig") == "sig"]
        return cands[0] if cands else None

    jwk = find_key(False) or find_key(True)  # refresh once on key rotation
    if jwk is None:
        raise SSOError("the ID token was signed with an unknown key")
    try:
        key = jwt.PyJWK(jwk).key
        claims = jwt.decode(id_token, key=key, algorithms=[alg], audience=idp.client_id, issuer=doc["issuer"],
                            leeway=60, options={"require": ["exp", "iat", "sub", "aud", "iss"]})
    except jwt.PyJWTError as e:
        raise SSOError(f"ID token rejected: {e}") from e
    if claims.get("nonce") != nonce:
        raise SSOError("ID token nonce mismatch (possible replay)")
    return claims


def complete(db: Session, idp: IdentityProvider, code: str, state: str) -> tuple[User, dict[str, Any], str]:
    st = db.get(SSOState, state)
    if st is None or st.provider_id != idp.id:
        raise SSOError("unknown or already-used login state; start the sign-in again")
    created = st.created_at if st.created_at.tzinfo else st.created_at.replace(tzinfo=utcnow().tzinfo)
    redirect_to, nonce, verifier, callback = st.redirect_to, st.nonce, st.code_verifier, st.redirect_uri or redirect_uri(idp)
    db.delete(st)
    if utcnow() - created > STATE_TTL:
        raise SSOError("the sign-in took too long; start again")
    doc = discovery(idp)
    from ..secrets_store import resolve_secret

    secret = resolve_secret(db, idp.secret_ref) if idp.secret_ref else None
    form = {"grant_type": "authorization_code", "code": code, "redirect_uri": callback, "client_id": idp.client_id,
            "code_verifier": verifier}
    if secret:
        form["client_secret"] = secret
    db.commit()  # no transaction held during the token exchange
    try:
        r = net.post(doc["token_endpoint"], data=form, headers={"Accept": "application/json"}, timeout=20)
    except httpx.HTTPError as e:
        raise SSOError(f"cannot reach the token endpoint ({type(e).__name__})") from e
    if r.status_code != 200:
        try:
            msg = r.json().get("error_description") or r.json().get("error")
        except ValueError:
            msg = r.text[:200]
        raise SSOError(f"the identity provider rejected the login: {msg}")
    tok = r.json()
    if not tok.get("id_token"):
        raise SSOError("the token response has no id_token (is the 'openid' scope enabled?)")
    claims = _verify_id_token(idp, doc, tok["id_token"], nonce)
    user = provision(db, idp, claims)
    return user, claims, redirect_to


def _claim(claims: dict[str, Any], name: str | None) -> Any:
    if not name:
        return None
    cur: Any = claims
    for part in name.split("."):  # nested claims, e.g. realm_access.roles (Keycloak)
        cur = cur.get(part) if isinstance(cur, dict) else None
    return cur


def provision(db: Session, idp: IdentityProvider, claims: dict[str, Any]) -> User:
    c = {**DEFAULT_CLAIMS, **{k: v for k, v in (idp.claims or {}).items() if k in DEFAULT_CLAIMS}}
    sub = str(claims["sub"])
    email = _claim(claims, c["email"]) or claims.get("email") or claims.get("upn")
    username = str(_claim(claims, c["username"]) or email or claims.get("upn") or sub)
    name = _claim(claims, c["name"]) or username
    groups = _claim(claims, c["groups"]) or []
    groups = [str(g) for g in (groups if isinstance(groups, list) else [groups])]
    if idp.allowed_domains:
        domain = (email or username).rsplit("@", 1)[-1].lower() if "@" in (email or username) else ""
        if domain not in [d.lower() for d in idp.allowed_domains]:
            raise SSOError(f"accounts from '{domain or 'unknown domain'}' are not allowed to sign in")
    user = db.execute(select(User).where(User.auth_provider == idp.name, User.external_id == sub)).scalar_one_or_none()
    if user is None:
        if not idp.auto_create_users:
            raise SSOError("your account has not been provisioned in Orrery; ask an administrator")
        taken = db.execute(select(User).where(User.username == username)).scalar_one_or_none()
        final = username if taken is None else f"{idp.name}:{username}"  # never take over an existing local account
        user = User(username=final[:120], display_name=str(name)[:200], email=email, auth_provider=idp.name,
                    external_id=sub, password_hash="!sso", role="user")
        db.add(user)
        db.flush()
        audit.record(db, audit.SYSTEM, "user.provisioned", "user", user.id,
                     details={"username": user.username, "provider": idp.name})
    if user.status != "active":
        raise SSOError("your Orrery account is disabled")
    user.display_name, user.email, user.last_login_at = str(name)[:200], email or user.email, utcnow()
    if idp.sync_roles:
        apply_group_mappings(db, idp, user, groups)
    return user


def apply_group_mappings(db: Session, idp: IdentityProvider, user: User, groups: list[str]) -> dict[str, Any]:
    """Map IdP groups/roles to Orrery: [{"group": "...", "role": "admin"} | {"group", "project_id", "role"}]."""
    from ..access import PROJECT_ROLES

    rank = {r: i for i, r in enumerate(("viewer", "approver", "editor", "owner"))}
    gs = set(groups)
    wanted: dict[str, str] = {}
    admin = False
    for m in idp.group_mappings or []:
        if m.get("group") not in gs:
            continue
        if m.get("role") == "admin" and not m.get("project_id"):
            admin = True
        elif m.get("project_id") and m.get("role") in PROJECT_ROLES and db.get(Project, m["project_id"]):
            cur = wanted.get(m["project_id"])
            if cur is None or rank[m["role"]] > rank[cur]:
                wanted[m["project_id"]] = m["role"]
    before_role = user.role or "user"
    user.role = "admin" if admin else "user"
    if before_role != user.role:
        audit.record(db, audit.SYSTEM, "user.role_changed", "user", user.id,
                     details={"from": before_role, "to": user.role, "source": f"sso:{idp.name}"})
    source = f"sso:{idp.name}"
    for m in db.execute(select(ProjectMember).where(ProjectMember.user_id == user.id)).scalars():
        if m.project_id in wanted:
            if m.source == source:
                m.role = wanted.pop(m.project_id)
            else:
                wanted.pop(m.project_id)  # a manually granted membership is left as the admin set it
        elif m.source == source:
            db.delete(m)  # group membership was removed at the provider
    for pid, role in wanted.items():
        db.add(ProjectMember(project_id=pid, user_id=user.id, role=role, source=source))
    return {"admin": admin, "projects": wanted}


def test_provider(idp: IdentityProvider) -> dict[str, Any]:
    doc = discovery(idp, force=True)
    keys = _get_json(doc["jwks_uri"], force=True).get("keys", [])
    return {"ok": True, "issuer": doc["issuer"], "authorization_endpoint": doc["authorization_endpoint"],
            "token_endpoint": doc["token_endpoint"], "signing_keys": len(keys),
            "pkce": "S256" in (doc.get("code_challenge_methods_supported") or ["S256"]),
            "redirect_uri": redirect_uri(idp)}
