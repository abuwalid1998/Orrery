"""Enterprise access control: OIDC single sign-on, roles (RBAC) and four-eyes approvals."""

import base64
import hashlib
import http.server
import json
import threading
import time
import urllib.parse

import httpx
import pytest

from orrery.sdk import Client, OrreryError

S: dict = {}


class FakeIdP:
    """A minimal OpenID Connect provider: discovery, JWKS, authorize (auto-login), token with PKCE + client secret."""

    def __init__(self, client_id="orrery", client_secret="s3cret"):
        import jwt
        from cryptography.hazmat.primitives.asymmetric import rsa

        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.rogue = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.client_id, self.client_secret = client_id, client_secret
        self.user = {"sub": "u-1", "preferred_username": "alice@bank.example", "email": "alice@bank.example",
                     "name": "Alice Analyst", "groups": ["ml-editors"]}
        self.codes: dict[str, dict] = {}
        self.sign_with_rogue = False
        self.jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(self.key.public_key()))
        self.jwk.update(kid="k1", use="sig", alg="RS256")
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def _json(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # noqa: N802
                u = urllib.parse.urlparse(self.path)
                q = dict(urllib.parse.parse_qsl(u.query))
                if u.path == "/.well-known/openid-configuration":
                    return self._json(200, {"issuer": outer.url, "authorization_endpoint": outer.url + "/authorize",
                                            "token_endpoint": outer.url + "/token", "jwks_uri": outer.url + "/jwks",
                                            "code_challenge_methods_supported": ["S256"]})
                if u.path == "/jwks":
                    return self._json(200, {"keys": [outer.jwk]})
                if u.path == "/authorize":
                    assert q["response_type"] == "code" and q["code_challenge_method"] == "S256" and "openid" in q["scope"]
                    code = f"code-{len(outer.codes)}"
                    outer.codes[code] = q
                    loc = q["redirect_uri"] + "?" + urllib.parse.urlencode({"code": code, "state": q["state"]})
                    self.send_response(302)
                    self.send_header("Location", loc)
                    self.end_headers()
                    return
                self._json(404, {})

            def do_POST(self):  # noqa: N802
                import jwt

                form = dict(urllib.parse.parse_qsl(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()))
                req = outer.codes.pop(form.get("code"), None)
                if req is None or form.get("client_secret") != outer.client_secret:
                    return self._json(400, {"error": "invalid_grant"})
                challenge = base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"].encode()).digest()).rstrip(b"=").decode()
                if challenge != req["code_challenge"] or form["redirect_uri"] != req["redirect_uri"]:
                    return self._json(400, {"error": "invalid_grant", "error_description": "PKCE verification failed"})
                now = int(time.time())
                claims = {**outer.user, "iss": outer.url, "aud": outer.client_id, "iat": now, "exp": now + 300,
                          "nonce": req["nonce"]}
                key = outer.rogue if outer.sign_with_rogue else outer.key
                tok = jwt.encode(claims, key, algorithm="RS256", headers={"kid": "k1"})
                self._json(200, {"access_token": "x", "token_type": "Bearer", "id_token": tok})

            def log_message(self, *a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def browser(server):
    return httpx.Client(base_url=server["url"], trust_env=False, follow_redirects=False, timeout=30)


def sso_login(server, idp_name="bank-sso"):
    """Drive the redirect dance like a browser; return (client with session cookie, final location)."""
    b = browser(server)
    r = b.get(f"/api/v1/auth/sso/{idp_name}/login", params={"redirect": "/models"})
    assert r.status_code == 302, r.text
    r = httpx.get(r.headers["location"], follow_redirects=False, trust_env=False)  # the IdP authorises
    assert r.status_code == 302
    cb = urllib.parse.urlparse(r.headers["location"])
    r = b.get(cb.path + "?" + cb.query)
    return b, r


@pytest.fixture(scope="module")
def idp():
    pytest.importorskip("jwt")
    f = FakeIdP()
    yield f
    f.server.shutdown()


@pytest.fixture(scope="module")
def project(client):
    return client.create_project("access-control", "RBAC & approvals")["id"]


def test_oidc_login_provisions_user_and_maps_groups(client, server, idp, project):
    ref = client._json("PUT", "/api/v1/secrets", json={"name": "bank-sso-secret", "value": idp.client_secret})["ref"]
    p = client._json("POST", "/api/v1/identity-providers", json={
        "name": "bank-sso", "display_name": "Bank SSO", "issuer": idp.url, "client_id": idp.client_id, "secret_ref": ref,
        "group_mappings": [{"group": "ml-editors", "project_id": project, "role": "editor"},
                           {"group": "ml-admins", "role": "admin"}],
        "allowed_domains": ["bank.example"]})
    assert p["redirect_uri"].endswith("/api/v1/auth/sso/bank-sso/callback")
    test = client._json("POST", f"/api/v1/identity-providers/{p['id']}/test")
    assert test["ok"] and test["signing_keys"] == 1 and test["pkce"]
    pub = httpx.get(server["url"] + "/api/v1/auth/sso/providers", trust_env=False).json()
    assert pub["providers"][0]["name"] == "bank-sso" and pub["local_login"] == "enabled"
    b, r = sso_login(server)
    assert r.status_code == 302 and r.headers["location"] == "/models", r.headers.get("location")
    me = b.get("/api/v1/auth/me").json()
    assert me["user"]["username"] == "alice@bank.example" and me["user"]["auth_provider"] == "bank-sso"
    assert me["role"] == "user" and me["projects"][project]["role"] == "editor"
    S["alice"] = me["user"]["id"]
    members = {m["username"]: m for m in client._json("GET", f"/api/v1/projects/{project}/members")}
    assert members["alice@bank.example"]["source"] == "sso:bank-sso"
    # local password login is refused for SSO accounts
    r = b.post("/api/v1/auth/login", json={"username": "alice@bank.example", "password": "!sso-nope"})
    assert r.status_code == 403
    # group removed at the IdP → project access removed at next login; admin group → global admin
    idp.user["groups"] = ["ml-admins"]
    b2, _ = sso_login(server)
    me2 = b2.get("/api/v1/auth/me").json()
    assert me2["role"] == "admin" and me2["user"]["id"] == S["alice"]
    assert "alice@bank.example" not in {m["username"] for m in client._json("GET", f"/api/v1/projects/{project}/members")}
    idp.user["groups"] = []
    sso_login(server)


def test_oidc_rejects_forged_tokens_replayed_state_and_foreign_domains(client, server, idp):
    idp.sign_with_rogue = True
    _, r = sso_login(server)
    assert r.status_code == 302 and "sso_error" in r.headers["location"] and "rejected" in urllib.parse.unquote(r.headers["location"])
    idp.sign_with_rogue = False
    b = browser(server)
    r = b.get("/api/v1/auth/sso/bank-sso/callback", params={"code": "x", "state": "never-issued"})
    assert "sso_error" in r.headers["location"]
    idp.user = {**idp.user, "sub": "u-2", "preferred_username": "mallory@evil.example", "email": "mallory@evil.example"}
    _, r = sso_login(server)
    assert "not allowed" in urllib.parse.unquote(r.headers["location"])
    idp.user = {**idp.user, "sub": "u-1", "preferred_username": "alice@bank.example", "email": "alice@bank.example"}
    assert b.get("/api/v1/auth/sso/bank-sso/login", params={"redirect": "https://evil.example"}).status_code == 302
    r = b.get("/api/v1/auth/sso/bank-sso/login", params={"redirect": "//evil.example/x"})
    q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(r.headers["location"]).query))
    from orrery.db import session_scope
    from orrery.models import SSOState

    with session_scope() as db:
        assert db.get(SSOState, q["state"]).redirect_to == "/"  # never redirect off-site after login


def _user(client, server, name, role="user"):
    client._json("POST", "/api/v1/users", json={"username": name, "password": "password-123", "role": role})
    return Client(server["url"], username=name, password="password-123")


def test_project_roles_are_enforced(client, server, project, credit_csv):
    viewer, editor, approver = (_user(client, server, n) for n in ("vera-viewer", "eddie-editor", "april-approver"))
    for name, role in (("vera-viewer", "viewer"), ("eddie-editor", "editor"), ("april-approver", "approver")):
        client._json("POST", f"/api/v1/projects/{project}/members", json={"username": name, "role": role})
    S.update(viewer=viewer, editor=editor, approver=approver)
    ds = editor.upload_dataset(project, "credit", credit_csv, target_column="default")
    S["dataset"] = ds["id"]
    assert viewer._json("GET", f"/api/v1/datasets/{ds['id']}")["name"] == "credit"  # viewers read
    with pytest.raises(OrreryError) as e:
        viewer.upload_dataset(project, "credit2", credit_csv)
    assert e.value.status == 403 and "viewer" in e.value.message
    with pytest.raises(OrreryError) as e:
        approver.train(project, ds["id"], "logistic_regression", target="default")
    assert e.value.status == 403  # approvers change nothing themselves
    assert viewer.recommend(ds["id"], target="default")["task_type"] == "classification"  # read-only POST
    with pytest.raises(OrreryError) as e:  # only owners manage membership
        editor._json("POST", f"/api/v1/projects/{project}/members", json={"username": "vera-viewer", "role": "owner"})
    assert e.value.status == 403
    with pytest.raises(OrreryError) as e:  # only admins manage users and environments
        editor._json("POST", "/api/v1/users", json={"username": "new-user", "password": "password-123"})
    assert e.value.status == 403
    with pytest.raises(OrreryError) as e:
        editor._json("POST", "/api/v1/environments", json={"name": "rogue", "type": "remote"})
    assert e.value.status == 403
    outsider = _user(client, server, "olly-outsider")
    with pytest.raises(OrreryError) as e:
        outsider._json("GET", f"/api/v1/datasets?project_id={project}")
    assert e.value.status == 403
    assert all(p["id"] != project for p in outsider._json("GET", "/api/v1/projects"))
    me = viewer._json("GET", "/api/v1/auth/me")
    assert me["projects"][project] == {"role": "viewer", "permissions": ["read"]}
    with pytest.raises(OrreryError) as e:  # the last owner cannot be removed or demoted
        admin_id = client._json("GET", "/api/v1/auth/me")["user"]["id"]
        client._json("PATCH", f"/api/v1/projects/{project}/members/{admin_id}", json={"role": "viewer"})
    assert e.value.code == "last_owner"


def test_four_eyes_approvals(client, server, project):
    editor, approver, viewer = S["editor"], S["approver"], S["viewer"]
    client._json("PUT", f"/api/v1/projects/{project}/approval-policy",
                 json={"production_promotion": True, "quality_gate_override": True})
    run = editor.wait_run(editor.train(project, S["dataset"], "logistic_regression", target="default",
                                       register_as="credit-approved", allow_warnings=True, override_reason="t")["id"])
    mv = run["model_version_id"]
    # deploying without passed gates → approval request instead of a deployment
    r = editor._request("POST", "/api/v1/deployments", json={"project_id": project, "name": "credit-approved",
                        "model_version_id": mv, "skip_quality_gates": True, "reason": "pilot for branch staff"})
    body = r.json()
    assert r.status_code == 202 and body["approval_required"], body
    apr = body["approval"]
    assert apr["status"] == "pending" and apr["kind"] == "deployment_create"
    assert not editor._json("GET", f"/api/v1/deployments?project_id={project}")
    with pytest.raises(OrreryError) as e:  # four-eyes: not your own request… (editors cannot approve anyway)
        editor._json("POST", f"/api/v1/approvals/{apr['id']}/approve")
    assert e.value.status == 403
    with pytest.raises(OrreryError) as e:
        viewer._json("POST", f"/api/v1/approvals/{apr['id']}/approve")
    assert e.value.status == 403
    pending = approver._json("GET", "/api/v1/approvals", params={"status": "pending"})
    assert pending[0]["id"] == apr["id"] and pending[0]["can_decide"]
    done = approver._json("POST", f"/api/v1/approvals/{apr['id']}/approve", json={"note": "pilot approved"})
    assert done["status"] == "approved", done.get("error")
    dep = editor._json("GET", f"/api/v1/deployments?project_id={project}")[0]
    assert dep["name"] == "credit-approved"
    editor.wait_deployment(dep["id"])
    # production promotion needs approval; rejection leaves the stage unchanged
    client._json("POST", f"/api/v1/model-versions/{mv}/stage", json={"stage": "staging", "reason": "ok"})
    r = editor._request("POST", f"/api/v1/model-versions/{mv}/stage", json={"stage": "production", "reason": "go live"})
    apr2 = r.json()["approval"]
    rej = approver._json("POST", f"/api/v1/approvals/{apr2['id']}/reject", json={"note": "monitoring not ready"})
    assert rej["status"] == "rejected"
    assert editor._json("GET", f"/api/v1/model-versions/{mv}")["stage"] == "staging"
    # the requester cannot approve their own request, even as an admin
    r = client._request("POST", f"/api/v1/model-versions/{mv}/stage", json={"stage": "production", "reason": "again"})
    apr3 = r.json()["approval"]
    with pytest.raises(OrreryError) as e:
        client._json("POST", f"/api/v1/approvals/{apr3['id']}/approve")
    assert "four-eyes" in e.value.message
    assert approver._json("POST", f"/api/v1/approvals/{apr3['id']}/approve")["status"] == "approved"
    assert client._json("GET", f"/api/v1/model-versions/{mv}")["stage"] == "production"
    events = [e["action"] for e in client._json("GET", "/api/v1/audit-events", params={"limit": 200})]
    assert {"approval.requested", "approval.approved", "approval.rejected"} <= set(events)


def test_local_login_policy(client, server):
    import os

    from orrery.config import reset_settings

    os.environ["ORRERY_LOCAL_LOGIN"] = "admins_only"
    reset_settings()
    try:
        with pytest.raises(OrreryError) as e:
            Client(server["url"], username="eddie-editor", password="password-123")
        assert e.value.status == 403
        Client(server["url"], username="admin", password="orrery-test-pass")  # break-glass for administrators
    finally:
        os.environ.pop("ORRERY_LOCAL_LOGIN", None)
        reset_settings()
