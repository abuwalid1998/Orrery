# Access control: single sign-on, roles and approvals

This guide covers three layers of access control:

1. **Single sign-on (SSO)** through your identity provider, using OpenID Connect.
2. **Roles** at platform and project level.
3. **Four-eyes approvals** for sensitive changes.

Every sign-in, role change, request, approval and override is recorded in the hash-chained audit log.

---

## 1. Single sign-on (OpenID Connect)

OpenID Connect works with **Microsoft Entra ID (Azure AD)**, **Okta**, **ADFS 2016+**, **Keycloak**, **Ping**,
**Auth0** and **Google**. Set it up under **Settings → Single sign-on → Add identity provider** (administrators
only). Presets fill in the usual values.

| Field | Entra ID example |
|---|---|
| Issuer URL | `https://login.microsoftonline.com/<tenant-id>/v2.0` (use the tenant ID, not `common`) |
| Client ID / secret | from *App registrations → your app* (the secret is stored in Orrery's vault) |
| Redirect URI to register | `https://<orrery-host>/api/v1/auth/sso/<name>/callback` (shown in the dialog) |
| Groups claim | `roles` if you use **App roles** (recommended), or `groups` for group object IDs |

How sign-in works:

- **Flow:** authorization code with **PKCE (S256)**, plus `state` (protects against forged requests) and `nonce`
  (protects against replayed tokens). Login state is single-use, expires after 10 minutes, and is shared by all
  control-plane replicas.
- **Token checks:** the ID token's signature is verified against the provider's published keys (refreshed
  automatically when the provider rotates them), along with issuer, audience, expiry and nonce. Unsigned tokens and
  `HS*` signatures are refused.
- **New users** are created at their first sign-in. An SSO account never takes over an existing local account with
  the same name.
- **Allowed e-mail domains** limit who can sign in, for example `bank.example`.
- **Group mappings** run at every sign-in:
  - `{"group": "orrery-admins", "role": "admin"}` grants platform administration.
  - `{"group": "credit-risk-approvers", "project_id": "prj_…", "role": "approver"}` grants a project role.
  - Memberships granted by a group are **removed** when the user leaves that group. Memberships added manually are
    left alone.
- **Callback address:** set `ORRERY_PUBLIC_URL` to the address people use. Without it, the callback uses the address
  the browser used, which is safe because the identity provider only accepts redirect URIs registered in advance.
- **Password sign-in** is controlled by `ORRERY_LOCAL_LOGIN`:
  - `enabled` (default): everyone may use a password.
  - `admins_only`: only administrators can, as a break-glass path for when SSO is down.
  - `disabled`: SSO only.
  
  SSO accounts can never sign in with a password.

API: `GET /api/v1/auth/sso/providers` (public), `…/auth/sso/{name}/login`, `…/callback`, and
`/api/v1/identity-providers` (create, read, update, delete, plus `POST …/{id}/test`, which checks discovery and keys).

## 2. Roles

| Platform role | Can |
|---|---|
| `admin` | everything: users, identity providers, environments and agents, organisation-wide secrets / LLM routes / channels, every project |
| `user` | only what their project roles allow |

| Project role | read | write (data, pipelines, training, evaluation, deployments, knowledge bases, LLM routes) | approve requests | manage members, roles and approval policy |
|---|---|---|---|---|
| `viewer` | ✓ | | | |
| `approver` | ✓ | | ✓ | |
| `editor` | ✓ | ✓ | | |
| `owner` | ✓ | ✓ | ✓ | ✓ |

- `approver` deliberately changes nothing itself, which keeps the separation of duties clear.
- **API keys** act with the permissions of the person who created them, limited to one project if the key is scoped.
  Removing the person from the project also cuts off their keys there.
- Read-only actions such as search, recommendations and connection tests only need `read`, even though they are
  POST requests.
- A project always keeps at least one owner, and the platform always keeps at least one active administrator.
  Disabling a user ends all of their sessions.
- **Upgrading:** when roles are introduced, the first account becomes the administrator. Existing members keep their
  access (`owner` for project creators, `editor` for everyone else).

API: `/api/v1/projects/{id}/members` (list, add, change role, remove), `PATCH /api/v1/users/{id}`
(role or status), and `GET /api/v1/auth/me`, which returns the user's roles and permissions per project.

## 3. Four-eyes approvals

Turn these on per project in **Settings → Members & roles → Approval policy**:

| Policy | The request is created when… |
|---|---|
| `production_promotion` | a model version is moved to `production` |
| `quality_gate_override` | someone deploys or rolls out a version that has not passed its quality gates (a reason is required) |
| `knowledge_override` | a knowledge-base version that **failed** validation is activated |
| `protected_environments` | anything is deployed to, or rolled out on, one of these environments |

When a policy applies:

1. The API answers **202 `approval_required`** instead of acting, and records the exact parameters.
2. Approvers and owners are notified, and the request appears under **Approvals**.
3. A *different* person with `approve` permission approves or rejects it, with a note. **Nobody can approve their own
   request**, not even an administrator.
4. Once approved, the original action runs on behalf of the requester. The audit log shows the requester, the
   approver and the request ID. If the action can no longer run (for example the name is now taken), the request is
   marked `failed` with the reason.
5. Requests expire after `ORRERY_APPROVAL_TTL_DAYS` (14 by default), and the requester can cancel one.

API: `GET/PUT /api/v1/projects/{id}/approval-policy`, `GET /api/v1/approvals` (`?status=pending`, `?mine=true`),
and `POST /api/v1/approvals/{id}/approve | reject | cancel`.

---

### Recommended set-up for a regulated environment

1. Add your identity provider and map an `orrery-admins` app role or group to `admin`.
2. Create projects and map business groups to `viewer`, `editor` and `approver`.
3. Turn on `production_promotion` and `quality_gate_override` for every project, and mark the production
   environment as protected.
4. Set `ORRERY_LOCAL_LOGIN=admins_only`, and keep one break-glass administrator password in your secrets vault.
5. Export the audit log to your SIEM (`GET /api/v1/audit-events/export`) and check it regularly with
   `GET /api/v1/audit-events/verify`.
