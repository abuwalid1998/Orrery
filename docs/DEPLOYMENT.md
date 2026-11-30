# Running Orrery

Orrery runs the same code everywhere. Only configuration changes.

| Topology | Metadata | Artifacts | Agents | Command |
|---|---|---|---|---|
| **Laptop / single VM** | SQLite | local filesystem | embedded | `orrery up` |
| **Docker Compose (enterprise, single host)** | PostgreSQL | MinIO | container agent | `docker compose up -d` |
| **Kubernetes** | managed PostgreSQL | S3 / MinIO | StatefulSet agent + K8s adapter | `helm install` |
| **Hybrid** | any of the above | any | remote agents on GPU servers, VMs, other clusters | `orrery agent --url … --enroll …` |

## 1. Localhost

```bash
pip install "git+https://github.com/abuwalid1998/Orrery.git"
orrery up                    # http://localhost:8600
orrery demo                  # optional: seed a complete demo project
```
State lives in `~/.orrery` (`ORRERY_HOME`). The first-run admin password is printed and saved to
`~/.orrery/admin-password.txt`.

## 2. Docker Compose

```bash
git clone https://github.com/abuwalid1998/Orrery && cd orrery
cp .env.example .env         # set real secrets!
docker compose up -d --build
```
| URL | Service |
|---|---|
| http://localhost:8600 | Console + management API (+ inference for the console playground) |
| http://localhost:8601 | Dedicated inference gateway (2 workers) for applications |
| http://localhost:9001 | MinIO console |
| http://localhost:9090 / :3000 | Prometheus / Grafana (dashboard *Orrery — Inference*) |

The API bootstraps a `compose-workers` environment whose enrollment token is `ORRERY_AGENT_ENROLLMENT_TOKEN`.
The agent container self-enrolls with it and serves models on the compose network (`advertise_host=orrery-agent`).

## 3. Kubernetes (Helm)

```bash
helm install orrery deploy/helm/orrery \
  --namespace orrery --create-namespace \
  --set database.url='postgresql+psycopg://orrery:***@postgres.example:5432/orrery' \
  --set artifacts.store='s3://my-orrery-artifacts/' \
  --set artifacts.existingSecret=orrery-s3 \
  --set secretKey="$(openssl rand -base64 48)" \
  --set ingress.enabled=true --set ingress.host=orrery.example.org --set ingress.gatewayHost=ml.example.org
```
- `api` (2 replicas): console + management API. Control loops are leader-elected via PostgreSQL advisory locks.
- `gateway` (2–10 replicas, HPA): inference only.
- `agent` (StatefulSet): runs training as isolated processes and deploys each model as its own
  `Deployment + Service + HPA` in `orrery-models`, using namespace-scoped RBAC. Model pods fetch their package through
  a signed, expiring URL and verify the SHA-256 digest in an init-container.

## 4. Remote agents (GPU boxes, private networks, other clouds)

1. Console → **Environments → Register environment**, or `POST /api/v1/environments`.
2. On the target machine (only **outbound** HTTPS to the control plane is needed):
   ```bash
   pip install orrery[enterprise]
   orrery agent --url https://orrery.example.org --enroll ore_xxx \
                --advertise-host 10.0.4.17 --isolation docker
   ```
   `--advertise-host` is the address the inference gateway uses to reach runtimes on this host.
   `--isolation docker` runs training in `--network none` containers.

## Configuration reference (`ORRERY_*`)

| Variable | Default | Purpose |
|---|---|---|
| `HOME` | `~/.orrery` | data dir (SQLite, artifacts, keys) |
| `DATABASE_URL` | `sqlite:///$HOME/orrery.db` | any SQLAlchemy URL (`postgresql+psycopg://…`) |
| `ARTIFACT_STORE` | `file://$HOME/artifacts` | or `s3://bucket/prefix` (+ `S3_ENDPOINT_URL`) |
| `SECRET_KEY` | generated | encrypts secrets, signs artifact URLs. **Set explicitly for multi-replica.** |
| `VAULT_ADDR` / `VAULT_TOKEN` | — | store secrets in Vault KV v2 instead of the DB |
| `PUBLIC_URL` | `http://localhost:8600` | used in integration snippets and signed URLs |
| `SESSION_TTL_MINUTES` | 720 | console/API session lifetime |
| `COOKIE_SECURE` | false | set `true` behind TLS |
| `CAPTURE_PAYLOADS` / `PAYLOAD_SAMPLE_RATE` | true / 1.0 | prediction payload capture & sampling |
| `MASK_FIELDS` | ssn, password, email, phone, card_number | tokenised in stored telemetry |
| `TELEMETRY_RETENTION_DAYS` | 30 | prediction log / resource sample retention |
| `ALLOW_WARNING_OVERRIDE` | true | permit audited training on validation warnings |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM` | — | email notifications |
| `BOOTSTRAP_ENROLLMENT_TOKEN` | — | pre-provision a worker environment for containerised agents |

## Corporate proxies

Orrery honours `HTTP(S)_PROXY` / system proxy settings for **external** destinations (Slack, webhooks, S3,
HTTP data sources). Traffic between its own components (agent ⇄ control plane, gateway ⇄ model runtimes,
health checks) and to private-network hosts goes **direct**: loopback, RFC 1918 ranges, link-local,
`localhost`, `*.local`, `*.internal`, `*.svc`, `*.cluster.local` and single-label service names such as
`orrery-api`. Without that bypass, an authenticating proxy answers `407 Proxy Authentication Required` to
calls that should never leave the machine. The test suite runs behind a proxy that rejects everything with
`407`, so this behaviour is covered on every commit.

If a public control-plane hostname must also bypass the proxy, add it to `NO_PROXY`.

## Upgrades & backups

- **Upgrades** are automatic. On start-up Orrery creates missing tables and adds missing columns. It never drops or
  narrows anything, and every upgrade is recorded in `schema_version` and the audit trail. To upgrade:
  `pip install -U "git+https://github.com/abuwalid1998/Orrery.git"`, then restart.
- **Backups (laptop/VM installs):** `orrery backup` writes a `.tar.gz` with an online-consistent database
  snapshot, all artifacts and the instance key. It is safe to run while Orrery is serving. Treat the file like a
  credential. To restore, stop Orrery and run `orrery restore orrery-backup-….tar.gz [--home DIR] [--force]`.
- **PostgreSQL / S3 installs:** use `pg_dump`/PITR and bucket versioning (see below).

## Operations

- **Backups:** PostgreSQL (PITR recommended: RPO 15 min target) and the artifact bucket (versioning on).
  The control plane is otherwise stateless. RTO is container restart time plus DB restore.
- **Audit integrity:** run `orrery audit-verify` (or `GET /api/v1/audit-events/verify`) on a schedule and export
  `GET /api/v1/audit-events/export` to your SIEM.
- **Upgrades:** tables are created automatically on start; for production schema evolution, adopt Alembic migrations (roadmap).
- **TLS:** terminate at your ingress/load balancer; set `ORRERY_COOKIE_SECURE=true`.
