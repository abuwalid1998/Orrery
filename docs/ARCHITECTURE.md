# Architecture

Orrery is a **modular monolith control plane** plus a separately deployed **execution plane**,
following BRD §1.2 and §19 ("avoid premature microservice fragmentation").

```mermaid
flowchart LR
    subgraph Users
      ENG[ML engineer<br/>console · SDK · CLI]
      APP[Applications<br/>REST · SDK · batch]
    end

    subgraph CP[Control Plane — one image, three modes]
      API[Management API<br/>/api/v1]
      GW[Inference Gateway<br/>/inference/v1]
      LOOPS[Leader-elected loops<br/>reaper · health · alerts<br/>autoscaler · notifier · retention]
      Q[(Durable job queue)]
      DB[(PostgreSQL / SQLite<br/>metadata · audit chain<br/>telemetry)]
      OBJ[(S3 / MinIO / filesystem<br/>datasets · model packages)]
      SEC[(Fernet store / Vault)]
    end

    subgraph EP[Execution Plane — anywhere]
      AG[Environment Agent<br/>outbound-only]
      TW[Training & evaluation<br/>workers]
      PW[Pipeline workers]
      RT[Model runtimes<br/>process · Docker · K8s]
    end

    ENG --> API
    APP --> GW
    API --> Q --> AG
    API --- DB
    API --- OBJ
    API --- SEC
    AG -- heartbeat · claim · logs · artifacts --> API
    AG --> TW & PW & RT
    GW -- contract-validated requests --> RT
    GW -. async mirror .-> RT
    GW --> DB
    LOOPS --- DB
```

## Code map

| Path | Responsibility |
|---|---|
| `src/orrery/app.py` | App factory (`all`/`api`/`gateway`), bootstrap, middleware, control loops |
| `src/orrery/api/` | Management API routers (auth, workspace/data, ml, infra/agent protocol, serving, ops) |
| `src/orrery/gateway.py` | Inference gateway: contract validation, canary split, shadow mirroring, telemetry, batch, feedback |
| `src/orrery/services/` | Domain services: `jobs` (queue), `data`, `lifecycle` (training/registry/eval/pipelines), `deployments`, `monitoring`, `notify` |
| `src/orrery/agent/` | Environment agent: client, runner (jobs + reconcile), adapters (process/docker/kubernetes) |
| `src/orrery/ml/` | Templates, training & evaluation entrypoints, metrics, model package (OMP), flavors |
| `src/orrery/runtime/` | Model-serving runtime + integrity-checked fetcher |
| `src/orrery/data/` | Connectors, profiling, validation rules, pipeline transforms |
| `src/orrery/audit.py` | Hash-chained audit trail |
| `src/orrery/storage.py`, `secrets_store.py` | Artifact and secret backends |
| `console/` | React + TypeScript console (built into `src/orrery/console_dist`) |
| `deploy/` | Dockerfile, Helm chart, observability config |

## Key flows

### Training
```mermaid
sequenceDiagram
    participant E as Engineer
    participant API as Control Plane
    participant A as Agent
    participant W as Worker process
    E->>API: POST /training-runs (dataset, template, params)
    API->>API: validation gate (FAIL blocks; warnings need audited override)
    API->>API: enqueue job "train" (idempotency key)
    A->>API: claim → job (lease)
    A->>API: download dataset · verify SHA-256
    A->>W: python -m orrery.ml.train_entry (RLIMIT, scrubbed env, timeout)
    W-->>A: ::metric:: / ::progress:: / logs
    A->>API: stream logs & metrics (renews lease, receives cancel)
    A->>API: upload model.tar.gz → digest
    A->>API: complete → run succeeded → ModelVersion (candidate) + lineage
```

### Deployment (safe rolling update)
1. `POST /deployments` → quality-gate check → `DeploymentRevision r1 (pending)` → job `deploy`.
2. The agent fetches the package, **verifies the digest**, starts N replicas *beside* any old ones,
   waits for `/health/ready`, and runs a smoke prediction.
3. Success: the old revision's replicas are retired, `r1 → active`, and the gateway routes to the new instances.
   Failure: new replicas are torn down, `r1 → failed`, and the previous revision keeps serving (automatic rollback).
4. Heartbeats report per-replica health and CPU/memory; the control plane stores `ResourceSample`s.

### Inference
`POST /inference/v1/deployments/{name}/predict` → API-key auth → payload limit → rate limit →
JSON-Schema contract validation (422 with field errors) → canary split → round-robin over
healthy replicas with failover → telemetry (sampled, masked) → async shadow mirror → response with
`X-Orrery-Model-Version`, `X-Orrery-Revision`, `X-Orrery-Contract`, `X-Request-ID`.

## Failure handling (BRD §13)

| Failure | Behaviour |
|---|---|
| Worker/agent disconnects | Lease expires, so the job is re-queued (or failed after `max_attempts`); agent marked `disconnected`; alert raised |
| Training crashes | Exit code + logs captured; run `failed`; retry/retrain available |
| Validation fails | Operation blocked with a structured report |
| Artifact upload fails | Agent fails the job; nothing is registered without a verified digest |
| Deployment fails | Previous revision untouched and serving; `deployment.rolled_back` audit + critical notification |
| Control plane down | Runtimes keep serving; agents back off and reconnect; jobs resume from the DB |
| Notification provider down | Retries with attempts tracked; failure recorded |
| DB unavailable | Requests fail; nothing is reported successful without a commit (commit happens before the response is sent) |
