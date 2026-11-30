# Specification Review & Enhancements (BRD v1.0 → v1.1)

This document reviews the *Enterprise MLOps Platform BRD / SRS / Technical Architecture v1.0*
([`docs/spec/BRD-v1.0.md`](spec/BRD-v1.0.md)) and records every enhancement Orrery makes to it.
Section numbers (§) refer to the original document. Each enhancement is implemented in this
repository unless marked **(roadmap)**.

**Verdict:** the BRD is strong and unusually honest. It refuses "any format" magic, separates
offline from online metrics, and treats pickle as code. Its main gaps are **operational
contracts**: it says *what* must happen but leaves the protocols, state machines and default
policies undefined. Those undefined contracts are where implementations diverge or turn
insecure. The enhancements below make them concrete.

---

## 1. Summary of findings

| # | Area | Finding in v1.0 | Severity | Enhancement |
|---|------|-----------------|----------|-------------|
| F-01 | Orchestration (§6, §20) | Mandates Temporal **or** Argo, both heavyweight; conflicts with "run on localhost" (BO-02) | High | E-01 built-in durable job queue + adapter seam |
| F-02 | Agent protocol (§5.3 A) | Outbound connectivity required but no enrollment, lease, heartbeat or reconcile protocol | High | E-02 agent protocol spec |
| F-03 | Audit (§3.12, NFR-15, BO-09) | "Tamper-evident" without a mechanism | High | E-03 SHA-256 hash chain + verify |
| F-04 | Domain model (§9) | Missing Job, Session, ApiKey, ProjectMember, AlertRule, NotificationChannel, Feedback, ResourceSample, ScenarioRun, Secret | Medium | E-04 extended domain model |
| F-05 | Model artifact (§7) | No defined package format, so the "signature" has no home | High | E-05 Orrery Model Package (OMP) |
| F-06 | Contract versioning (§3.7, NFR-10) | Versioned contract, no version-identity rule | Medium | E-06 content-derived contract version |
| F-07 | Deployment state (§11) | Lifecycle diagram only, no revision/rollback semantics for failures *during* rollout | High | E-07 revision state machine & safe rollout |
| F-08 | Delayed labels (§3.9 D, §18) | Online quality requires labels but no ingestion API | Medium | E-08 feedback API + online metrics |
| F-09 | Shadow privacy (§3.10) | "Mask, tokenize or exclude" with ambiguous semantics; masking a typed feature breaks the shadow contract | Medium | E-09 exclude-vs-mask semantics |
| F-10 | Validation policy (§3.2) | Mandatory gate but no default ruleset, no override actor model | Medium | E-10 default ruleset + audited overrides |
| F-11 | Quality gates (§3.6) | No gate grammar, no baseline-relative gates, no "missing metric" behaviour | Medium | E-11 gate grammar (fail-closed) |
| F-12 | API conventions (§10.3) | Error schema, idempotency and correlation requested but unspecified | Medium | E-12 API conventions |
| F-13 | Security (§12) | No login throttling, cookie policy, API-key lifecycle, enrollment rotation or artifact-download authZ | High | E-13 security controls |
| F-14 | Control-plane HA (NFR-01/02) | Stateless scaling requested, but background loops (alerts, autoscaler, reaper) would run N times | Medium | E-14 leader-elected control loops |
| F-15 | Autoscaling (§3.8) | Signals listed but no scaler for non-Kubernetes targets | Medium | E-15 request-driven autoscaler |
| F-16 | Phase-1 scope (§16) | FR-TRAIN-04 marks all frameworks P0, while Phase 1 lists only sklearn + PyTorch | Low | E-16 reconciled priorities |
| F-17 | Acceptance (§17) | AT-01…AT-17 not tied to verifiable tests | Medium | E-17 executable acceptance suite |
| F-18 | Integrity (§12.5) | Digests recorded but verification points unspecified | Medium | E-18 verify-before-use at every hop |
| F-19 | Batch inference (§3.7) | P0, but no API shape | Low | E-19 batch endpoint |
| F-20 | Reports (§15) | Report contents listed, no export contract | Low | E-20 report API (JSON/CSV) |

---

## 2. Enhancements

### E-01 — Built-in durable orchestration with an adapter seam
v1.0 recommends Temporal or Argo Workflows. Both are good choices for large estates, but
either one makes `pip install && run` on a laptop impossible.

**Decision ([ADR-0001](adr/0001-durable-job-queue.md))**
Orrery ships a **lease-based durable job queue** inside the metadata database:

- Jobs are rows with `queued → running → succeeded | failed | cancelled`.
- Agents *claim* jobs atomically (`SELECT … FOR UPDATE SKIP LOCKED` on PostgreSQL).
- Every log/heartbeat renews a **lease**. An expired lease means the agent died: the job is
  re-queued while `attempts < max_attempts`, otherwise failed.
- **Idempotency keys** (`deploy:{deployment}:r{revision}`, client-supplied for training) make
  every create retry-safe (§13 "Retries must not create duplicates").
- Domain side effects run in completion handlers in the same transaction as the status change.

Temporal/Argo remain an option behind the same `jobs.enqueue/complete/fail` seam **(roadmap)**.

### E-02 — Agent protocol
| Step | Endpoint | Notes |
|---|---|---|
| Enroll | `POST /api/v1/agents/register` | One-time *enrollment token* (`ore_…`, hashed at rest, rotatable) → long-lived *agent token* (`ora_…`). Human and workload credentials are never mixed (§12.1). |
| Heartbeat | `POST /api/v1/agent/heartbeat` | Capabilities (adapters, CPU/RAM/GPU), host resources, per-deployment instance health and resource use. **Response carries the desired state** plus cancellation requests. |
| Claim | `POST /api/v1/agent/jobs/claim` | Typed job kinds only (`train`, `evaluate`, `pipeline`, `deploy`, `scale`, `retire`, `undeploy`). No shell endpoint exists (§5.3). |
| Stream | `…/jobs/{id}/log`, `…/event` | Logs, metrics, progress. Each call renews the lease and returns `cancel`. |
| Finish | `…/complete`, `…/fail` | Idempotent. Duplicate reports are ignored. |
| Artifacts | `GET/POST /api/v1/agent/artifacts` | Agents fetch only artifacts referenced by *their* jobs or desired deployments. |

**Reconciliation:** agents converge local workloads to the desired state, restart dead replicas
(counting restarts), and stop workloads deleted while they were offline. If the control plane
goes down, agents back off and **running models keep serving** (NFR-02, AT-16, AT-17).

### E-03 — Tamper-evident audit chain
Each `AuditEvent` stores `hash = SHA-256(prev_hash ‖ canonical_json(event))` and a gap-free
`seq`. A single-row chain head is updated in the same transaction (row-locked on PostgreSQL).
`GET /api/v1/audit-events/verify` and `orrery audit-verify` detect any altered, deleted,
reordered or truncated event. Secrets are recursively redacted before hashing
(`password|secret|token|api_key|credential|private_key`). The SIEM export (JSONL/CSV) includes
the chain, so verification can happen independently.

### E-04 — Extended domain model
Added: `UserSession`, `ApiKey` (scoped `inference`/`management`, project-restrictable, rotatable),
`ProjectMember` (with a reserved `role` column, so RBAC can come later without a schema redesign,
per §2.2), `Secret`, `Job`, `AlertRule`, `NotificationChannel`, `Notification`, `Feedback`,
`ResourceSample`, `ScenarioRun`, `AuditChainHead`. All IDs are time-sortable and prefixed
(`dep_…`, `mv_…`), and all timestamps are UTC.

### E-05 — The Orrery Model Package (OMP)
A `model.tar.gz` (its SHA-256 *is* the model digest) containing `orrery-model.json`
(flavor, task, signature, classes, input example, holdout metrics, prediction baseline,
training provenance, environment), the flavor payload, and `requirements.txt`. Archives are
extracted with path-traversal and link rejection. External uploads are registered as
**untrusted** by default (§12.5). Flavors: `sklearn`, `xgboost`, `lightgbm`, `pytorch`
(TorchScript), `onnx`, `python_function`.

### E-06 — Contract identity
The serving contract is JSON Schema 2020-12 generated from the reviewed signature. Its version
is **content-derived** (`c` + SHA-256 prefix of the signature), so two versions with identical
I/O share a contract and any I/O change produces a new one. Responses carry
`X-Orrery-Contract`, `X-Orrery-Model-Version` and `X-Orrery-Revision`.

### E-07 — Revision state machine & safe rollout
`DeploymentRevision: pending → active → superseded | failed`. The agent starts the new revision
*beside* the old one, waits for `/health/ready` and runs a **smoke prediction** with the
package's input example. Only then does it retire the old instances. If any step fails, the new
instances are torn down and the previous revision **keeps serving** (AT-10). Rollback creates a
*new* revision that re-applies an old one, so history is never rewritten (§11.3). Canary keeps
both revisions active, with a weighted split, then promote/abort. Vertical resize is a new
revision; horizontal scale is not (§3.8).

### E-08 — Delayed-label feedback
`POST /inference/v1/deployments/{name}/feedback` (`request_id` + `label`) joins outcomes to
logged predictions. Online accuracy/precision/recall/F1 (or MAE/RMSE/R²) are computed **only**
from these labels and shown beside offline metrics, never as a substitute (§3.9 D).

### E-09 — Shadow privacy semantics
- `excluded_fields` are **removed** from the mirrored request (the shadow never sees them).
- `masked_fields` are **tokenised** (`tok_` + SHA-256 prefix) in stored shadow telemetry.
  Tokenising them in the request itself would break typed contracts.
- Global `ORRERY_MASK_FIELDS` applies to all stored payloads. Payload capture and sampling are
  configurable (`ORRERY_CAPTURE_PAYLOADS`, `ORRERY_PAYLOAD_SAMPLE_RATE`).
- Mirroring runs on a separate bounded worker pool and cannot delay or alter the primary response.

### E-10 — Validation policy defaults
The default ruleset is mandatory: `min_rows ≥ 10`, null fraction `< 95%`, and, with a target,
`target_present` and `leakage`. It also warns on nulls `> 20%`, duplicates `> 5%`, outliers,
PII patterns and class imbalance. Fifteen rule types are available. Every result carries
severity, affected columns/rows, samples and a **remediation**. Proceeding on warnings requires
`allow_warnings=true` plus a reason, recorded as a `validation.override` audit event, and can be
disabled globally (`ORRERY_ALLOW_WARNING_OVERRIDE=false`).

### E-11 — Quality-gate grammar
`{"metric": "f1", "op": ">=", "threshold": 0.8}` or
`{"metric": "f1", "op": ">=", "relative_to": "baseline", "tolerance": 0.01}` (compared with the
current production version). A **missing metric fails the gate** (fail-closed). Passing promotes
`candidate → validated`. Production promotion requires a passed evaluation or staging.

### E-12 — API conventions
- Errors: `{"error": {"code", "message", "details", "request_id"}}` everywhere, including the runtime.
- Long operations return `202` + `status_url` (§10.1).
- Every response carries `X-Correlation-ID`, which is propagated into audit events and jobs.
- The gateway honours `X-Request-ID`, per-deployment `rate_limit_rps`, `max_payload_bytes` and `max_batch_size`.
- Each deployment gets a generated **OpenAPI 3.1** document.

### E-13 — Security controls
Argon2id password hashing. Opaque session tokens stored as SHA-256. `HttpOnly; SameSite=Strict`
cookie (`Secure` behind TLS). Per-user+IP login throttling. Password change revokes other
sessions. Inference keys are scoped, project-restricted, rotatable and shown once.
Connector configs reject inline credentials (they must be `secret://` refs resolved from the
Fernet-encrypted store or Vault KV v2). Signed, expiring, single-artifact URLs serve Kubernetes
init-containers. Runtime containers run non-root with a read-only root filesystem, all
capabilities dropped, and `no-new-privileges`. Worker subprocesses get a scrubbed environment
(no `ORRERY_*`/cloud secrets) and an `RLIMIT_AS` memory cap. Docker isolation adds
`--network none`.

### E-14 — Leader-elected control loops
Reaper, health checks, alert evaluation, notification delivery, autoscaling and retention run
on every API replica, but each tick takes `pg_try_advisory_xact_lock`. Exactly one replica acts,
and the API stays horizontally scalable (NFR-01).

### E-15 — Request-driven autoscaler
For process/Docker targets: `{min_replicas, max_replicas, target_rps_per_replica,
target_p95_latency_ms, scale_up_cooldown_s, scale_down_cooldown_s, window_s}`. Kubernetes
targets get a native HPA instead. Quota violations raise a **capacity alert** rather than
failing silently (§3.8 "report capacity limitations clearly").

### E-16 — Reconciled priorities
P0 frameworks: scikit-learn (all templates) and PyTorch (TorchScript MLP) plus custom code.
XGBoost, LightGBM and ONNX are P1 adapters that activate when installed
(`pip install orrery[xgboost]`). Hugging Face / LoRA fine-tuning stays P1 **(roadmap)**.

### E-17 — Executable acceptance
`tests/test_acceptance.py` maps one test to each AT-01…AT-17 scenario, run against a live
control plane with real agents, subprocess training and real model runtimes. See
[TRACEABILITY.md](TRACEABILITY.md).

### E-18 — Verify-before-use integrity
The dataset digest is checked by the agent before training. The model digest is checked before
evaluation, deployment and every reconcile restart, and by the init-container fetcher.
Uploaded artifacts are content-addressed and write-once (`ArtifactExists` on overwrite).

### E-19 — Batch inference
`POST /inference/v1/deployments/{name}/batch` accepts CSV/JSONL/Parquet and streams it through
the contract in `max_batch_size` chunks. It returns the input columns plus `prediction`/`score`
as CSV or JSONL.

### E-20 — Reports API
`GET /api/v1/reports/{model-performance|deployment-operations|runtime-performance|data-quality}`
with `fmt=json|csv`, filterable by project/deployment/model/window. PDF export is **(roadmap)**.

---

## 3. v0.2 enhancements ("Autopilot")

| # | Enhancement | Spec link |
|---|---|---|
| E-21 | **Schedules & triggers.** Cron (UTC) and alert-driven automation of pipelines, ingestion, scenario suites and retraining. Due schedules advance `next_run_at` *before* firing, so a retry can never double-fire. Alert triggers have a cooldown that is stamped before execution, so re-entrant alerts cannot loop. | FR-FE-06, FR-DATA-05, Phase 3 |
| E-22 | **Controlled retraining chain.** Retrain on the latest dataset version → mandatory validation gate → quality gates (absolute or relative to production) → optional gated rollout. Automatic deployment **requires** gates, honouring BRD §2.3 ("no automatic retraining and promotion without configurable quality gates"). Chain failures never turn a successful run into a failed one: they are isolated in savepoints. | §2.3, §2.4 step 5 |
| E-23 | **Canary analysis.** Canary and baseline revisions are compared on live traffic since rollout: error-rate delta, p95 ratio, minimum sample size and bake time. Verdicts are `observing → healthy → pass` or `fail`, with auto-promote and auto-abort, and the analysis state is visible in the console. | FR-SH-08/09, §11.2 |
| E-24 | **Auto-rollback policy.** Per-deployment limits apply within a time window after rollout. The rollback is itself a new, audited revision and is never re-triggered on rollback revisions, which prevents rollback loops. | §11.3, Phase 3 |
| E-25 | **Deterministic replay.** Captured requests are replayed oldest-first. Payloads tokenised by privacy masking are skipped, never sent. Results are logged under role `replay` and excluded from service metrics. | FR-SH-07, §12.4 |
| E-26 | **Model cards.** Generated documentation with auto-detected limitations: validation findings, small data, class imbalance, live drift, and online-vs-offline quality gaps. Authored sections cover intended use, out-of-scope uses and ethics. Rendered as HTML (print → PDF), Markdown or JSON. | BO-05, §15 |
| E-27 | **Backups & schema upgrades.** Online-consistent SQLite backups. Restore rewrites artifact URIs when the home moves. Additive, audited schema upgrades at start-up. | NFR-14, NFR-10 |
| E-28 | **Credential hygiene.** API key expiry with lifetime-preserving rotation, plus CSP/HSTS/Permissions-Policy headers. | §12.1, §12.3 |
| E-29 | **SQLite correctness under concurrency.** `BEGIN IMMEDIATE` transactions, and no database locks held across network calls. | NFR-04 |

## 4. Items intentionally deferred (unchanged from v1.0 scope)
Multi-tenant billing, fine-grained RBAC and approval workflows (the data model is ready),
enterprise SSO (OIDC), Temporal/Argo adapters, gRPC and streaming inference, distributed
training, and Hugging Face fine-tuning. See the [roadmap](../README.md#roadmap).
