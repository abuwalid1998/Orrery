# Requirements Traceability

Status key: ✅ implemented & tested · 🟢 implemented · 🟡 partial · 🗺️ roadmap

## Functional requirements

| ID | Requirement (abridged) | Status | Where |
|---|---|---|---|
| FR-AUTH-01..04 | Login/logout, Argon2id, session expiry & revocation, identity on audit | ✅ | `api/auth.py`, `security.py`, AT-15, `test_session_revocation` |
| Phase 4 | SSO (OIDC), RBAC, approval workflows | ✅ | `services/sso.py`, `access.py`, `services/approvals.py`, `tests/test_access.py` (SAML, SCIM 🗺️) |
| FR-WS-01..03 | Projects, contents, tags/description/status | 🟢 | `api/workspace.py` |
| FR-DATA-01 | CSV/TSV/JSON/JSONL/Parquet/Avro*/ORC/Excel/text upload | ✅ | `data/connectors.py` (*Avro needs `fastavro`) |
| FR-DATA-02 | Image/audio/video adapters | 🗺️ | connector registry seam |
| FR-DATA-03/04 | Relational DB / object storage connectors | 🟢 | `sql`, `s3`, `http`, `file` connectors |
| FR-DATA (ext.) | Public dataset hubs | ✅ | `huggingface`, `kaggle` connectors, `tests/test_hub_and_guide.py` |
| BO-07 | Developer adoption: guided onboarding | ✅ | Getting Started guide, system tour, example datasets, `test_getting_started_flow_end_to_end` |
| FR-DATA-05 | Scheduled/event-triggered ingestion | ✅ | `ingest` schedules (cron/alert) — `services/automation.py` |
| FR-DATA-06 | Streaming connectors | 🗺️ | |
| FR-DATA-07 | Source metadata, schema, refresh config | 🟢 | `DataSource` |
| FR-DATA-08 | Incremental ingestion | 🟢 | `SQLConnector.read_incremental` (cursor persisted) |
| FR-DATA-09 | Versioned immutable snapshots | ✅ | content-addressed Parquet, AT-01 |
| FR-DATA-10 | Lineage source → transforms → run → model | ✅ | `lineage` on datasets/versions, `test_pipeline_produces_versioned_lineage` |
| FR-DATA-11 | Preview, profiling, schema inspection | 🟢 | `/datasets/{id}/preview`, profiles |
| FR-DATA-12 | Retention/deletion policies | 🟡 | telemetry retention; backups (`orrery backup`); dataset deletion 🗺️ |
| Validation gate | PASS / PASS_WITH_WARNINGS / FAIL, remediation, blocking, audited override | ✅ | `data/validation.py`, AT-02 |
| FR-FE-01..08 | Reusable DAG pipelines, config-as-code, versioned, run on agents, step logs | ✅ | `data/transforms.py`, `services/lifecycle.py` |
| FR-FE-02 (visual) | Visual composition | 🟡 | DAG visualisation; editing is code-first |
| FR-FE-06 | Scheduled & event-triggered pipelines | ✅ | `pipeline` schedules, `test_due_cron_schedule_fires_pipeline` |
| FR-TRAIN-01..03 | Templates/custom code, local/remote/cluster, resource limits | ✅ | AT-03, AT-04 |
| FR-TRAIN-04 | sklearn, XGBoost, LightGBM, PyTorch, TF, HF via adapters | 🟡 | sklearn/XGB/LGBM/PyTorch/HF transformers ✅; TF 🗺️ |
| FR-TRAIN-05 | LoRA/QLoRA fine-tuning | ✅ | `ml/llm.py`, `tests/test_llm.py::test_finetune_llm_deploy_and_chat` |
| Training (ext.) | Learning types, algorithm advisor, typed params, auto-tuning, unsupervised tasks | ✅ | `ml/templates.py`, `services/advisor.py`, `tests/test_model_builder.py` |
| Serving (ext.) | OpenAI-compatible LLM gateway: providers, guardrails, fallback, usage | ✅ | `llm_gateway.py`, `tests/test_llm.py` |
| LLM production (ext.) | Token streaming, tool calling, prompt-injection defences, feedback, answer-quality alerts | ✅ | `llm_gateway.py`, `rag/injection.py`, `services/monitoring.py`, `tests/test_llm_production.py` |
| RAG sources (ext.) | Web, sitemap, SharePoint and S3 sources with scheduled, validation-gated refresh | ✅ | `services/kb_sources.py`, `tests/test_llm_production.py` |
| RAG (ext.) | Knowledge bases, vector stores (built-in/Qdrant/pgvector), validation gate, hybrid search, cited answers, evaluation | ✅ | `rag/`, `services/knowledge.py`, `tests/test_rag.py` |
| Deployment (ext.) | Readiness preflight, isolated environments | ✅ | `services/preflight.py`, `agent/envs.py`, `tests/test_preflight.py` |
| FR-TRAIN-06/07 | Code rev, params, env, data version, seed; metrics/logs/artifacts | ✅ | `TrainingRun`, metric streaming |
| FR-TRAIN-08 | Stop/cancel/retry/inspect | ✅ | cancel via lease channel, retry/retrain |
| FR-TRAIN-09 | Distributed training | 🗺️ | |
| FR-TRAIN-10 | Register successful output as candidate | ✅ | `register_as` |
| FR-TRAIN-11 | Resume from checkpoint | 🗺️ | |
| FR-TRAIN-12 | Hardware utilisation | 🟡 | host + runtime env captured |
| FR-REG-01..08 | Families/versions, artifacts, signature, stages, lineage, aliases, immutability, history | ✅ | `services/lifecycle.py`, AT-05 |
| FR-TEST-01..05 | Evaluation, task-aware metrics, gates, runtime compatibility, package | ✅ | `ml/metrics.py`, OMP |
| FR-TEST-06 | Vulnerability scanning | 🗺️ | (CI hook recommended: Trivy/Grype) |
| FR-TEST-07 | Scenario suites | ✅ | `/scenario-suites` |
| FR-DEP-01..03 | Deploy version to target; process/Docker/K8s adapters; REST | ✅ | AT-06, AT-07 |
| FR-DEP-04 | gRPC / event-driven | 🗺️ | |
| FR-DEP-05 | Online + batch | ✅ | `/batch`, `test_batch_inference_and_reports` |
| FR-DEP-06/07 | Contract definition + request/response validation | ✅ | AT-08 |
| FR-DEP-08/09 | Resources, replicas, timeout; manual + auto scaling | ✅ | AT-09, autoscaler |
| FR-DEP-10 | Rolling, canary, blue/green | 🟢 | safe rolling (= blue/green on host), canary split |
| FR-DEP-11/12/13 | Health/readiness, rollback, rollout history w/ digests | ✅ | AT-10, rollback test |
| FR-DEP-14 | Endpoint auth & exposure | ✅ | scoped API keys, `auth_required` |
| FR-DEP-15 | Manifest export | 🟢 | kubernetes / compose / systemd / json |
| Integration kit | URL, OpenAPI, schema, auth, cURL/Python/JS/TS/Java, errors, retry advice | ✅ | `/deployments/{id}/integration` |
| FR-MON-01..03 | Live dashboard; RPS/latency/errors/availability; CPU/mem/replicas/restarts | ✅ | AT-12 |
| FR-MON-04 | Prediction metadata under privacy controls | ✅ | sampling + masking |
| FR-MON-05 | Feature & prediction drift | ✅ | PSI per feature + prediction PSI |
| FR-MON-06 | Quality with delayed labels | ✅ | feedback API |
| FR-MON-07/08/10 | Thresholds, time-window reports, multi-level views | 🟢 | |
| FR-MON-09 | CSV & PDF export | ✅ | CSV + print-ready HTML (`fmt=html` → Save as PDF); model cards |
| FR-MON-11 | Sampling & retention | 🟢 | `ORRERY_PAYLOAD_SAMPLE_RATE`, `TELEMETRY_RETENTION_DAYS` |
| FR-MON-12 | Correlation of predictions/logs/deployments | 🟢 | request & correlation IDs |
| FR-SH-01/02/05/06 | Shadow deploy, sampled mirroring, comparison, latency/errors | ✅ | AT-13/14 |
| FR-SH-03/04 | Synthetic/fuzz traffic, scenario suites | ✅ | `/synthetic-traffic` |
| FR-SH-07 | Deterministic replay | ✅ | `POST /deployments/{id}/replay`, `test_replay_captured_traffic` |
| FR-SH-08/09 | Canary & A/B; stop/pause/promote on thresholds | ✅ | canary analysis auto-promote/abort, `test_retrain_chain_evaluates_gates_and_canary_auto_promotes` |
| Phase 3 | Retraining triggers, automated rollback policies | ✅ | `test_auto_rollback_when_new_revision_errors`, `test_alert_triggers_scenario_schedule` |
| FR-AL-01..04/07 | Deployment events, health, thresholds, email + in-app, history/ack | ✅ | AT-11 |
| FR-AL-05/06 | Webhook/Slack/Teams; severity, dedup, cooldown | 🟢 | escalation 🗺️ |
| §3.12 Audit | Every significant operation with full context; append-only; SIEM export | ✅ | AT-15, hash chain |

## Non-functional requirements

| ID | Status | Notes |
|---|---|---|
| NFR-01 Scalability | 🟢 | stateless API/gateway replicas; leader-elected loops; gateway `--workers` |
| NFR-02 Availability | ✅ | runtimes independent of control plane (AT-16) |
| NFR-03 Performance | 🟡 | p50 ≈ 11 ms gateway→runtime locally; formal load tests 🗺️ |
| NFR-04 Reliability | ✅ | leases, retries, reconcile (AT-17) |
| NFR-05 Security | 🟢 | TLS at ingress; S3 SSE; Fernet/Vault secrets |
| NFR-06 Isolation | ✅ | subprocess/containers; never in control plane |
| NFR-07 Portability | ✅ | localhost · VM · Docker · Kubernetes |
| NFR-08 Extensibility | 🟢 | registries: connectors, rules, ops, templates, flavors, adapters, channels |
| NFR-09 Observability | 🟢 | Prometheus metrics, structured logs, correlation IDs (OTel tracing 🗺️) |
| NFR-10 Maintainability | 🟢 | `/api/v1`, OpenAPI, versioned contracts |
| NFR-11 Data governance | 🟡 | lineage, PII scan, masking; deletion workflows 🗺️ |
| NFR-12 Reproducibility | ✅ | data/code digests, params, seed, env, libraries |
| NFR-13 Interoperability | 🟢 | Parquet, JSON Schema, OpenAPI, ONNX flavor |
| NFR-14 DR | 🟢 | `orrery backup/restore` (SQLite); PostgreSQL/S3 native backups; automatic additive schema upgrades |
| NFR-15 Auditability | ✅ | hash-chained, verifiable |

## Acceptance scenarios (all automated in `tests/test_acceptance.py`)

| AT | Test |
|---|---|
| AT-01 | `test_at01_upload_valid_csv` |
| AT-02 | `test_at02_malformed_dataset_fails_with_report` |
| AT-03 | `test_at03_train_locally_tracks_logs_and_metrics` |
| AT-04, AT-06 | `test_at04_at06_remote_agent_train_and_deploy` |
| AT-05 | `test_at05_model_registered_immutable` |
| AT-07 | `test_at07_deploy_locally_and_call_rest` |
| AT-08 | `test_at08_invalid_input_structured_error` |
| AT-09 | `test_at09_manual_scale_recorded` |
| AT-10 | `test_at10_failed_rollout_keeps_previous_healthy` |
| AT-11 | `test_at11_alert_fires_on_threshold` |
| AT-12 | `test_at12_dashboard_metrics` |
| AT-13, AT-14 | `test_at13_14_shadow_does_not_change_primary` |
| AT-15 | `test_at15_audit_trace` |
| AT-16 | `test_at16_agent_disconnect_detected` |
| AT-17 | `test_at17_restart_reconciles_without_duplicates` |
