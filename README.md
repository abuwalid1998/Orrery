<p align="center">
  <img src="docs/assets/orrery-banner.svg" alt="Orrery — every model, in perfect orbit" width="100%"/>
</p>

<p align="center">
  <a href="https://github.com/abuwalid1998/Orrery/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/abuwalid1998/Orrery/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%E2%80%933.13-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-control%20plane-009688?logo=fastapi&logoColor=white">
  <img alt="React" src="https://img.shields.io/badge/React%20%2B%20TS-console-61DAFB?logo=react&logoColor=black">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white">
  <img alt="Kubernetes" src="https://img.shields.io/badge/Helm-Kubernetes-326CE5?logo=kubernetes&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-d9a441">
</p>

<p align="center">
  <b>One control plane for the whole machine-learning lifecycle, running wherever your compute lives.</b><br/>
  Your laptop, a VM in the basement, a GPU box behind a firewall, or a Kubernetes cluster:<br/>
  ingest → validate → train → track → register → gate → deploy → monitor → shadow-test → roll back.
</p>

<p align="center">
  <a href="#-quickstart-60-seconds">Quickstart</a> ·
  <a href="docs/GETTING_STARTED.md">Getting started</a> ·
  <a href="docs/MODEL_BUILDING.md">Build models</a> ·
  <a href="docs/LLM_GUIDE.md">LLMs</a> ·
  <a href="docs/RAG_GUIDE.md">RAG</a> ·
  <a href="docs/ACCESS_CONTROL.md">SSO & roles</a> ·
  <a href="#-a-tour">Tour</a> ·
  <a href="#-architecture">Architecture</a> ·
  <a href="#-run-it-anywhere">Run anywhere</a> ·
  <a href="docs/SPEC_REVIEW.md">Spec review</a> ·
  <a href="docs/API_GUIDE.md">API</a> ·
  <a href="#-roadmap">Roadmap</a>
</p>

<p align="center">
  <img src="docs/assets/overview.png" alt="Orrery console — overview" width="100%"/>
</p>

---

## ✦ Why Orrery?

An [orrery](https://en.wikipedia.org/wiki/Orrery) is the brass clockwork model that keeps every
planet on its own orbit around one sun. That is the design: **one control plane, many models,
each on its own orbit** of versions, deployments and feedback, and you can see all of them at once.

| | |
|---|---|
| 🪐 **Runs anywhere** | `pip install` + `orrery up` on a laptop (SQLite, no services needed). The same binary runs on PostgreSQL + S3 + Kubernetes in production. |
| 🛰️ **Outbound-only agents** | Remote servers never open an inbound port. Agents dial out, claim leased jobs and keep serving even if the control plane goes down. |
| 🧪 **Validation is a gate** | 15 rule types (nulls, leakage, PII, balance, ranges…) with `PASS / PASS_WITH_WARNINGS / FAIL`, remediation hints and **audited overrides**. |
| 🧬 **Reproducible by construction** | Every run pins the data digest, code digest, params, seed, libraries and hardware. Every model is an immutable, digest-addressed package. |
| 🚦 **Safe rollouts** | Health checks + smoke tests before switching. A failed rollout leaves the previous revision serving. Rollback, canary, shadow and blue/green included. |
| 🔭 **Honest monitoring** | Latency/errors/resources, PSI drift per feature, prediction drift, and **online accuracy only from real labels**, never guessed. |
| 🪪 **Enterprise access** | **Single sign-on** with Entra ID, Okta, ADFS or Keycloak (OpenID Connect + PKCE), groups mapped to **project roles** (viewer, approver, editor, owner), and **four-eyes approvals** for production promotions, gate overrides and protected environments. |
| 🔐 **Accountable** | Argon2id, scoped API keys, encrypted secrets / Vault, and a **SHA-256 hash-chained audit trail** you can verify and export to your SIEM. |
| 🤖 **Autopilot with guardrails** | Scheduled or alert-triggered retraining → quality gates → canary with automatic analysis → promote or abort. A regressing rollout rolls itself back. |
| 🔌 **Plug-and-play for developers** | Every deployment ships a contract-generated OpenAPI spec plus cURL/Python/JS/TS/Java snippets, retry guidance and a playground. |
| 🧠 **Models from scratch, guided** | The **Model Builder** asks what you want (supervised, unsupervised or generative), an advisor ranks algorithms for *your* data with reasons, parameters are typed and range-checked, and auto-tuning searches them for you. |
| 💬 **LLMs, your way** | Fine-tune open LLMs with **LoRA / QLoRA**, deploy them, and call them, along with OpenAI, Azure OpenAI, Claude, vLLM or Ollama, through **one OpenAI-compatible gateway** with PII redaction, guardrails, fallback, rate limits and cost tracking. |
| 📚 **RAG with a quality gate** | Build **versioned knowledge bases** from PDFs, Word, HTML and FAQs into the built-in store, **Qdrant** or **pgvector**; every version is validated (extraction, duplicates, PII, self-retrieval) before it serves. Connect any LLM for cited answers, and test with hit rate, faithfulness and answer accuracy. |
| ✅ **Ready before you deploy** | A **preflight** checks the target first: tooling, artifact integrity, library versions vs. training, disk, GPU, and a dry-run load + smoke test with memory measurement. Isolated per-model environments pin the training versions. |

## 🚀 Quickstart (60 seconds)

```bash
pip install "git+https://github.com/abuwalid1998/Orrery.git"
orrery up            # → http://localhost:8600   (admin password is printed & saved to ~/.orrery)
orrery demo          # in a second terminal: seeds a full credit-risk project end-to-end
```

> On Windows, if PowerShell says `orrery` is not recognized, run `python -m orrery up` instead. pip installed the
> command into a Scripts folder that is not on PATH ([details](docs/GETTING_STARTED.md#0-install-and-start)).

**First time?** Sign in and the **system tour** opens by itself. Then follow **Get started** in the sidebar: seven guided
steps take an example dataset (or one from **Hugging Face** or **Kaggle**) to a validated, deployed model you can call.
→ [Getting Started guide](docs/GETTING_STARTED.md) (console, Python and cURL versions).

`orrery demo` instead seeds a full showcase project. It uploads and validates a dataset, trains two candidates,
evaluates them against quality gates, deploys one, shadow-tests the other, then streams traffic with drift and
label feedback, so every screen in the console has data to show.

<p align="center"><img src="docs/assets/guide-3-review.png" alt="Getting started guide" width="49%"/> <img src="docs/assets/tour-5-data.png" alt="System tour" width="49%"/></p>

<details>
<summary><b>…or with the Python SDK</b></summary>

```python
from orrery.sdk import Client

ml = Client("http://localhost:8600", username="admin", password="…")
project = ml.get_or_create_project("churn")
ds  = ml.upload_dataset(project["id"], "customers", "customers.csv", target_column="churned")  # validated on upload
run = ml.wait_run(ml.train(project["id"], ds["id"], "gradient_boosting", register_as="churn")["id"])
ml.wait_evaluation(ml.evaluate(run["model_version_id"], ds["id"], [{"metric": "roc_auc", "op": ">=", "threshold": 0.8}])["id"])
dep = ml.wait_deployment(ml.deploy(project["id"], "churn", run["model_version_id"])["id"])

app = Client("http://localhost:8600", api_key="ork_…")                      # what an application developer uses
print(app.predict("churn", {"tenure": 14, "plan": "pro", "monthly_spend": 42.5}).outputs)
```
</details>

## 🔭 A tour

<table>
  <tr>
    <td width="50%"><img src="docs/assets/llm-playground-stream.png" alt="Streaming playground with feedback"/><br/><sub><b>Production LLMs (v0.7):</b> token streaming, cited RAG answers with a faithfulness score, and thumbs up/down feedback that feeds quality alerts.</sub></td>
    <td width="50%"><img src="docs/assets/kb-sources.png" alt="Knowledge-base sources"/><br/><sub><b>Knowledge sources (v0.7):</b> sync from SharePoint, S3, sitemaps and web pages on a schedule; every change is rebuilt and validated.</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/approval.png" alt="Four-eyes approval"/><br/><sub><b>Four-eyes approvals (v0.6):</b> a gate override waits for a second person; the approver sees exactly what will run.</sub></td>
    <td width="50%"><img src="docs/assets/members-roles.png" alt="Members and roles"/><br/><sub><b>Roles & policy (v0.6):</b> project roles, including ones granted by SSO groups, and the approval policy.</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/rag-assistant.png" alt="RAG assistant"/><br/><sub><b>RAG assistant (v0.5):</b> answers from your documents with numbered citations, and says it doesn't know when they don't cover the question.</sub></td>
    <td width="50%"><img src="docs/assets/rag-validation.png" alt="Knowledge base validation"/><br/><sub><b>Knowledge base gate (v0.5):</b> every build is an immutable version checked for extraction, duplicates, PII, embedding health and self-retrieval.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/assets/rag-evaluation.png" alt="RAG evaluation"/><br/><sub><b>RAG evaluation (v0.5):</b> hit rate, answer accuracy, faithfulness and "don't know" handling, with an optional LLM judge and quality gates.</sub></td>
    <td><img src="docs/assets/rag-search.png" alt="Hybrid search"/><br/><sub><b>Hybrid search (v0.5):</b> vector and BM25 results fused, with sections, page numbers and scores.</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/model-builder.png" alt="Model Builder"/><br/><sub><b>Model Builder (v0.4):</b> choose a goal, and the advisor ranks algorithms for your data with reasons. Pick several to train competing candidates.</sub></td>
    <td width="50%"><img src="docs/assets/llm-studio.png" alt="LLM Studio"/><br/><sub><b>LLM Studio (v0.4):</b> one OpenAI-compatible endpoint for hosted, self-hosted and fine-tuned LLMs, with guardrails, fallback and cost tracking.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/assets/readiness.png" alt="Readiness preflight"/><br/><sub><b>Readiness preflight (v0.4):</b> platform, model, environment and network checks plus a dry-run load and smoke test before anything goes live.</sub></td>
    <td><img src="docs/assets/run.png" alt="Training run"/><br/><sub><b>Training runs:</b> live logs, streamed curves and a full reproducibility record.</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/deployment.png" alt="Deployment live metrics"/><br/><sub><b>Deployment dashboard:</b> throughput, p50/p95/p99, errors, CPU/memory, replica health.</sub></td>
    <td width="50%"><img src="docs/assets/deployment-drift.png" alt="Drift and online quality"/><br/><sub><b>Drift & quality:</b> PSI per feature against the training profile; online metrics from real feedback labels.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/assets/model-lineage.png" alt="Model lineage"/><br/><sub><b>Lineage:</b> source data → validated snapshot → training run → immutable version → deployments.</sub></td>
    <td><img src="docs/assets/testing.png" alt="Shadow testing"/><br/><sub><b>Shadow tests:</b> mirrored traffic and agreement, latency and error comparison with zero user impact.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/assets/deployment-integrate.png" alt="Integration kit"/><br/><sub><b>Integration kit:</b> OpenAPI, schemas and ready-to-paste snippets generated from the live contract.</sub></td>
    <td><img src="docs/assets/audit.png" alt="Audit log"/><br/><sub><b>Audit:</b> append-only, hash-chained and verifiable, with actor, target, result and correlation ID.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/assets/deployment-canary.png" alt="Automatic canary analysis"/><br/><sub><b>Canary analysis (v0.2):</b> a gated retrain rolls out at 10% and is promoted or aborted from live error and latency data.</sub></td>
    <td><img src="docs/assets/automation.png" alt="Automation"/><br/><sub><b>Automation (v0.2):</b> cron and alert-triggered retraining, pipelines, ingestion and regression suites.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/assets/model-card.png" alt="Model card"/><br/><sub><b>Model cards (v0.2):</b> generated from lineage, validation, evaluation and live telemetry; print to PDF.</sub></td>
    <td><img src="docs/assets/deployment-drift.png" alt="Drift"/><br/><sub><b>Monitoring:</b> per-feature PSI drift against the training profile; online metrics only from real labels.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/assets/automation.png" alt="Automation"/><br/><sub><b>Schedules & triggers:</b> nightly pipelines, scheduled ingestion and gated retraining.</sub></td>
    <td><img src="docs/assets/login.png" alt="Sign in"/><br/><sub><b>Dark & light themes</b> and an observatory-inspired console that works offline/air-gapped (fonts bundled, no CDNs).</sub></td>
  </tr>
</table>

## 🧭 What's inside

| Lifecycle stage | Capabilities |
|---|---|
| **Data** | Upload CSV/TSV/JSON/JSONL/Parquet/Avro/ORC/Excel/text · **import from Hugging Face & Kaggle** · 5 built-in example datasets · SQL (any SQLAlchemy DB, incremental), S3/MinIO, HTTP connectors · immutable Parquet snapshots · profiling & preview · 15-rule validation gate · lineage |
| **Pipelines** | DAG preprocessing/feature engineering as code: 20 reusable ops (impute, encode, scale, split, join…), versioned, executed on agents, step-level status & logs |
| **Model building** | **Model Builder** wizard · learning types (supervised / unsupervised / generative) · **algorithm advisor** (problem inference, ranked algorithms with reasons, imbalance & contamination handling) · typed, range-checked parameters · **auto-tuning** (cross-validated random/grid search, auto-k for clustering) · multi-candidate runs |
| **Training** | Classification & regression (LR, RF, HistGB, ExtraTrees, MLP, Ridge, kNN, XGBoost, LightGBM, PyTorch) · **clustering** (k-means, GMM, BIRCH) · **anomaly detection** (Isolation Forest, LOF, One-class SVM) · **PCA** · **LLM fine-tuning (LoRA / QLoRA / full)** · or **your own `train.py`** · isolated workers · live logs & curves · cancel/retry/retrain |
| **RAG** | Knowledge bases from PDF/DOCX/HTML/Markdown/CSV/JSON or dataset columns · recursive/markdown/fixed chunking with sections & page numbers · built-in, Hugging Face or API embeddings · **built-in, Qdrant, pgvector** stores · versioned builds with a **validation gate** · vector, BM25 & hybrid search · RAG routes with citations & PII redaction of retrieved text · **sources synced from SharePoint, S3, sitemaps & web pages** on a schedule · **prompt-injection** scanning, quarantine & stripping · **evaluation**: hit rate, MRR, answer accuracy, faithfulness, citations, unanswerable handling, LLM judge, gates |
| **LLMs** | **OpenAI-compatible gateway** (`/llm/v1`) for OpenAI, Azure OpenAI, Anthropic (official SDK, refusal fallback), vLLM/Ollama/TGI and fine-tuned deployments · PII redaction, blocked terms, enforced system prompts · per-key rate limits · fallback routes · **token streaming & tool calling** for every provider · **user feedback & answer-quality alerts** (thumbs-down rate, faithfulness, injection rate, time to first token) · token, cost & latency analytics · playground · copy-paste snippets |
| **Experiments** | Side-by-side comparison with data digest, code digest, params, seed and library versions |
| **Registry** | Families + immutable versions · stages (candidate → validated → staging → production → archived/deprecated) · aliases (`champion`) · signatures · lineage · package download |
| **Evaluation** | Task-aware metrics with definitions: classification, regression, clustering (silhouette, DB, CH, ARI/NMI), anomaly (precision/recall/ROC-AUC vs. labels), PCA, LLM (perplexity, exact match, token F1, sample answers) · **quality gates**, absolute or relative to production, fail-closed |
| **Deployment** | **Readiness preflight** (verdict ready / warnings / blocked, optional enforcement) · **isolated per-model environments** · Process / Docker / Kubernetes adapters · REST + batch · OpenAI-compatible chat for LLMs · contract-validated I/O · replicas, resources, timeouts · autoscaling · safe rolling, canary, rollback · manifest export |
| **Monitoring** | Live service + resource metrics · PSI feature & prediction drift · online quality from delayed labels · Prometheus `/metrics` · Grafana dashboard · reports (JSON/CSV) |
| **Testing** | Shadow deployments with sampling, masking and exclusion · scenario suites with assertions/tolerances · **deterministic replay of production traffic** · synthetic & fuzz traffic · promote shadow → primary |
| **Automation** | Cron & alert-triggered schedules for pipelines, ingestion, scenario suites and **controlled retraining** (latest data → gates → gated canary) · canary analysis with auto-promote/abort · auto-rollback policies |
| **Governance** | Generated **model cards** (HTML/PDF, Markdown, JSON) with auto-detected limitations · printable reports · expiring API keys |
| **Operations** | Alert rules (dedup, cooldown, auto-resolve) · email / webhook / Slack / Teams · in-app inbox · hash-chained audit with SIEM export · API keys · encrypted secrets / Vault · `orrery backup` / `restore` · automatic schema upgrades |
| **Access** | OpenID Connect single sign-on (Entra ID, Okta, ADFS, Keycloak, Ping, Google) with PKCE and JWKS-verified tokens · group → role mapping at every login · platform roles (admin, user) · project roles (viewer, approver, editor, owner) · API keys inherit their creator's rights · four-eyes approvals with policies per project · password login enabled / admins-only / disabled |

## 🏛️ Architecture

```mermaid
flowchart LR
    ENG([ML engineer]) --> API
    APP([Applications]) --> GW
    subgraph CP["Control Plane · one image, three modes"]
      API["Management API + Console<br/>/api/v1"]
      GW["Inference Gateway<br/>/inference/v1"]
      Q[("Durable job queue<br/>(leases · idempotency)")]
      DB[("PostgreSQL / SQLite<br/>metadata · hash-chained audit")]
      OBJ[("S3 / MinIO / filesystem<br/>datasets · model packages")]
    end
    subgraph EP["Execution Plane · anywhere"]
      AG["Environment Agent<br/>outbound-only"]
      W["Isolated workers<br/>train · evaluate · pipelines"]
      RT["Model runtimes<br/>process · Docker · K8s"]
    end
    API --> Q --> AG
    API --- DB & OBJ
    AG -- "heartbeat · claim · logs · artifacts" --> API
    AG --> W & RT
    GW -- "contract-validated" --> RT
    GW -. "async shadow mirror" .-> RT
```

- **Control Plane** coordinates and never runs user code or unpickles models.
- **Execution Plane** does the work close to data and GPUs and reconciles itself to the desired state.
- Deep dive: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · design decision: [ADR-0001](docs/adr/0001-durable-job-queue.md)

## 🌍 Run it anywhere

| Where | How |
|---|---|
| 💻 **Laptop / single VM** | `orrery up`: SQLite + local storage + embedded agent |
| 🐳 **Enterprise, single host** | `cp .env.example .env && docker compose up -d --build`: PostgreSQL, MinIO, separate API & gateway processes, agent, Prometheus, Grafana |
| ☸️ **Kubernetes** | `helm install orrery deploy/helm/orrery …`: HA API, autoscaled gateway, in-cluster agent deploying each model as its own Deployment + Service + HPA |
| 🛰️ **Hybrid / remote GPUs** | `orrery agent --url https://orrery.example.org --enroll ore_… --isolation docker` on any host that can reach the control plane |

Full guide, configuration reference and operations runbook: **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)**.

## 📐 Built from a specification

Orrery implements the *Enterprise MLOps Platform BRD / SRS / Technical Architecture v1.0*
([original](docs/spec/BRD-v1.0.md)). The spec was reviewed first, and **20 findings → 20 enhancements** were applied:
a concrete agent protocol, a tamper-evident audit chain, a model package format, revision state machines,
fail-closed quality gates, shadow privacy semantics and more.

- 📝 [Specification review & enhancements](docs/SPEC_REVIEW.md)
- ✅ [Requirements traceability matrix](docs/TRACEABILITY.md): every FR/NFR mapped to code
- 🧪 All 17 MVP acceptance scenarios (AT-01 … AT-17) are **automated tests** against a live control plane and real agents

```bash
pip install -e ".[dev]" && pytest          # unit + full acceptance suite
```

## 🔐 Security at a glance

Argon2id passwords · opaque, revocable sessions (`HttpOnly`, `SameSite=Strict`) · login throttling ·
scoped, project-restricted, rotatable API keys · secrets referenced as `secret://…` (Fernet-encrypted or Vault KV v2), never stored in config ·
SHA-256 verification of data and models before every use · signed, expiring artifact URLs ·
non-root, read-only, capability-dropped runtime containers · scrubbed worker environments with memory limits ·
hash-chained audit with secret redaction. Report vulnerabilities via [SECURITY.md](SECURITY.md).

## 🗺️ Roadmap

- [x] **Phase 1, Foundation:** login, projects, ingestion, validation gate, pipelines, training, tracking, registry, gates, packaging, local & remote deployment, REST + OpenAPI, dashboards, audit, notifications
- [x] **Phase 2 (partial):** Kubernetes adapter, XGBoost/LightGBM/PyTorch, batch inference, Prometheus, drift, delayed-label quality, autoscaling, canary, webhooks/Slack/Teams, reports
- [x] **Phase 3:** shadow deployments, scenario suites, synthetic/fuzz traffic, request replay, champion/challenger promotion, scheduled pipelines, retraining triggers, automated rollback policies *(v0.2)*
- [x] Model cards, printable/PDF reports, backups, schema upgrades, API key expiry *(v0.2)*
- [x] Model Builder & algorithm advisor, unsupervised learning, auto-tuning, LLM LoRA/QLoRA fine-tuning, OpenAI-compatible LLM gateway, deployment preflight & isolated environments *(v0.4)*
- [x] RAG: versioned knowledge bases, built-in/Qdrant/pgvector stores, validation gate, hybrid search, cited answers, evaluation *(v0.5)*
- [x] Token streaming & tool calling through the gateway, prompt-injection defences, feedback & answer-quality alerts, scheduled knowledge-base sync from SharePoint/S3/web *(v0.7)*
- [ ] vLLM serving adapter · TensorFlow adapter · gRPC & event-driven inference
- [ ] OpenTelemetry tracing · fairness / segment metrics in evaluations
- [ ] Temporal/Argo orchestration adapter
- [x] **Phase 4 (core):** OpenID Connect SSO, platform & project roles, four-eyes approval workflows *(v0.6)*
- [ ] SAML 2.0 · SCIM user provisioning · multi-tenancy

## 🗂️ Repository layout

```
src/orrery/
├── app.py · cli.py · sdk.py · gateway.py    control plane, CLI, Python SDK, inference gateway
├── api/                                       management API routers
├── services/                                  jobs · data · lifecycle · deployments · monitoring · notify
├── agent/                                     execution-plane agent + process/docker/kubernetes adapters
├── ml/  runtime/  data/  deploy/              training, packaging, serving, connectors, validation, manifests
└── console_dist/                              built web console (shipped inside the wheel)
console/                                       React + TypeScript source
deploy/                                        Dockerfile · Helm chart · Prometheus/Grafana
docs/                                          spec review · architecture · deployment · API · traceability · ADRs
tests/                                         unit tests + AT-01…AT-17 acceptance suite
```

## 🤝 Contributing

Issues and PRs are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md).
Console dev loop: `orrery up` in one terminal, `npm --prefix console run dev` in another (Vite proxies `/api` to `:8600`).

## 📄 License

[Apache License 2.0](LICENSE)

See [CHANGELOG.md](CHANGELOG.md) for release notes.

<p align="center"><sub>Built with brass, starlight and a healthy fear of silent model failures. ✦</sub></p>
