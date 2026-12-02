# Changelog

All notable changes to Orrery. Versions follow [Semantic Versioning](https://semver.org/).

## [0.7.0] — "Beacon" — 2026-12-02

### Added
- **Token streaming** through the LLM gateway for every provider. See [LLM_GUIDE.md](docs/LLM_GUIDE.md).
  - OpenAI, Azure OpenAI and OpenAI-compatible servers are relayed chunk by chunk. Claude streams through the
    official SDK, with refusal fallback still on. Fine-tuned deployments stream from the model runtime.
  - RAG routes stream too, with citations and quality scores in the final chunk.
  - The final chunk carries usage, cost and time to first token. A fallback route is used only before the first
    token is sent.
  - Servers that ignore `stream: true` and answer with one JSON completion are converted into chunks.
- **Tool calling**: OpenAI-format `tools` / `tool_choice` / `tool_calls` pass through to OpenAI-style providers and
  are converted for Claude in both directions, including tool results in the history and streamed tool-call arguments.
- **Prompt-injection defences** for RAG:
  - Chunks are scanned at build time. A new `prompt_injection` validation check names the affected documents, and
    `chunking.quarantine_injection` keeps those passages out of the index.
  - Retrieved passages are scanned again at answer time: `injection: strip` (the default), `flag` or `off` per route.
  - Sources are spotlighted as untrusted in the system prompt.
  - `guardrails.detect_injection: "block"` rejects injection attempts in user messages on any route.
- **Feedback and answer quality**:
  - `POST /llm/v1/feedback` records thumbs up/down or a 1–5 rating on an answer.
  - Each RAG answer is scored for faithfulness, citations, "don't know" and injected passages.
  - Usage per route adds satisfaction, faithfulness, "don't know" rate, injection rate and time to first token.
- **LLM alert rules** on a route: `llm_thumbs_down_rate`, `llm_faithfulness`, `llm_unknown_rate`,
  `llm_injection_rate`, `llm_error_rate`, `llm_p95_latency_ms`, `llm_ttft_p95_ms` and `llm_cost_usd`.
- **Knowledge-base sources** with automatic refresh. See [RAG_GUIDE.md](docs/RAG_GUIDE.md).
  - Source types: web pages and files, website sitemaps, SharePoint document libraries (Microsoft Graph, client
    credentials) and S3 / MinIO buckets.
  - Each sync adds, updates and removes documents using ETags or content digests. A new version is built only when
    something changed, and it goes through the validation gate.
  - Sync on demand, or on a schedule with the new `kb_refresh` automation action.
  - Only `http(s)` URLs are accepted; cloud metadata and link-local addresses are refused.
- **Console**:
  - Playground: streaming with a stop button, thumbs up/down, and citations with quality scores.
  - Usage: quality columns, a feedback column, and answer-quality alert rules.
  - Knowledge bases: a **Sources & refresh** tab with test, sync and schedule.
  - Routes: a prompt-injection blocking option.
  - Automation: the knowledge-base refresh action.
- **SDK**: `chat_stream()`, `llm_feedback()`, `add_knowledge_source()` and `refresh_knowledge_base()`.

### Changed
- Loading the embedding model for a build or a search no longer happens inside a database transaction.
- Request log entries gain `quality`, `ttft_ms`, `streamed` and feedback fields, added on upgrade.
- Optional dependency for S3 sources: `orrery[s3]` (boto3).

## [0.6.0] — "Guardian" — 2026-12-01

### Added
- **Single sign-on with OpenID Connect**: Microsoft Entra ID (Azure AD), Okta, ADFS 2016+, Keycloak, Ping, Auth0
  and Google. See [ACCESS_CONTROL.md](docs/ACCESS_CONTROL.md).
  - **Flow**: authorization code with PKCE, plus state and nonce; ID tokens are verified against the provider's
    signing keys (signature, issuer, audience, expiry); login state is single-use.
  - **Accounts**: users are created at first sign-in, allowed e-mail domains can be set, and an SSO account never
    takes over an existing local account.
  - **Group mappings** to platform and project roles are applied at every sign-in; memberships granted by a group
    are removed when the user leaves it.
  - **Console**: "Continue with …" buttons on the sign-in page, and identity-provider settings with presets, group
    mappings and a connection test.
- **Roles**:
  - Platform roles: admin and user.
  - Project roles: viewer, approver, editor and owner, enforced on every project endpoint.
  - API keys act with their creator's permissions.
  - Users, identity providers, environments, agents and organisation-wide secrets, routes and channels are
    administrator-only.
  - A project keeps at least one owner, and the platform at least one administrator.
- **Four-eyes approvals**: per-project policies cover production promotion, quality-gate overrides, knowledge-base
  overrides and protected environments.
  - The action becomes a request, and a different approver approves or rejects it.
  - Approved actions run on behalf of the requester.
  - Every step is audited and notified, and requests expire.
  - Console: an **Approvals** page with a pending count, and request details showing exactly what will run.
- **Members API** with roles; `PATCH /users/{id}` changes role or status; `/auth/me` returns roles and permissions
  per project.
- **Password sign-in policy**: `ORRERY_LOCAL_LOGIN=enabled | admins_only | disabled`.

### Changed
- On upgrade, the first account becomes the administrator. Project creators stay owners; other members become
  editors.
- `GET /users` returns only names to non-administrators.
- New dependency: `pyjwt[crypto]`.

### Fixed
- **Intermittent "database is locked" (30-second stalls).** Upload endpoints (datasets, model packages, agent
  artifacts, knowledge documents, custom training code) and the gateway's feedback/batch endpoints did blocking
  SQLite work on the server's event loop. While one of them waited for the lock, a transaction that needed the event
  loop to commit could never finish. These endpoints now run in worker threads, and a test forbids async endpoints
  that use a database session. The cause was found with the slow-transaction logging added in 0.5.

## [0.5.0] — "Library" — 2026-11-30

### Added
- **Knowledge bases (RAG)**, in the console under *Knowledge Bases*. See [RAG_GUIDE.md](docs/RAG_GUIDE.md).
  - **Documents**: PDF (with page numbers) and DOCX via `orrery[rag]`, Markdown, HTML (scripts and styles
    dropped), text, CSV/TSV, JSON/JSONL, pasted text, or a text column of a dataset. Duplicates are detected by
    digest.
  - **Chunking**: recursive, markdown (keeps heading paths as sections) or a fixed window. Optional PII redaction
    before indexing.
  - **Embeddings**: built-in offline lexical embedder; local Hugging Face encoders; any OpenAI-compatible embeddings
    API through an LLM connection (OpenAI, Azure OpenAI, Ollama, vLLM, TEI).
  - **Vector stores**: built-in (Orrery storage, exact search), **Qdrant** (REST) and **PostgreSQL + pgvector**.
    Versions are stored side by side, so activation and rollback are instant.
  - **Versioned builds** in a durable, leader-elected background loop, each with a content digest, statistics and a
    build log.
  - **Validation gate** for every version: extraction, encoding, short documents, duplicates, chunk sizes,
    truncation, personal data, embedding health, store consistency and a self-retrieval test. Versions that don't
    fail are activated automatically; a `FAIL` version needs an audited override.
  - **Search**: vector, BM25 keyword and hybrid (reciprocal rank fusion), with a minimum similarity threshold.
- **Connect an LLM**: `rag` routes in the LLM gateway.
  - Retrieve, ground the prompt with numbered sources, answer through any LLM route or fine-tuned deployment, and
    return `orrery.citations`.
  - The route's PII redaction also covers retrieved passages.
  - Works with any OpenAI client. `Client.ask()` returns answer and citations.
- **RAG evaluation**:
  - Metrics: hit rate, MRR, answer accuracy and F1, faithfulness, citation rate, unanswerable handling, an optional
    LLM judge, latency and cost.
  - Quality gates.
  - Questions inline, from a dataset, or generated (retrieval-only, or question/answer pairs written by an LLM).
- Unexpected server errors are logged with a request ID and returned as structured JSON.
- Pressing Escape closes dialogs in the console.

### Changed
- New extra: `rag` (`pypdf`, `python-docx`).

## [0.4.0] — "Lens" — 2026-11-30

### Added
- **Model Builder** (console: Training Jobs → *Build a model*): goal → algorithm → parameters → run.
  - **Learning types**: supervised (classification, regression), unsupervised (clustering, anomaly detection,
    dimensionality reduction) and generative (LLM fine-tuning). `GET /api/v1/training-tasks`.
  - **Algorithm advisor** (`POST /api/v1/training/recommend`, `Client.recommend`). It infers the problem from
    the dataset profile and ranks algorithms with reasons and suggested parameters. It handles class imbalance
    (class weighting, F1 as the main metric) and estimates the anomaly rate from known labels.
  - **Typed parameters**: every parameter has a type, default, range or choices and a description. The console
    shows them as a form, and the API rejects bad values before a job is queued.
  - **Auto-tuning**: cross-validated random or grid search over each parameter's search range for supervised
    models, and automatic choice of the number of clusters by silhouette score.
  - Train several candidates at once and compare them in the experiment view.
- **Unsupervised models**:
  - Algorithms: k-means, Gaussian mixture, BIRCH, Isolation Forest, Local Outlier Factor, One-class SVM, PCA.
  - Metrics: silhouette / Davies-Bouldin / Calinski-Harabasz, plus ARI/NMI, precision/recall and ROC-AUC
    against labels when you have them.
  - Serving outputs: `cluster`, `is_anomaly` + `anomaly_score`, `components`.
- **LLM fine-tuning** (`llm_finetune`, `pip install "orrery[llm]"`):
  - Methods: LoRA, QLoRA (falls back to LoRA when there is no NVIDIA GPU) and full fine-tuning.
  - Data: prompt/completion, instruction/input/output, chat `messages` or raw `text`.
  - Loss only on the answer, held-out loss and perplexity versus the base model, sample generations, merged or
    adapter-only packages.
  - Evaluation metrics: perplexity, exact match, token F1.
- **OpenAI-compatible serving** of fine-tuned models: `/v1/chat/completions`, `/v1/completions` and `/v1/models`
  on the model server.
- **LLM gateway** (`/llm/v1`): one OpenAI-compatible endpoint.
  - Providers: OpenAI, Azure OpenAI, Anthropic (official SDK, server-side refusal fallback on by default),
    OpenAI-compatible servers (vLLM, Ollama, LM Studio, TGI) and fine-tuned deployments.
  - Controls: PII redaction, blocked terms, input limits, enforced system prompts, per-key rate limits and
    fallback routes.
  - Reporting: token, cost and latency logs and Prometheus metrics.
  - Embeddings pass-through; `Client.chat()`.
  - Console **LLM Studio**: routes, playground, usage & cost, integration snippets, fine-tuning.
- **Deployment readiness (preflight)**: `POST /api/v1/preflight`.
  - Platform checks: agent, adapter, quota, capacity, gates, provenance, contract, frameworks, endpoint name,
    credentials.
  - Agent checks: Docker/Kubernetes access, artifact SHA-256, disk, library versions versus training, GPU, and a
    dry run that loads the model, smoke-tests it and measures memory per replica. The gateway is also checked
    against the dry-run server.
  - Verdict `ready` / `ready_with_warnings` / `blocked`. `require_preflight` on deployment creation enforces it.
- **Isolated per-model serving environments** (`serving.environment: "isolated"`): a virtual environment per
  model digest that pins the training library versions. It can be prepared ahead of time with
  `POST /api/v1/environments/{id}/prepare`.
- Agents report installed ML frameworks and versions. Training templates are checked against the target
  environment.
- `python -m orrery` works without the `orrery` command on PATH (Windows).
- Docs: [MODEL_BUILDING.md](docs/MODEL_BUILDING.md), [LLM_GUIDE.md](docs/LLM_GUIDE.md), and readiness in
  [DEPLOYMENT.md](docs/DEPLOYMENT.md).

### Changed
- `orrery up` honours `ORRERY_PORT`, `ORRERY_HOST` and `ORRERY_HOME`.
- Dialogs keep their header and footer visible while you scroll.
- New dependency: `anthropic`. New extras: `llm`, `qlora`.

## [0.3.0] — "First Light" — 2026-11-30

### Added
- **Import from Hugging Face**: any dataset with a Dataset Viewer (its Parquet export is used; multi-shard,
  config/split selection, row and byte limits) or a raw CSV/Parquet/JSON file in a dataset repo. Private and
  gated datasets use an access token stored as an encrypted project secret. Mirrors via `HF_ENDPOINT`.
- **Import from Kaggle**: `owner/dataset-slug` or URL, file listing, single-file or whole-archive download.
  The best tabular member is picked automatically. Zip members are read in memory and never extracted to disk
  paths. Uses username + API key (or a pasted `kaggle.json`).
- Both are regular connectors (`huggingface`, `kaggle`), so imports are saved as data sources that can be
  re-run or scheduled. Browse/preview/import API: `/api/v1/datasets/import/{browse,preview}`, `/api/v1/datasets/import`.
- **5 built-in example datasets** that work offline: breast cancer, credit risk, iris, wine, diabetes
  (`/api/v1/samples`). Each has a recommended algorithm and quality gate.
- **Getting Started guide** in the console: 7 live steps (project → data → validate → train → quality gate →
  deploy → call). Each step explains what is happening and why, and progress is kept per project.
  Written version with Python and cURL in `docs/GETTING_STARTED.md`.
- **System tour**: a spotlight walkthrough of every console area. It opens on first sign-in and can be replayed
  from the new **Help** menu. Keyboard navigation and reduced-motion support included.
- First-run banner on the overview page.

### Changed
- `orrery up` / `orrery agent` no longer log every HTTP request made by the agent.

## [0.2.0] — "Autopilot" — 2026-11-30

### Added
- **Automation** (FR-FE-06, FR-DATA-05; Phase 3 retraining triggers): cron schedules and alert-driven triggers for
  pipelines, data-source ingestion, scenario suites and **controlled retraining**. A retrain re-runs a base
  configuration on the latest dataset version, evaluates the result against **quality gates**, and only then
  (optionally) rolls it out — as a canary guarded by automatic analysis. Automatic deployment without gates is refused.
  New console page **Automation**, API `/api/v1/schedules`, `/api/v1/cron/preview`.
- **Rollout guard** (Phase 3 automated rollback policies):
  - *Canary analysis* compares the canary revision with its baseline on live traffic (error-rate delta, p95 ratio,
    minimum requests, bake time). It aborts regressions automatically and promotes healthy canaries.
  - *Auto-rollback*: a freshly rolled-out revision that breaches its error-rate / p95 limits is rolled back to the
    previous healthy revision, recorded as a new revision. Configure with `PUT /deployments/{id}/rollout-policy`.
- **Request replay** (FR-SH-07): deterministically re-send captured production requests (oldest first) to any
  deployment and compare answers, latency and errors. Masked payloads are never replayed.
- **Model cards**: governance documentation generated from the registry, lineage, validation, evaluation and live
  telemetry (drift, online quality), with auto-detected limitations and engineer-authored sections. Available as
  HTML (print → PDF), Markdown or JSON.
- **Printable reports** (FR-MON-09): `fmt=html` on every report (print → PDF).
- **Data-source wizard** in the console for SQL, S3/MinIO, HTTP and file-share connectors, with test & ingest.
- **API key expiry** (30/90/365 days or never); rotation preserves the key's lifetime.
- **Backups** (NFR-14): `orrery backup` takes an online-consistent snapshot of a SQLite install (database,
  artifacts, instance key); `orrery restore` rebuilds it, rewriting artifact paths if the home moved.
- **Automatic schema upgrades**: missing tables and columns are added at start-up (additive and idempotent, recorded
  in `schema_version` and the audit trail), so v0.1 databases upgrade in place.
- Security headers: Content-Security-Policy, Permissions-Policy, and HSTS when `ORRERY_COOKIE_SECURE=true`.

### Changed
- SQLite transactions now take the write lock up front (`BEGIN IMMEDIATE`). This removes rare
  "database is locked" errors under concurrent control loops. The gateway, replay and scenario runs commit before
  network calls; dataset ingestion profiles data before touching the database.
- Scenario-suite execution moved into `services/testing.py` so schedules and the API share it.

## [0.1.1] — 2026-11-30
### Fixed
- Windows support: cross-platform process-tree termination; correct `file://` URIs for `C:\` paths, spaces and UNC shares.
- Corporate proxies: Orrery-internal and private-network traffic bypasses `HTTP(S)_PROXY` / system proxies.
  Previously an authenticating proxy answered `407` to calls the agent made to `127.0.0.1`.
- pydantic / pydantic-core dependency floors raised so they upgrade together.
### CI
- The full suite runs on Windows and behind a proxy that rejects everything with `407`; unit tests run on macOS.

## [0.1.0] — 2026-11-30
Initial release: control plane, inference gateway, React console, outbound-only agents (process / Docker /
Kubernetes), validation gate, pipelines, training & experiments, registry & quality gates, safe rollouts, canary,
rollback, drift & online quality, shadow testing, alerts, hash-chained audit, Compose stack and Helm chart.
