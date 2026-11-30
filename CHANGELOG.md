# Changelog

All notable changes to Orrery. Versions follow [Semantic Versioning](https://semver.org/).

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
