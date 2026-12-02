# API Guide

Interactive reference: **`/api/docs`** (Swagger UI) and **`/api/openapi.json`** on any running control plane.
Every deployment also publishes its own contract-generated OpenAPI at
`/inference/v1/deployments/{name}/openapi.json`.

## Conventions

- Management API under `/api/v1`, inference under `/inference/v1`.
- Auth: session (`POST /api/v1/auth/login` → cookie + bearer token) for people; **API keys** (`ork_…`) for
  applications. Keys carry the scopes `inference` and/or `management` and can be restricted to one project.
- Long-running operations return **`202 Accepted`** with a `status_url`.
- Errors always look like this:
  ```json
  {"error": {"code": "contract_violation", "message": "request does not match the deployment contract",
             "details": [{"field": "age", "message": "'forty' is not of type 'integer', 'number'"}],
             "request_id": "req_6c1f…"}}
  ```
- `X-Correlation-ID` is accepted and echoed, and links audit events and jobs to the originating request.
- Training creation accepts an `idempotency_key`; deployments are idempotent per revision.

## The lifecycle in cURL

```bash
B=http://localhost:8600/api/v1
TOKEN=$(curl -s $B/auth/login -H 'content-type: application/json' \
  -d '{"username":"admin","password":"…"}' | jq -r .token)
H="Authorization: Bearer $TOKEN"

# project + dataset (validated on upload)
P=$(curl -s $B/projects -H "$H" -H 'content-type: application/json' -d '{"name":"churn"}' | jq -r .id)
DS=$(curl -s $B/datasets/upload -H "$H" -F project_id=$P -F name=customers \
      -F target_column=churned -F file=@customers.csv | jq -r .id)

# train (202) and register the output as a candidate model version
RUN=$(curl -s $B/training-runs -H "$H" -H 'content-type: application/json' \
  -d "{\"project_id\":\"$P\",\"dataset_id\":\"$DS\",\"template\":\"gradient_boosting\",\"register_as\":\"churn\"}" | jq -r .id)
curl -s $B/training-runs/$RUN -H "$H" | jq '.status, .metrics'

# evaluate with quality gates → candidate becomes validated
MV=$(curl -s $B/training-runs/$RUN -H "$H" | jq -r .model_version_id)
curl -s $B/model-versions/$MV/evaluate -H "$H" -H 'content-type: application/json' \
  -d "{\"dataset_id\":\"$DS\",\"gates\":[{\"metric\":\"roc_auc\",\"op\":\">=\",\"threshold\":0.8}]}"

# deploy, then call it with an application key
DEP=$(curl -s $B/deployments -H "$H" -H 'content-type: application/json' \
  -d "{\"project_id\":\"$P\",\"name\":\"churn\",\"model_version_id\":\"$MV\"}" | jq -r .id)
KEY=$(curl -s $B/api-keys -H "$H" -H 'content-type: application/json' -d "{\"name\":\"crm\",\"project_id\":\"$P\"}" | jq -r .key)
curl -s http://localhost:8600/inference/v1/deployments/churn/predict \
  -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"inputs": {"tenure": 14, "plan": "pro", "monthly_spend": 42.5}}'
```

## Endpoint map

| Area | Endpoints |
|---|---|
| Access (SSO, approvals) | `GET /auth/sso/providers` · `GET /auth/sso/{name}/login` · `GET /auth/sso/{name}/callback` · `GET/POST /identity-providers` · `PATCH/DELETE /identity-providers/{id}` · `POST …/test` · `PATCH /users/{id}` · `GET /approvals` · `GET /approvals/{id}` · `POST /approvals/{id}/approve\|reject\|cancel` — see [ACCESS_CONTROL.md](ACCESS_CONTROL.md) |
| Auth | `POST /auth/login` · `POST /auth/logout` · `GET /auth/me` · `POST /auth/password` · `GET/DELETE /auth/sessions` · `GET/POST /users` · `GET/POST/DELETE /api-keys` · `POST /api-keys/{id}/rotate` |
| Projects & secrets | `GET/POST /projects` · `GET/PATCH /projects/{id}` · `GET/POST /projects/{id}/members` · `PATCH/DELETE /projects/{id}/members/{user}` · `GET/PUT /projects/{id}/approval-policy` · `GET/PUT/DELETE /secrets` |
| Data | `GET /connectors` · `GET/POST /data-sources` · `POST /data-sources/{id}/test` · `POST /datasets/ingest` · `POST /datasets/upload` · `GET /datasets` · `GET/PATCH /datasets/{id}` · `GET /datasets/{id}/preview` · `POST /datasets/{id}/validate` · `GET /datasets/{id}/validations` · `GET /validation-rules` |
| Pipelines | `GET /pipeline-ops` · `GET/POST /pipelines` · `POST /pipeline-runs` · `GET /pipeline-runs[/{id}]` |
| Training | `GET /training-tasks` · `GET /training-templates` · `POST /training/recommend` · `POST /training-runs` (`tuning`, nullable `target` for unsupervised) · `POST /training-runs/custom` · `GET /training-runs[/{id}]` · `GET /training-runs/{id}/logs` · `POST …/cancel` · `POST …/retry` · `GET /experiments` · `GET /experiments/{id}/runs` |
| Registry | `GET/POST /models` · `GET /models/{id}` · `GET/POST /models/{id}/versions` · `POST /models/{id}/aliases` · `GET /model-versions/{id}` · `POST …/stage` · `POST …/evaluate` · `GET …/download` · `GET /evaluations/{id}` |
| Environments | `GET/POST /environments` · `PATCH /environments/{id}` · `POST …/enrollment-token` · `POST /agents/{id}/revoke` · `GET /jobs[/{id}]` · `POST /jobs/{id}/cancel` |
| Readiness | `POST /preflight` · `GET /preflight/{id}` · `POST /environments/{id}/prepare` · `require_preflight` on `POST /deployments` |
| Deployments | `GET/POST /deployments` · `GET/DELETE /deployments/{id}` · `POST …/update` · `POST …/scale` · `POST …/resources` · `PUT …/autoscaling` · `POST …/rollback` · `POST …/canary/{weight\|promote\|abort}` · `GET …/manifests` · `GET …/integration` |
| Testing | `GET/POST /shadow-tests` · `GET /shadow-tests/{id}/report` · `POST /shadow-tests/{id}/{pause\|resume\|stop\|promote}` · `GET/POST /scenario-suites` · `POST /scenario-suites/{id}/run` · `POST /deployments/{id}/synthetic-traffic` |
| Monitoring | `GET /deployments/{id}/metrics` · `…/drift` · `…/quality` · `…/predictions` · `…/monitoring-profile` · `GET /reports/{kind}` · `GET /overview` |
| Alerts | `GET/POST /alert-rules` · `PATCH/DELETE /alert-rules/{id}` · `POST /alert-rules/evaluate` · `GET /alerts` · `POST /alerts/{id}/{acknowledge\|resolve}` · `GET/POST /notification-channels` · `POST …/test` · `GET /notifications` · `POST /notifications/read-all` |
| Automation | `GET/POST /schedules` · `PATCH/DELETE /schedules/{id}` · `POST /schedules/{id}/run` · `GET /schedules/{id}/runs` · `GET /cron/preview` · `PUT /deployments/{id}/rollout-policy` · `GET /deployments/{id}/canary-analysis` · `POST /deployments/{id}/replay` |
| Governance | `GET /model-versions/{id}/card?fmt=json\|md\|html` · `PATCH /models/{id}/card` · `GET /reports/{kind}?fmt=html` |
| Audit | `GET /audit-events` · `GET /audit-events/verify` · `GET /audit-events/export` |
| Agent protocol | `POST /agents/register` · `POST /agent/heartbeat` · `POST /agent/jobs/claim` · `POST /agent/jobs/{id}/{log\|event\|complete\|fail}` · `GET/POST /agent/artifacts` · `GET /artifacts/signed` |
| Inference | `POST /inference/v1/deployments/{name}/predict` · `…/batch` · `…/feedback` · `GET …/health` · `GET …/openapi.json` |
| Knowledge bases (RAG) | `GET /vector-stores` · `GET /embedding-providers` · `GET/POST /knowledge-bases` · `GET/PATCH/DELETE /knowledge-bases/{id}` · `POST …/test-store` · `POST …/documents` (multipart) · `POST …/documents/text` · `POST …/documents/from-dataset` · `GET …/documents` · `DELETE …/documents/{doc}` · `GET …/documents/{doc}/chunks` · `POST …/build` · `GET …/versions[/{n}]` · `POST …/versions/{n}/activate` · `POST …/search` · `POST/GET …/evaluations` · `GET /kb-evaluations/{id}` · `POST …/connect` — see [RAG_GUIDE.md](RAG_GUIDE.md) |
| LLM routes | `GET /llm/providers` · `GET/POST /llm/connections` · `PATCH/DELETE /llm/connections/{id}` · `POST …/test` · `GET /llm/usage` · `GET /llm/requests` · `GET /llm/snippets` |
| LLM gateway (OpenAI-compatible, no `/api/v1` prefix) | `GET /llm/v1/models` · `POST /llm/v1/chat/completions` (streaming, tool calling) · `POST /llm/v1/feedback` · `POST /llm/v1/embeddings` — see [LLM_GUIDE.md](LLM_GUIDE.md) |
| Knowledge-base sources | `GET /knowledge-source-types` · `GET/POST /knowledge-bases/{id}/sources` · `DELETE /knowledge-bases/{id}/sources/{sid}` · `POST /knowledge-bases/{id}/sources/{sid}/test` · `POST /knowledge-bases/{id}/refresh` — see [RAG_GUIDE.md](RAG_GUIDE.md) |
