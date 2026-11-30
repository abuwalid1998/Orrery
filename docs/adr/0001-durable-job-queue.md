# ADR-0001: Built-in durable job queue instead of a mandatory workflow engine

- **Status:** Accepted
- **Date:** 2026-11-30
- **Context:** BRD §6/§20 recommend Temporal or Argo Workflows for durable orchestration.
  BO-02 and the product goal also require the platform to "run anywhere, even localhost".

## Decision
The platform's orchestration backbone is a lease-based job queue stored in the metadata database
(`jobs` table), consumed by environment agents over outbound HTTPS.

## Consequences
**Positive**
- Zero extra infrastructure: `pip install orrery && orrery up` works on a laptop (SQLite). The same
  code runs on PostgreSQL in production, with `SKIP LOCKED` claims.
- Agents behind NAT/firewalls work naturally because they pull work.
- Jobs survive control-plane restarts. Lost agents are detected by lease expiry and their jobs re-queued.
- One state store, so no duplicated workflow state (§6 guidance: "select one primary orchestration approach").

**Negative / mitigations**
- No built-in multi-step workflow DSL. Multi-step flows (train → register → evaluate → deploy)
  are chained by completion handlers. *Mitigation:* `services/jobs.py` keeps an
  `enqueue/complete/fail` seam, so a Temporal adapter can replace it without touching domain code.
- Throughput is bounded by database write capacity, which is ample for ML lifecycle jobs (seconds to hours long, not
  milliseconds). Inference traffic never goes through the queue.

## Alternatives considered
- **Temporal:** best-in-class durability, but needs its own cluster (Cassandra/PostgreSQL + services).
- **Argo Workflows:** Kubernetes-only, which contradicts localhost/VM targets.
- **Celery + Redis/RabbitMQ:** an extra broker and weaker visibility into job state. Retries and
  leases would still need building.
