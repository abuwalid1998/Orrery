# Security Policy

Please report vulnerabilities privately through GitHub's **"Report a vulnerability"** (Security → Advisories)
on this repository rather than opening a public issue. We aim to acknowledge reports within 3 business days.

Hardening checklist for production:
- Set `ORRERY_SECRET_KEY` explicitly (and identically on all replicas); store it in your secret manager.
- Terminate TLS at the ingress and set `ORRERY_COOKIE_SECURE=true`.
- Use PostgreSQL + S3/MinIO with server-side encryption and backups; restrict network access to them.
- Use project-scoped API keys with the `inference` scope for applications; rotate regularly.
- Run remote agents with `--isolation docker` for untrusted training code.
- Schedule `orrery audit-verify` and ship `/api/v1/audit-events/export` to your SIEM.
