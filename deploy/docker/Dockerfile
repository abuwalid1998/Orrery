# syntax=docker/dockerfile:1.7
# ──────────────────────────────────────────────────────────────────────────────
# Orrery — one image, every role:
#   orrery server --mode api        management API + console
#   orrery server --mode gateway    inference gateway (scale independently)
#   orrery agent  --url … --enroll  execution-plane agent
#   orrery runtime --model-dir …    model-serving runtime
#   orrery up                       all-in-one (SQLite + local storage)
#
#   docker build -f deploy/docker/Dockerfile -t orrery:latest .
# ──────────────────────────────────────────────────────────────────────────────

FROM node:20-alpine AS console
WORKDIR /build/console
COPY console/package.json console/package-lock.json* ./
RUN npm ci --no-audit --no-fund || npm install --no-audit --no-fund
COPY console/ ./
RUN npx tsc -b && npx vite build --outDir /build/console_dist --emptyOutDir

FROM python:3.12-slim AS orrery
ARG EXTRAS=enterprise
ARG TARGETARCH=amd64
ARG KUBECTL_VERSION=v1.31.1
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    ORRERY_HOME=/var/lib/orrery ORRERY_HOST=0.0.0.0
RUN apt-get update && apt-get install -y --no-install-recommends tini curl libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSLo /usr/local/bin/kubectl "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/${TARGETARCH}/kubectl" \
    && chmod +x /usr/local/bin/kubectl \
    && groupadd --system --gid 10001 orrery && useradd --system --uid 10001 --gid orrery --home /var/lib/orrery orrery
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY --from=console /build/console_dist ./src/orrery/console_dist
RUN pip install ".[${EXTRAS}]" && mkdir -p /var/lib/orrery && chown -R orrery:orrery /var/lib/orrery
USER 10001
EXPOSE 8600
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 CMD curl -fsS http://localhost:8600/healthz || exit 1
ENTRYPOINT ["/usr/bin/tini", "--", "orrery"]
CMD ["server", "--mode", "api"]
