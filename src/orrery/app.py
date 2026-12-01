"""Control Plane application factory.

``mode="all"``     management API + inference gateway + console (localhost default)
``mode="api"``     management API + console only
``mode="gateway"`` inference gateway only (scale it independently of the management API)
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
import uuid
import zlib
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import select, text
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__, audit
from .config import get_settings
from .db import init_db, is_postgres, session_scope
from .models import Agent, Environment, User
from .security import AGENT_TOKEN_PREFIX, hash_password, new_token, token_digest

log = logging.getLogger("orrery")
CONSOLE_DIR = Path(__file__).parent / "console_dist"
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
       "font-src 'self' data:; connect-src 'self'; frame-ancestors 'self'; base-uri 'self'; form-action 'self'")


def bootstrap() -> dict[str, str | None]:
    """Idempotent first-run setup: admin user + local environment (+ embedded agent credentials)."""
    import os

    s = get_settings()
    out: dict[str, str | None] = {"admin_password": None, "agent_token": None}
    with session_scope() as db:
        if db.execute(select(User).limit(1)).scalar_one_or_none() is None:
            pw = os.environ.get("ORRERY_ADMIN_PASSWORD") or secrets.token_urlsafe(12)
            user = User(username=os.environ.get("ORRERY_ADMIN_USER", "admin"), display_name="Administrator",
                        password_hash=hash_password(pw), role="admin")
            db.add(user)
            db.flush()
            audit.record(db, audit.SYSTEM, "user.bootstrap", "user", user.id, details={"username": user.username})
            if not os.environ.get("ORRERY_ADMIN_PASSWORD"):
                f = s.home / "admin-password.txt"
                f.write_text(f"username: {user.username}\npassword: {pw}\n")
                try:
                    f.chmod(0o600)
                except OSError:
                    pass
                out["admin_password"] = pw
        if db.execute(select(User).where(User.role == "admin")).first() is None:
            # Upgrade from a release without roles: the first account becomes the administrator.
            first = db.execute(select(User).order_by(User.created_at).limit(1)).scalar_one_or_none()
            if first is not None:
                first.role = "admin"
                audit.record(db, audit.SYSTEM, "user.role_changed", "user", first.id,
                             details={"role": "admin", "reason": "first account promoted when roles were introduced"})
        boot_token = os.environ.get("ORRERY_BOOTSTRAP_ENROLLMENT_TOKEN")
        if boot_token:
            # Containerised installs: pre-provision a worker environment whose agents can self-enroll.
            name = os.environ.get("ORRERY_BOOTSTRAP_ENVIRONMENT", "workers")
            env = db.execute(select(Environment).where(Environment.name == name)).scalar_one_or_none()
            if env is None:
                env = Environment(name=name, type=os.environ.get("ORRERY_BOOTSTRAP_ENVIRONMENT_TYPE", "docker"),
                                  description="Provisioned at bootstrap for containerised agents.", status="pending")
                db.add(env)
                db.flush()
                audit.record(db, audit.SYSTEM, "environment.created", "environment", env.id, details={"name": name})
            env.enrollment_token_hash = token_digest(boot_token)
        if s.embedded_agent and s.mode in ("all", "api"):
            env = db.execute(select(Environment).where(Environment.name == "localhost")).scalar_one_or_none()
            if env is None:
                env = Environment(name="localhost", type="local", status="pending",
                                  description="This machine — the embedded agent of `orrery up`.")
                db.add(env)
                db.flush()
                audit.record(db, audit.SYSTEM, "environment.created", "environment", env.id, details={"name": "localhost"})
            cred = s.home / "local-agent.json"
            token = None
            if cred.exists():
                data = json.loads(cred.read_text())
                if db.get(Agent, data.get("agent_id", "")) is not None:
                    token = data["agent_token"]
            if token is None:
                token = new_token(AGENT_TOKEN_PREFIX)
                import socket

                agent = Agent(environment_id=env.id, name=f"embedded@{socket.gethostname()}", token_hash=token_digest(token),
                              hostname=socket.gethostname(), status="connected")
                db.add(agent)
                db.flush()
                cred.write_text(json.dumps({"agent_id": agent.id, "agent_token": token, "environment_id": env.id}))
                try:
                    cred.chmod(0o600)
                except OSError:
                    pass
            out["agent_token"] = token
    return out


def _tick(fn, name: str) -> None:
    with session_scope() as db:
        if is_postgres() and not db.execute(text("SELECT pg_try_advisory_xact_lock(:k)"),
                                            {"k": zlib.crc32(name.encode()) % (2**31)}).scalar():
            return  # another Control Plane replica is the leader for this loop
        fn(db)


async def _loop(name: str, interval: float, fn) -> None:
    while True:
        try:
            await asyncio.to_thread(_tick, fn, name)
        except Exception:  # noqa: BLE001
            log.exception("background loop %s failed", name)
        await asyncio.sleep(interval)


def create_app(mode: str | None = None, start_agent: bool | None = None) -> FastAPI:
    s = get_settings()
    mode = mode or s.mode
    from .services import automation, jobs, knowledge, monitoring, notify

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        init_db()
        boot = bootstrap() if mode in ("all", "api") else {}
        if boot.get("admin_password"):
            log.warning("\n  ✦ Orrery admin created — username: admin  password: %s\n    (also saved to %s)\n",
                        boot["admin_password"], s.home / "admin-password.txt")
        tasks = []
        agent = None
        if mode in ("all", "api"):
            tasks += [
                asyncio.create_task(_loop("reaper", 5, jobs.reap)),
                asyncio.create_task(_loop("health", 5, monitoring.check_health)),
                asyncio.create_task(_loop("alerts", s.monitor_interval_s, monitoring.evaluate_rules)),
                asyncio.create_task(_loop("notify", 10, notify.deliver_pending)),
                asyncio.create_task(_loop("autoscale", s.autoscale_interval_s, monitoring.autoscale)),
                asyncio.create_task(_loop("retention", 3600, monitoring.enforce_retention)),
                asyncio.create_task(_loop("scheduler", 20, automation.tick)),
                asyncio.create_task(_loop("rollout-guard", 15, automation.rollout_guard)),
                asyncio.create_task(_loop("knowledge-builder", 2, knowledge.builder_tick)),
            ]
            run_agent = s.embedded_agent if start_agent is None else start_agent
            if run_agent and boot.get("agent_token"):
                from .agent.runner import Agent as AgentRunner

                agent = AgentRunner(f"http://127.0.0.1:{s.port}", s.home / "agent", token=boot["agent_token"],
                                    name="embedded", heartbeat_interval=3, poll_interval=0.5)
                agent.start()
                app.state.agent = agent
        yield
        for t in tasks:
            t.cancel()
        if agent:
            agent.stop()

    app = FastAPI(
        title="Orrery",
        version=__version__,
        description="Orrery — the open, infrastructure-agnostic MLOps platform. Every model, in perfect orbit.",
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
    )

    @app.middleware("http")
    async def correlation(request: Request, call_next):
        cid = request.headers.get("x-correlation-id") or request.headers.get("x-request-id") or uuid.uuid4().hex
        token = audit.correlation_id_var.set(cid)
        from .access import request_method_var

        request_method_var.set(request.method)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            audit.correlation_id_var.reset(token)
        response.headers["X-Correlation-ID"] = cid
        response.headers["X-Response-Time-ms"] = f"{(time.perf_counter() - t0) * 1000:.1f}"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        if not request.url.path.startswith(("/api/docs", "/api/redoc")):  # Swagger UI loads its assets from a CDN
            response.headers.setdefault("Content-Security-Policy", CSP)
        if get_settings().cookie_secure:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return response

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        detail = exc.detail if isinstance(exc.detail, dict) else {"code": "http_error", "message": str(exc.detail)}
        detail.setdefault("details", None)
        return JSONResponse(status_code=exc.status_code,
                            content={"error": detail | {"request_id": audit.correlation_id_var.get()}})

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={"error": {
            "code": "invalid_request", "message": "request validation failed",
            "details": [{"field": ".".join(str(x) for x in e["loc"][1:]), "message": e["msg"]} for e in exc.errors()]}})

    from .services.data import DataError
    from .services.deployments import DeploymentError
    from .services.lifecycle import LifecycleError

    @app.exception_handler(DataError)
    async def data_error(request: Request, exc: DataError):
        return JSONResponse(status_code=422, content={"error": {"code": "data_validation_failed", "message": str(exc),
                                                                "details": exc.report}})

    from .services.knowledge import KnowledgeError

    @app.exception_handler(KnowledgeError)
    async def knowledge_error(request: Request, exc: KnowledgeError):
        return JSONResponse(status_code=400, content={"error": {"code": "knowledge_error", "message": str(exc),
                                                                "details": None}})

    @app.exception_handler(LifecycleError)
    @app.exception_handler(DeploymentError)
    async def conflict(request: Request, exc: Exception):
        return JSONResponse(status_code=409, content={"error": {"code": "precondition_failed", "message": str(exc),
                                                                "details": None}})

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        """Never fail silently: log the full traceback and return a structured, correlatable error."""
        rid = audit.correlation_id_var.get() or request.headers.get("x-request-id") or f"err_{uuid.uuid4().hex[:16]}"
        log.error("unhandled error on %s %s (request %s)", request.method, request.url.path, rid, exc_info=exc)
        return JSONResponse(status_code=500, content={"error": {
            "code": "internal_error", "details": None, "request_id": rid,
            "message": f"internal error ({type(exc).__name__}); the server log has the details for request {rid}"}})

    @app.get("/healthz", include_in_schema=False)
    def healthz():
        return {"status": "ok", "version": __version__, "mode": mode}

    @app.get("/readyz", include_in_schema=False)
    def readyz():
        try:
            with session_scope() as db:
                db.execute(text("SELECT 1"))
            return {"status": "ready"}
        except Exception as e:  # noqa: BLE001
            return JSONResponse(status_code=503, content={"status": "unavailable", "error": str(e)})

    @app.get("/metrics", include_in_schema=False)
    def prom():
        return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    if mode in ("all", "gateway"):
        from .gateway import router as gateway_router
        from .llm_gateway import router as llm_router

        app.include_router(gateway_router)
        app.include_router(llm_router)

    if mode in ("all", "api"):
        from .api import approvals as approvals_api
        from .api import auth, infra, ml, ops, serving, workspace
        from .api import automation as automation_api
        from .api import knowledge as knowledge_api
        from .api import llm as llm_api
        from .api import sso as sso_api

        for r in (auth.router, workspace.router, ml.router, infra.router, serving.router, ops.router, automation_api.router,
                  llm_api.router, knowledge_api.router, approvals_api.router, sso_api.router):
            app.include_router(r, prefix="/api/v1")

        if CONSOLE_DIR.exists() and (CONSOLE_DIR / "index.html").exists():
            app.mount("/assets", StaticFiles(directory=CONSOLE_DIR / "assets"), name="assets")

            @app.get("/{path:path}", include_in_schema=False)
            def spa(path: str):
                f = (CONSOLE_DIR / path).resolve()
                if path and f.is_file() and CONSOLE_DIR.resolve() in f.parents:
                    return FileResponse(f)
                return FileResponse(CONSOLE_DIR / "index.html")
        else:
            @app.get("/", include_in_schema=False)
            def root():
                return {"name": "Orrery", "version": __version__, "docs": "/api/docs",
                        "console": "not built — run `npm --prefix console run build`"}

    return app
