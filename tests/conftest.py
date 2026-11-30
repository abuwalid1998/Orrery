import os
import socket
import threading
import time
from pathlib import Path

import pytest


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _AuthRequiredProxy:
    """A corporate-style proxy that rejects everything with 407 (reproduces locked-down bank networks)."""

    def __init__(self):
        import http.server

        class H(http.server.BaseHTTPRequestHandler):
            def _deny(self):
                self.send_response(407)
                self.send_header("Proxy-Authenticate", 'Basic realm="corp"')
                self.send_header("Content-Length", "0")
                self.end_headers()

            do_GET = do_POST = do_PUT = do_CONNECT = _deny  # noqa: N815

            def log_message(self, *a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture(scope="session", autouse=True)
def hostile_proxy():
    """Every test runs with HTTP(S)_PROXY pointing at a 407 proxy and no NO_PROXY:
    Orrery-internal traffic (agent, gateway, runtimes, SDK→localhost) must bypass it."""
    proxy = _AuthRequiredProxy()
    saved = {k: os.environ.get(k) for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy",
                                            "https_proxy", "all_proxy", "NO_PROXY", "no_proxy")}
    for k in ("NO_PROXY", "no_proxy"):
        os.environ.pop(k, None)
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ[k] = proxy.url
    yield proxy
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    proxy.server.shutdown()


@pytest.fixture(scope="session")
def server(tmp_path_factory, hostile_proxy):
    """A real Control Plane (+ embedded local agent) on a random port with an isolated home."""
    home: Path = tmp_path_factory.mktemp("orrery-home")
    port = _free_port()
    os.environ.update({
        "ORRERY_HOME": str(home),
        "ORRERY_PORT": str(port),
        "ORRERY_ADMIN_PASSWORD": "orrery-test-pass",
        "ORRERY_AGENT_HEARTBEAT_TIMEOUT_S": "4",
        "ORRERY_MONITOR_INTERVAL_S": "2",
        "ORRERY_EMBEDDED_AGENT": "true",
    })
    from orrery.config import reset_settings
    from orrery.db import reset_engine
    from orrery.storage import get_store

    reset_settings()
    reset_engine()
    get_store.cache_clear()

    import uvicorn

    from orrery.app import create_app

    app = create_app("all")
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    import httpx

    from orrery import net

    for _ in range(100):
        try:
            if net.get(f"http://127.0.0.1:{port}/healthz").status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.1)
    yield {"url": f"http://127.0.0.1:{port}", "home": home, "app": app}
    agent = getattr(app.state, "agent", None)
    if agent:
        agent.stop(stop_workloads=True)
    srv.should_exit = True
    t.join(timeout=5)


@pytest.fixture(scope="session")
def client(server):
    from orrery.sdk import Client

    return Client(server["url"], username="admin", password="orrery-test-pass")


@pytest.fixture(scope="session")
def credit_csv(tmp_path_factory) -> Path:
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({
        "age": rng.integers(18, 80, n),
        "income": rng.normal(50000, 15000, n).round(2),
        "segment": rng.choice(["a", "b", "c"], n),
    })
    df["default"] = np.where(df.income + rng.normal(0, 8000, n) < 45000, "yes", "no")
    p = tmp_path_factory.mktemp("data") / "credit.csv"
    df.to_csv(p, index=False)
    return p


def pytest_terminal_summary(terminalreporter):
    """Report transactions that held the SQLite write lock for long (diagnoses 'database is locked')."""
    from orrery.db import SLOW_TRANSACTIONS

    if SLOW_TRANSACTIONS:
        terminalreporter.section("slow database transactions (> 3 s write lock)")
        for t in sorted(SLOW_TRANSACTIONS, key=lambda x: -x["seconds"])[:25]:
            terminalreporter.write_line(f"{t['seconds']:7.2f}s  {t['origin']}")
