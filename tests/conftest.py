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


@pytest.fixture(scope="session")
def server(tmp_path_factory):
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

    for _ in range(100):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/healthz").status_code == 200:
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
