"""Orrery command-line interface."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import typer

from . import __version__

for _stream in (sys.stdout, sys.stderr):  # cp1252 consoles / redirected output must not crash on ✦
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

app = typer.Typer(add_completion=False, no_args_is_help=True, rich_markup_mode=None,
                  help="Orrery — every model, in perfect orbit. Run `orrery up` to start on this machine.")

BANNER = r"""
        ·  ✦        ·          ·
     ·     ╭───────╮    ✦         ORRERY {version}
  ✦     ╭──┤   ◉   ├──╮     ·     every model, in perfect orbit
        │  ╰───────╯  │
   ·    ╰──── ● ──────╯  ·        console   {url}
          ·        ✦              API docs  {url}/api/docs
"""


def _env(home: Path | None, **kw) -> None:
    if home:
        os.environ["ORRERY_HOME"] = str(home)
    for k, v in kw.items():
        if v is not None:
            os.environ[f"ORRERY_{k.upper()}"] = str(v)
    from .config import reset_settings

    reset_settings()


@app.command()
def up(
    host: str = typer.Option("127.0.0.1", envvar="ORRERY_HOST", help="interface to bind (0.0.0.0 to expose on the network)"),
    port: int = typer.Option(8600, envvar="ORRERY_PORT"),
    home: Path | None = typer.Option(None, envvar="ORRERY_HOME", help="data directory (default ~/.orrery)"),
    no_agent: bool = typer.Option(False, help="do not start the embedded local agent"),
    open_browser: bool = typer.Option(False, "--open", help="open the console in a browser"),
):
    """All-in-one: control plane + inference gateway + console + local agent (SQLite + local storage)."""
    import logging

    import uvicorn

    _env(home, host=host, port=port, mode="all", embedded_agent=str(not no_agent).lower())
    from .app import create_app
    from .config import get_settings

    s = get_settings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore"):  # agent polling would otherwise log every request
        logging.getLogger(noisy).setLevel(logging.WARNING)
    typer.echo(BANNER.format(version=__version__, url=s.public_url))
    pw_file = s.home / "admin-password.txt"
    if open_browser:
        import threading
        import webbrowser

        threading.Timer(1.5, lambda: webbrowser.open(s.public_url)).start()
    app_ = create_app("all")
    if pw_file.exists():
        typer.echo(f"  first-run credentials: {pw_file}\n")
    uvicorn.run(app_, host=host, port=port, log_level="warning")


@app.command()
def server(
    mode: str = typer.Option("api", help="all | api | gateway"),
    host: str = typer.Option("0.0.0.0"),
    port: int = typer.Option(8600),
    workers: int = typer.Option(1, help="uvicorn worker processes (gateway mode scales well with >1)"),
):
    """Enterprise process: run the management API or the inference gateway on its own."""
    import uvicorn

    _env(None, mode=mode, host=host, port=port)
    os.environ.setdefault("ORRERY_EMBEDDED_AGENT", "false")
    from .config import reset_settings

    reset_settings()
    if workers > 1:
        uvicorn.run("orrery.asgi:app", host=host, port=port, workers=workers, log_level="info")
    else:
        from .app import create_app

        uvicorn.run(create_app(mode), host=host, port=port, log_level="info")


@app.command()
def agent(
    url: str = typer.Option(..., envvar="ORRERY_AGENT_URL", help="control plane URL"),
    enroll: str | None = typer.Option(None, envvar="ORRERY_AGENT_ENROLL", help="one-time enrollment token"),
    token: str | None = typer.Option(None, envvar="ORRERY_AGENT_TOKEN", help="existing agent token"),
    workdir: Path = typer.Option(Path("~/.orrery-agent"), envvar="ORRERY_AGENT_WORKDIR"),
    name: str | None = typer.Option(None, envvar="ORRERY_AGENT_NAME"),
    advertise_host: str = typer.Option("127.0.0.1", envvar="ORRERY_AGENT_ADVERTISE_HOST",
                                       help="host/IP the inference gateway uses to reach runtimes on this machine"),
    isolation: str = typer.Option("process", envvar="ORRERY_AGENT_ISOLATION", help="process | docker"),
    max_jobs: int = typer.Option(2, envvar="ORRERY_AGENT_MAX_JOBS"),
    ca_bundle: str | None = typer.Option(None, envvar="ORRERY_AGENT_CA_BUNDLE", help="custom CA for mTLS/private PKI"),
):
    """Run an Environment Agent on a remote server, VM or cluster node (outbound connections only)."""
    import logging

    from .agent.runner import Agent

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore"):  # agent polling would otherwise log every request
        logging.getLogger(noisy).setLevel(logging.WARNING)
    a = Agent(url, workdir, token=token, enrollment_token=enroll, name=name, advertise_host=advertise_host,
              isolation=isolation, max_jobs=max_jobs, verify=ca_bundle or True)
    typer.echo(f"orrery agent {__version__} → {url} (isolation={isolation}, advertise={advertise_host})")
    a.start(block=True)


@app.command()
def runtime(model_dir: Path = typer.Option(..., exists=True), port: int = 9000, host: str = "0.0.0.0"):
    """Serve a model package directly (the same runtime the platform deploys)."""
    from .runtime.server import main

    main(["--model-dir", str(model_dir), "--port", str(port), "--host", host])


@app.command("create-user")
def create_user(username: str, password: str = typer.Option(..., prompt=True, hide_input=True, confirmation_prompt=True),
                home: Path | None = None):
    """Create a user directly in the metadata database."""
    _env(home)
    from . import audit
    from .db import init_db, session_scope
    from .models import User
    from .security import hash_password

    init_db()
    with session_scope() as db:
        u = User(username=username, password_hash=hash_password(password))
        db.add(u)
        db.flush()
        audit.record(db, audit.Actor(None, "cli", "system"), "user.created", "user", u.id, details={"username": username})
    typer.echo(f"created user {username}")


@app.command("audit-verify")
def audit_verify(home: Path | None = None):
    """Verify the tamper-evident audit hash chain."""
    _env(home)
    from .audit import verify_chain
    from .db import init_db, session_scope

    init_db()
    with session_scope() as db:
        res = verify_chain(db)
    typer.echo(res)
    raise typer.Exit(0 if res["valid"] else 1)


@app.command()
def backup(out: Path | None = typer.Option(None, help="archive path (default ./orrery-backup-<utc>.tar.gz)"),
           home: Path | None = None):
    """Back up a SQLite install (database snapshot + artifacts + instance key). Safe while Orrery is running."""
    _env(home)
    from .backup import BackupError
    from .backup import backup as do_backup

    try:
        path = do_backup(out)
    except BackupError as e:
        raise typer.BadParameter(str(e)) from e
    typer.echo(f"backup written to {path}  (contains the instance secret key — store it like a credential)")


@app.command()
def restore(archive: Path = typer.Argument(..., exists=True), force: bool = typer.Option(False, help="overwrite"),
            home: Path | None = None):
    """Restore a backup into ORRERY_HOME (stop Orrery first). Artifact paths are rewritten if the home moved."""
    _env(home)
    from .backup import BackupError
    from .backup import restore as do_restore

    try:
        res = do_restore(archive, force)
    except BackupError as e:
        raise typer.BadParameter(str(e)) from e
    typer.echo(f"restored {res['from_version']} backup into {res['restored_to']} ({res['uris_rewritten']} paths rewritten)")


@app.command()
def demo(
    url: str = typer.Option("http://localhost:8600"),
    username: str = typer.Option("admin"),
    password: str | None = typer.Option(None, help="defaults to ~/.orrery/admin-password.txt"),
    traffic: int = typer.Option(300, help="number of prediction requests to send"),
    spread: float = typer.Option(0.0, help="spread the traffic over this many seconds (for realistic time series)"),
):
    """Seed a complete demo: dataset → validation → training → evaluation → deployment → traffic → shadow."""
    import numpy as np
    import pandas as pd

    from .config import get_settings
    from .sdk import Client

    if password is None:
        f = get_settings().home / "admin-password.txt"
        password = f.read_text().split("password:")[1].strip() if f.exists() else typer.prompt("password", hide_input=True)
    c = Client(url, username=username, password=password)
    proj = c.get_or_create_project("credit-risk", "Demo: retail credit default risk scoring")
    rng = np.random.default_rng(7)
    n = 3000
    df = pd.DataFrame({
        "age": rng.integers(19, 75, n),
        "income": np.round(rng.lognormal(10.3, 0.5, n), 2),
        "loan_amount": np.round(rng.lognormal(9.2, 0.7, n), 2),
        "tenure_months": rng.integers(0, 240, n),
        "transactions_30d": rng.poisson(18, n),
        "segment": rng.choice(["retail", "sme", "premium"], n, p=[0.6, 0.3, 0.1]),
    })
    logit = (-2.2 + 1.6 * (df.loan_amount / df.income) - 0.02 * (df.age - 40) - 0.004 * df.tenure_months
             - 0.03 * (df.transactions_30d - 18) + np.where(df.segment == "premium", -0.8, 0))
    df["default"] = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "yes", "no")
    tmp = Path(get_settings().home) / "demo-credit.csv"
    df.to_csv(tmp, index=False)
    typer.echo("① uploading & validating dataset…")
    ds = c.upload_dataset(proj["id"], "credit-applications", tmp, target_column="default",
                          description="Synthetic credit applications with default labels")
    typer.echo(f"   {ds['name']} v{ds['version']}: {ds['row_count']} rows → validation {ds['validation_status']}")
    allow = ds["validation_status"] == "PASS_WITH_WARNINGS"
    typer.echo("② training two candidates…")
    runs = [c.train(proj["id"], ds["id"], t, task_type="classification", experiment="baseline", name=t, register_as="credit-default",
                    allow_warnings=allow, override_reason="demo data") for t in ("logistic_regression", "gradient_boosting")]
    done = [c.wait_run(r["id"]) for r in runs]
    for r in done:
        typer.echo(f"   {r['name']}: {r['status']} {({k: round(v, 3) for k, v in (r['metrics'] or {}).items() if k in ('test_f1', 'test_roc_auc')})}")
    model = next(m for m in c.models(proj["id"]) if m["name"] == "credit-default")
    versions = {v["run_id"]: v for v in c.versions(model["id"])}
    v1, v2 = versions[done[0]["id"]], versions[done[1]["id"]]
    typer.echo("③ evaluating with quality gates…")
    for v in (v1, v2):
        ev = c.wait_evaluation(c.evaluate(v["id"], ds["id"], [{"metric": "roc_auc", "op": ">=", "threshold": 0.6}])["id"])
        typer.echo(f"   v{v['version']}: gates {ev['status']}")
    typer.echo("④ deploying v1 and shadow-testing v2…")
    dep = c.deploy(proj["id"], "credit-risk", v1["id"], replicas=1, reason="demo")
    dep = c.wait_deployment(dep["id"])
    typer.echo(f"   deployment {dep['name']}: {dep['status']}")
    c._json("POST", f"/api/v1/model-versions/{v1['id']}/stage", json={"stage": "production", "reason": "demo champion"})
    c._json("POST", "/api/v1/shadow-tests", json={"project_id": proj["id"], "name": "gbm-challenger",
                                                    "primary_deployment_id": dep["id"], "shadow_model_version_id": v2["id"],
                                                    "masked_fields": ["income"]})
    time.sleep(1)
    for _ in range(60):
        d = c._json("GET", "/api/v1/shadow-tests", params={"project_id": proj["id"]})
        sd = c.deployment(d[0]["shadow_deployment_id"])
        if sd["status"] == "running":
            break
        time.sleep(1)
    c._json("POST", "/api/v1/alert-rules", json={"project_id": proj["id"], "name": "p95 latency SLO",
                                                 "metric": "p95_latency_ms", "op": ">", "threshold": 250,
                                                 "deployment_id": dep["id"], "severity": "warning"})
    c._json("PUT", f"/api/v1/deployments/{dep['id']}/rollout-policy", json={"auto_rollback": {
        "enabled": True, "max_error_rate": 0.05, "max_p95_ms": 500, "window_s": 300, "min_requests": 20, "within_s": 3600}})
    c._json("POST", "/api/v1/schedules", json={
        "project_id": proj["id"], "name": "weekly-retrain", "action": "retrain", "target_id": done[0]["id"],
        "params": {"dataset": "latest", "deploy_to": dep["id"], "strategy": "canary", "canary_weight": 10,
                   "gates": [{"metric": "roc_auc", "op": ">=", "relative_to": "baseline", "tolerance": 0.005,
                              "threshold": 0.6}]},
        "trigger": {"type": "cron", "cron": "0 3 * * 1"}})
    c._json("PATCH", f"/api/v1/models/{model['id']}/card", json={
        "summary": "Scores the probability that a retail credit application defaults within 12 months.",
        "owners": "Retail Risk Analytics", "intended_use": "Decision support for pre-screening retail credit "
        "applications; a credit officer makes the final decision.",
        "out_of_scope": "SME and corporate lending; fully automated rejection without human review.",
        "ethical_considerations": "Protected attributes are excluded from the inputs. Approval-rate parity "
        "across segments is reviewed monthly.", "contact": "risk-ml@example.org"})
    typer.echo(f"⑤ sending {traffic} predictions (with some drift and a few contract violations)…")
    picked = df.sample(traffic, random_state=1, replace=True)
    truths = picked["default"].tolist()
    sample = picked.drop(columns=["default"]).to_dict(orient="records")
    for i, rec in enumerate(sample):
        if spread:
            time.sleep(spread / traffic)
        if i > traffic * 0.6:
            rec["income"] = round(rec["income"] * 0.45, 2)  # simulated economic shock → feature drift
            rec["loan_amount"] = round(rec["loan_amount"] * 1.6, 2)
        if i % 97 == 0:
            rec = {**rec, "age": "unknown"}
        try:
            res = c.predict("credit-risk", rec)
            if i % 3 == 0:  # delayed ground truth arrives for a third of the predictions
                c.feedback("credit-risk", res.request_id, str(truths[i]))
        except Exception:  # noqa: BLE001
            pass
    typer.echo(f"\n✦ demo ready → {url}  (project 'credit-risk', deployment 'credit-risk')")


@app.command()
def version():
    """Print the Orrery version."""
    typer.echo(__version__)


if __name__ == "__main__":
    app()
