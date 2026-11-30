"""Model cards: governance documentation generated from the registry, lineage, validation, evaluation and
live telemetry — plus engineer-authored sections (intended use, limitations, ethical considerations).

Rendered as JSON, Markdown, or self-contained printable HTML ("Print → Save as PDF").
"""

from __future__ import annotations

import html
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import (
    Dataset,
    Deployment,
    DeploymentRevision,
    EvaluationRun,
    Model,
    ModelVersion,
    TrainingRun,
    ValidationRun,
    utcnow,
)

AUTHORED = ("summary", "owners", "intended_use", "out_of_scope", "limitations", "ethical_considerations",
            "caveats", "contact")


def build(db: Session, mv: ModelVersion) -> dict[str, Any]:
    from . import monitoring

    model = db.get(Model, mv.model_id)
    card = model.card or {}
    run = db.get(TrainingRun, mv.run_id) if mv.run_id else None
    ds = db.get(Dataset, run.dataset_id) if run else None
    vr = (db.execute(select(ValidationRun).where(ValidationRun.dataset_id == ds.id)
                     .order_by(ValidationRun.created_at.desc()).limit(1)).scalar_one_or_none() if ds else None)
    evals = list(db.execute(select(EvaluationRun).where(EvaluationRun.model_version_id == mv.id)
                            .order_by(EvaluationRun.created_at.desc())).scalars())
    manifest = mv.lineage.get("manifest") or {}
    limitations: list[str] = []
    data: dict[str, Any] | None = None
    if ds:
        target = run.target_column if run else ds.target_column
        tcol = (ds.profile or {}).get("columns", {}).get(target or "", {})
        warnings = [r for r in (vr.report["results"] if vr else []) if not r["passed"]]
        data = {"name": ds.name, "version": ds.version, "id": ds.id, "rows": ds.row_count, "digest": ds.digest,
                "columns": len((ds.schema_ or {}).get("columns", [])), "validation_status": ds.validation_status,
                "validation_findings": [f"[{r['severity']}] {r['type']}: {r['message']}" for r in warnings],
                "target": target, "target_distribution": tcol.get("top_values"), "lineage": ds.lineage}
        for r in warnings:
            limitations.append(f"Training data {r['severity']}: {r['message']}")
        if ds.row_count < 1000:
            limitations.append(f"Small training set ({ds.row_count} rows): metrics have wide uncertainty.")
        dist = tcol.get("top_values") or {}
        if dist and len(dist) <= 50:
            total = sum(dist.values()) or 1
            minority = min(dist.values()) / total
            if minority < 0.2:
                limitations.append(f"Class imbalance: minority class is {minority:.1%} of training labels; "
                                   "threshold-dependent metrics (precision/recall/F1) may be unstable.")
    production = []
    for dep in db.execute(select(Deployment).where(Deployment.model_id == model.id, Deployment.status != "deleted")).scalars():
        revs = [r for r in db.execute(select(DeploymentRevision).where(DeploymentRevision.deployment_id == dep.id,
                                                                       DeploymentRevision.model_version_id == mv.id)).scalars()]
        if not revs:
            continue
        entry: dict[str, Any] = {"deployment": dep.name, "status": dep.status, "revisions": [r.revision for r in revs],
                                 "serving_now": dep.model_version_id == mv.id}
        if dep.model_version_id == mv.id and dep.status in ("running", "degraded"):
            ts = monitoring.timeseries(db, dep, 86400, 4)["summary"]
            entry["last_24h"] = {k: ts.get(k) for k in ("requests", "p95_latency_ms", "error_rate", "availability")}
            dr = monitoring.drift_report(db, dep, 86400)
            entry["drift"] = {"psi_max": dr["drift_psi_max"], "drifted_features": dr["drifted_features"]}
            if dr["drifted_features"]:
                limitations.append(f"Live input drift detected on {', '.join(dr['drifted_features'])} ({dep.name}).")
            q = monitoring.online_quality(db, dep)
            if q.get("available"):
                entry["online_quality"] = {"labeled": q["labeled"], **q["metrics"]}
                off = q.get("offline_metrics", {})
                for k, v in q["metrics"].items():
                    if k in off and isinstance(v, (int, float)) and off[k] and v < off[k] * 0.9 and k != "mape":
                        limitations.append(f"Online {k} ({v:.3f}) is >10% below offline ({off[k]:.3f}) on {dep.name}.")
        production.append(entry)
    limitations += [x for x in (card.get("limitations") or "").splitlines() if x.strip()]
    return {
        "generated_at": utcnow().isoformat(),
        "model": {"name": model.name, "id": model.id, "task_type": model.task_type, "description": model.description},
        "version": {"version": mv.version, "id": mv.id, "stage": mv.stage, "digest": mv.digest, "framework": mv.framework,
                    "format": mv.format, "registered_at": mv.created_at.isoformat(), "trusted": mv.trusted,
                    "aliases": [a for a, i in (model.aliases or {}).items() if i == mv.id]},
        "authored": {k: card.get(k) for k in AUTHORED},
        "training": {"template": run.template if run else (mv.lineage or {}).get("template"),
                     "params": run.params if run else (mv.lineage or {}).get("params"), "seed": run.seed if run else None,
                     "run_id": run.id if run else None, "code_ref": mv.lineage.get("code_ref"),
                     "code_digest": mv.lineage.get("code_digest"),
                     "libraries": ((mv.lineage.get("environment") or {}).get("libraries"))},
        "data": data,
        "signature": mv.signature,
        "classes": manifest.get("classes"),
        "holdout_metrics": mv.metrics,
        "metric_definitions": (manifest.get("evaluation") or {}).get("definitions"),
        "evaluations": [{"status": e.status, "dataset_id": e.dataset_id, "finished_at": e.finished_at.isoformat() if e.finished_at else None,
                         "metrics": (e.metrics or {}).get("metrics"), "averaging": (e.metrics or {}).get("averaging"),
                         "gates": [g.get("message") for g in e.gate_results or []]} for e in evals],
        "production": production,
        "limitations": limitations,
    }


# ------------------------------------------------------------------------------------------ rendering


def _fmt(v: Any) -> str:
    if v is None or v == "":
        return "—"
    if isinstance(v, float):
        return f"{v:.4f}"
    if isinstance(v, (list, tuple)):
        return ", ".join(_fmt(x) for x in v) or "—"
    if isinstance(v, dict):
        return ", ".join(f"{k}: {_fmt(x)}" for k, x in v.items()) or "—"
    return str(v)


def markdown(c: dict[str, Any]) -> str:
    m, v, a = c["model"], c["version"], c["authored"]
    out = [f"# Model card — {m['name']} v{v['version']}", "",
           f"*Stage:* **{v['stage']}** · *Digest:* `{v['digest']}` · *Framework:* {v['framework']} ({v['format']}) · "
           f"*Generated:* {c['generated_at']}", ""]
    if a.get("summary") or m.get("description"):
        out += [a.get("summary") or m["description"], ""]
    for title, key in (("Owners", "owners"), ("Intended use", "intended_use"), ("Out-of-scope uses", "out_of_scope"),
                       ("Ethical considerations", "ethical_considerations"), ("Caveats", "caveats"), ("Contact", "contact")):
        if a.get(key):
            out += [f"## {title}", "", a[key], ""]
    out += ["## Training", "", f"- Template: `{c['training']['template']}` · seed {c['training']['seed']}",
            f"- Params: `{c['training']['params']}`", f"- Code: `{c['training']['code_ref']}`", ""]
    if c["data"]:
        d = c["data"]
        out += ["## Training data", "", f"- {d['name']} v{d['version']} — {d['rows']} rows × {d['columns']} columns",
                f"- Digest `{d['digest']}` · validation **{d['validation_status']}**",
                f"- Target `{d['target']}` distribution: {_fmt(d['target_distribution'])}", ""]
        out += [f"  - {x}" for x in d["validation_findings"]] + [""]
    out += ["## Evaluation", "", "| metric | holdout |", "|---|---|"]
    out += [f"| {k} | {_fmt(val)} |" for k, val in (c["holdout_metrics"] or {}).items()] + [""]
    for e in c["evaluations"]:
        out += [f"- Evaluation **{e['status']}** ({e['finished_at']}): " + "; ".join(e["gates"] or [])]
    out += ["", "## Inputs", "", "| field | type | required |", "|---|---|---|"]
    out += [f"| {f['name']} | {f.get('type')} | {f.get('required')} |" for f in c["signature"].get("inputs", [])] + [""]
    if c["production"]:
        out += ["## Production", ""]
        for p in c["production"]:
            out += [f"- **{p['deployment']}** ({p['status']}) revisions {p['revisions']}"
                    + (f" · 24h: {_fmt(p.get('last_24h'))}" if p.get("last_24h") else "")
                    + (f" · drift: {_fmt(p.get('drift'))}" if p.get("drift") else "")]
        out += [""]
    out += ["## Limitations & risks", ""] + ([f"- {x}" for x in c["limitations"]] or ["- None recorded."]) + [""]
    return "\n".join(out)


_CSS = """
:root{--ink:#121726;--muted:#5d6479;--line:#e4e0d6;--brass:#a8761b;--bg:#fffdf8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
main{max-width:920px;margin:0 auto;padding:36px 32px 60px}
header{border-bottom:3px solid var(--brass);padding-bottom:14px;margin-bottom:22px}
h1{font-size:26px;margin:0 0 6px}h2{font-size:16px;margin:26px 0 8px;color:var(--brass);text-transform:uppercase;letter-spacing:.08em}
.meta{color:var(--muted);font-size:12.5px}.chip{display:inline-block;padding:1px 8px;border:1px solid var(--line);border-radius:99px;font-size:12px;margin-right:4px}
table{width:100%;border-collapse:collapse;margin:6px 0}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}code{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px}
ul{margin:6px 0 0 18px;padding:0}.risk li{margin-bottom:4px}.empty{color:var(--muted);font-style:italic}
footer{margin-top:34px;color:var(--muted);font-size:11.5px;border-top:1px solid var(--line);padding-top:10px}
@media print{body{background:#fff}main{padding:0}h2{break-after:avoid}table{break-inside:avoid}}
"""


def _e(v: Any) -> str:
    return html.escape(_fmt(v))


def render_html(c: dict[str, Any]) -> str:
    m, v, a = c["model"], c["version"], c["authored"]
    parts = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Model card · {_e(m['name'])} v{v['version']}</title>"
             f"<meta name='viewport' content='width=device-width,initial-scale=1'><style>{_CSS}</style></head><body><main>",
             f"<header><h1>{_e(m['name'])} <span class='chip'>v{v['version']}</span><span class='chip'>{_e(v['stage'])}</span></h1>"
             f"<div class='meta'>{_e(m['task_type'])} · {_e(v['framework'])} ({_e(v['format'])}) · registered {_e(v['registered_at'][:19])} "
             f"· digest <code>{_e(v['digest'])}</code></div></header>"]
    summary = a.get("summary") or m.get("description")
    parts.append(f"<p>{_e(summary)}</p>" if summary else "<p class='empty'>No summary provided — add one in the console.</p>")
    for title, key in (("Owners", "owners"), ("Intended use", "intended_use"), ("Out-of-scope uses", "out_of_scope")):
        parts.append(f"<h2>{title}</h2>" + (f"<p>{_e(a.get(key))}</p>" if a.get(key) else "<p class='empty'>Not documented.</p>"))
    t = c["training"]
    parts.append("<h2>Training</h2><table>" + "".join(
        f"<tr><th>{k}</th><td>{val}</td></tr>" for k, val in [
            ("Template", f"<code>{_e(t['template'])}</code>"), ("Parameters", f"<code>{_e(t['params'])}</code>"),
            ("Seed", _e(t["seed"])), ("Code", f"<code>{_e(t['code_ref'])}</code>"),
            ("Libraries", _e(t["libraries"]))]) + "</table>")
    d = c["data"]
    if d:
        parts.append("<h2>Training data</h2><table>" + "".join(
            f"<tr><th>{k}</th><td>{val}</td></tr>" for k, val in [
                ("Dataset", f"{_e(d['name'])} v{d['version']} — {d['rows']:,} rows × {d['columns']} columns"),
                ("Digest", f"<code>{_e(d['digest'])}</code>"), ("Validation", _e(d["validation_status"])),
                ("Target", f"<code>{_e(d['target'])}</code> · {_e(d['target_distribution'])}"),
                ("Origin", _e((d["lineage"] or {}).get("origin")))]) + "</table>")
        if d["validation_findings"]:
            parts.append("<ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in d["validation_findings"]) + "</ul>")
    parts.append("<h2>Evaluation</h2><table><tr><th>Metric</th><th>Holdout</th><th>Definition</th></tr>" + "".join(
        f"<tr><td>{_e(k)}</td><td>{_e(val)}</td><td class='meta'>{_e((c['metric_definitions'] or {}).get(k.removeprefix('test_')))}</td></tr>"
        for k, val in (c["holdout_metrics"] or {}).items()) + "</table>")
    for e in c["evaluations"]:
        parts.append(f"<p><span class='chip'>gates {_e(e['status'])}</span> {_e(e['finished_at'])} · averaging {_e(e['averaging'])}<br>"
                     + "<br>".join(f"<code>{html.escape(g)}</code>" for g in e["gates"] or []) + "</p>")
    parts.append("<h2>Inputs &amp; outputs</h2><table><tr><th>Field</th><th>Type</th><th>Required</th></tr>" + "".join(
        f"<tr><td><code>{_e(f['name'])}</code></td><td>{_e(f.get('type'))}</td><td>{_e(f.get('required'))}</td></tr>"
        for f in c["signature"].get("inputs", [])) + "</table>"
        + f"<p class='meta'>Outputs: {_e([o['name'] for o in c['signature'].get('outputs', [])])} · classes: {_e(c['classes'])}</p>")
    parts.append("<h2>Production</h2>" + ("<table><tr><th>Deployment</th><th>Status</th><th>Last 24h</th><th>Drift</th><th>Online quality</th></tr>" + "".join(
        f"<tr><td>{_e(p['deployment'])}{' ★' if p['serving_now'] else ''}</td><td>{_e(p['status'])}</td><td>{_e(p.get('last_24h'))}</td>"
        f"<td>{_e(p.get('drift'))}</td><td>{_e(p.get('online_quality'))}</td></tr>" for p in c["production"]) + "</table>"
        if c["production"] else "<p class='empty'>Not deployed.</p>"))
    parts.append("<h2>Limitations &amp; risks</h2>" + ("<ul class='risk'>" + "".join(f"<li>{html.escape(x)}</li>" for x in c["limitations"]) + "</ul>"
                                                   if c["limitations"] else "<p class='empty'>None recorded.</p>"))
    for title, key in (("Ethical considerations", "ethical_considerations"), ("Caveats &amp; recommendations", "caveats"),
                       ("Contact", "contact")):
        if a.get(key):
            parts.append(f"<h2>{title}</h2><p>{_e(a[key])}</p>")
    parts.append(f"<footer>Generated by Orrery at {_e(c['generated_at'][:19])} UTC from registry, lineage, validation, evaluation "
                 "and live telemetry. Offline metrics come from holdout data; online metrics only from ground-truth feedback.</footer>"
                 "</main></body></html>")
    return "".join(parts)


def report_html(title: str, rows: list[dict[str, Any]], subtitle: str = "") -> str:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    body = ("<table><tr>" + "".join(f"<th>{html.escape(k.replace('_', ' '))}</th>" for k in keys) + "</tr>" + "".join(
        "<tr>" + "".join(f"<td>{_e(r.get(k))}</td>" for k in keys) + "</tr>" for r in rows) + "</table>") if rows else \
        "<p class='empty'>No data for this period.</p>"
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{_CSS}"
            "table{font-size:12px}</style></head><body><main>"
            f"<header><h1>{html.escape(title)}</h1><div class='meta'>{html.escape(subtitle)}</div></header>{body}"
            f"<footer>Generated by Orrery at {utcnow().isoformat()[:19]} UTC.</footer></main></body></html>")
