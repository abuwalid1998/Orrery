"""Training runs, experiments, model registry and evaluation."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import audit
from ..db import get_db
from ..ml.package import contract_from_signature, read_manifest, unpack
from ..ml.templates import catalog
from ..models import (
    Dataset,
    Deployment,
    DeploymentRevision,
    EvaluationRun,
    Experiment,
    Job,
    Metric,
    Model,
    ModelVersion,
    TrainingRun,
)
from ..services import jobs as jobs_svc
from ..services import lifecycle
from ..storage import get_store, sha256_file
from .common import ApiError, current_actor, fetch, project_for, serialize

router = APIRouter()


@router.get("/training-templates", tags=["training"])
def templates(actor=Depends(current_actor)):
    return catalog()


@router.get("/training-tasks", tags=["training"])
def training_tasks(actor=Depends(current_actor)):
    """Learning types (supervised / unsupervised / generative) and the task types under each."""
    from ..ml.templates import LEARNING_TYPES, TASKS

    return {"learning_types": LEARNING_TYPES,
            "tasks": [{"name": k, **v, "templates": [t["name"] for t in catalog() if k in t["task_types"]]}
                      for k, v in TASKS.items()]}


class RecommendIn(BaseModel):
    dataset_id: str
    target: str | None = None
    task_type: str | None = None
    environment_id: str | None = None


@router.post("/training/recommend", tags=["training"])
def recommend(body: RecommendIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    """Algorithm advisor: infer the learning problem and rank algorithms for this dataset, with reasons."""
    from ..models import Environment
    from ..services import advisor

    ds = fetch(db, Dataset, body.dataset_id, "dataset")
    project_for(db, actor, ds.project_id, "read")
    env = db.get(Environment, body.environment_id) if body.environment_id else lifecycle.default_environment(db)
    caps = (env.capabilities or {}) if env else {}
    target = body.target if body.target is not None else None
    try:
        return advisor.recommend(ds.profile or {}, target=target or None, task_type=body.task_type,
                                 frameworks=caps.get("frameworks"), gpus=caps.get("gpus")) | {
            "dataset": {"id": ds.id, "name": ds.name, "version": ds.version, "target_column": ds.target_column},
            "environment": {"id": env.id, "name": env.name} if env else None}
    except ValueError as e:
        raise ApiError(400, "invalid_request", str(e)) from e


class TrainingIn(BaseModel):
    project_id: str
    dataset_id: str
    template: str
    task_type: str = "classification"
    target: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    experiment: str = "default"
    name: str | None = None
    seed: int = 42
    test_size: float = Field(0.2, gt=0, lt=1)
    exclude_columns: list[str] = Field(default_factory=list)
    environment_id: str | None = None
    resources: dict[str, Any] = Field(default_factory=dict, description="memory_mb, timeout_s, cpu, gpu")
    register_as: str | None = Field(None, description="register the output as a candidate version of this model")
    allow_warnings: bool = False
    override_reason: str | None = None
    idempotency_key: str | None = None
    tuning: dict[str, Any] | None = Field(None, description="automatic hyper-parameter search: {enabled, method: "
                                          "random|grid, trials, cv, metric, space}")


def _start(db, actor, body: TrainingIn, code: bytes | None = None, parent: str | None = None):
    project_for(db, actor, body.project_id)
    ds = fetch(db, Dataset, body.dataset_id, "dataset")
    if ds.project_id != body.project_id:
        raise ApiError(400, "cross_project", "dataset belongs to another project")
    run = lifecycle.start_training(
        db, actor, project_id=body.project_id, dataset=ds, template=body.template, task_type=body.task_type,
        target=body.target, params=body.params, experiment=body.experiment, name=body.name, seed=body.seed,
        test_size=body.test_size, exclude_columns=body.exclude_columns, environment_id=body.environment_id,
        resources=body.resources, register_as=body.register_as, code=code, allow_warnings=body.allow_warnings,
        override_reason=body.override_reason, idempotency_key=body.idempotency_key, parent_run_id=parent,
        tuning=body.tuning)
    return serialize(run) | {"status_url": f"/api/v1/training-runs/{run.id}"}


@router.post("/training-runs", status_code=202, tags=["training"])
def start_run(body: TrainingIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    return _start(db, actor, body)


@router.post("/training-runs/custom", status_code=202, tags=["training"])
async def start_custom_run(spec: str = Form(..., description="TrainingIn as JSON"), code: UploadFile = File(...),
                           actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    body = TrainingIn(**{**json.loads(spec), "template": "custom"})
    return _start(db, actor, body, await code.read())


@router.get("/training-runs", tags=["training"])
def list_runs(project_id: str, experiment_id: str | None = None, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, project_id)
    q = select(TrainingRun).where(TrainingRun.project_id == project_id)
    if experiment_id:
        q = q.where(TrainingRun.experiment_id == experiment_id)
    return [serialize(r) for r in db.execute(q.order_by(TrainingRun.created_at.desc()).limit(200)).scalars()]


@router.get("/training-runs/{run_id}", tags=["training"])
def get_run(run_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    r = fetch(db, TrainingRun, run_id, "training run")
    project_for(db, actor, r.project_id)
    job = db.get(Job, r.job_id) if r.job_id else None
    series: dict[str, list[dict[str, Any]]] = {}
    for m in db.execute(select(Metric).where(Metric.run_id == r.id).order_by(Metric.step)).scalars():
        series.setdefault(m.name, []).append({"step": m.step, "value": m.value})
    ds = db.get(Dataset, r.dataset_id)
    return serialize(r) | {
        "job": serialize(job, {"logs", "payload"}) if job else None,
        "metric_series": series,
        "dataset": {"id": ds.id, "name": ds.name, "version": ds.version, "digest": ds.digest} if ds else None,
        "experiment": serialize(db.get(Experiment, r.experiment_id)),
    }


@router.get("/training-runs/{run_id}/logs", tags=["training"])
def run_logs(run_id: str, offset: int = 0, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    r = fetch(db, TrainingRun, run_id, "training run")
    project_for(db, actor, r.project_id)
    job = db.get(Job, r.job_id) if r.job_id else None
    logs = job.logs if job else ""
    return {"offset": len(logs), "text": logs[offset:], "status": r.status}


@router.post("/training-runs/{run_id}/cancel", tags=["training"])
def cancel_run(run_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    r = fetch(db, TrainingRun, run_id, "training run")
    project_for(db, actor, r.project_id)
    job = fetch(db, Job, r.job_id, "job")
    jobs_svc.cancel(db, job)
    audit.record(db, actor, "training.cancel_requested", "training_run", r.id, project_id=r.project_id)
    return {"status": job.status, "cancel_requested": job.cancel_requested}


@router.post("/training-runs/{run_id}/retry", status_code=202, tags=["training"])
def retry_run(run_id: str, body: dict[str, Any] | None = None, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    """Re-run with the same configuration — optionally on a newer dataset version (controlled retraining)."""
    r = fetch(db, TrainingRun, run_id, "training run")
    body = body or {}
    exp = db.get(Experiment, r.experiment_id)
    code = None
    if r.code_ref and r.code_ref.startswith(("file://", "s3://")):
        code = get_store().read_bytes(r.code_ref)
    spec = TrainingIn(project_id=r.project_id, dataset_id=body.get("dataset_id", r.dataset_id), template=r.template,
                      task_type=r.task_type, target=r.target_column, params=body.get("params", r.params),
                      experiment=exp.name, name=body.get("name", (r.name or "run") + " (retry)"), seed=r.seed,
                      test_size=r.config.get("test_size", 0.2), exclude_columns=r.config.get("exclude_columns", []),
                      environment_id=body.get("environment_id", r.environment_id), resources=r.resources,
                      register_as=body.get("register_as", r.register_as), allow_warnings=body.get("allow_warnings", False),
                      override_reason=body.get("override_reason"),
                      tuning=body.get("tuning", (r.config or {}).get("tuning")))
    return _start(db, actor, spec, code, parent=r.id)


@router.get("/experiments", tags=["training"])
def list_experiments(project_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, project_id)
    out = []
    for e in db.execute(select(Experiment).where(Experiment.project_id == project_id)).scalars():
        runs = list(db.execute(select(TrainingRun).where(TrainingRun.experiment_id == e.id)).scalars())
        out.append(serialize(e) | {"runs": len(runs), "succeeded": sum(1 for r in runs if r.status == "succeeded")})
    return out


@router.get("/experiments/{experiment_id}/runs", tags=["training"])
def compare_runs(experiment_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    """Side-by-side comparison with the exact inputs that produced each run."""
    e = fetch(db, Experiment, experiment_id, "experiment")
    project_for(db, actor, e.project_id)
    rows = []
    for r in db.execute(select(TrainingRun).where(TrainingRun.experiment_id == e.id)
                        .order_by(TrainingRun.created_at.desc())).scalars():
        ds = db.get(Dataset, r.dataset_id)
        rows.append({"id": r.id, "name": r.name, "status": r.status, "template": r.template, "params": r.params,
                     "seed": r.seed, "metrics": r.metrics, "dataset": f"{ds.name}:v{ds.version}" if ds else None,
                     "dataset_digest": r.dataset_digest, "code_ref": r.code_ref, "code_digest": r.code_digest,
                     "artifact_digest": r.artifact_digest, "libraries": (r.runtime_env or {}).get("libraries"),
                     "created_at": r.created_at.isoformat(),
                     "duration_s": (r.ended_at - r.started_at).total_seconds() if r.ended_at and r.started_at else None})
    keys = sorted({k for row in rows for k in (row["metrics"] or {})})
    return {"experiment": serialize(e), "metric_keys": keys, "runs": rows}


# ------------------------------------------------------------------------------ registry
class ModelIn(BaseModel):
    project_id: str
    name: str
    task_type: str = "classification"
    description: str | None = None


@router.get("/models", tags=["registry"])
def list_models(project_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, project_id)
    out = []
    for m in db.execute(select(Model).where(Model.project_id == project_id).order_by(Model.name)).scalars():
        versions = list(db.execute(select(ModelVersion).where(ModelVersion.model_id == m.id)
                                   .order_by(ModelVersion.version.desc())).scalars())
        out.append(serialize(m) | {"versions": len(versions),
                                   "latest": serialize(versions[0]) if versions else None,
                                   "stages": {v.stage: v.version for v in reversed(versions)}})
    return out


@router.post("/models", status_code=201, tags=["registry"])
def create_model(body: ModelIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, body.project_id)
    m = lifecycle.get_or_create_model(db, body.project_id, body.name, body.task_type, body.description)
    audit.record(db, actor, "model.created", "model", m.id, project_id=body.project_id, details=body.model_dump())
    return serialize(m)


@router.get("/models/{model_id}", tags=["registry"])
def get_model(model_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    m = fetch(db, Model, model_id, "model")
    project_for(db, actor, m.project_id)
    deps = db.execute(select(Deployment).where(Deployment.model_id == m.id)).scalars()
    return serialize(m) | {"deployments": [serialize(d, {"contract"}) for d in deps]}


@router.get("/models/{model_id}/versions", tags=["registry"])
def list_versions(model_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    m = fetch(db, Model, model_id, "model")
    project_for(db, actor, m.project_id)
    out = []
    for v in db.execute(select(ModelVersion).where(ModelVersion.model_id == m.id).order_by(ModelVersion.version.desc())).scalars():
        evs = list(db.execute(select(EvaluationRun).where(EvaluationRun.model_version_id == v.id)
                              .order_by(EvaluationRun.created_at.desc())).scalars())
        out.append(serialize(v) | {"aliases": [a for a, i in (m.aliases or {}).items() if i == v.id],
                                   "evaluations": [serialize(e) for e in evs]})
    return out


@router.post("/models/{model_id}/versions", status_code=201, tags=["registry"])
async def upload_version(model_id: str, file: UploadFile = File(..., description="Orrery model package (.tar.gz)"),
                         description: str | None = Form(None), trusted: bool = Form(False),
                         actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    """Register an externally built model package. Untrusted by default (spec §12.5)."""
    m = fetch(db, Model, model_id, "model")
    project_for(db, actor, m.project_id)
    with tempfile.TemporaryDirectory() as d:
        arc = Path(d) / "model.tar.gz"
        arc.write_bytes(await file.read())
        try:
            manifest = read_manifest(unpack(arc, Path(d) / "x"))  # manifest is JSON; no model code is loaded
        except Exception as e:  # noqa: BLE001
            raise ApiError(422, "invalid_package", f"not a valid Orrery model package: {e}") from e
        digest = sha256_file(arc)
        uri = get_store().put_file(f"models/{m.project_id}/{m.name}/{digest[7:]}.tar.gz", arc)
    mv = lifecycle.register_version(db, actor, m, artifact_uri=uri, digest=digest, manifest=manifest,
                                    description=description, trusted=trusted)
    return serialize(mv)


@router.get("/model-versions/{mv_id}", tags=["registry"])
def get_version(mv_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    mv = fetch(db, ModelVersion, mv_id, "model version")
    m = db.get(Model, mv.model_id)
    project_for(db, actor, m.project_id)
    deps = []
    for r in db.execute(select(DeploymentRevision).where(DeploymentRevision.model_version_id == mv.id)).scalars():
        d = db.get(Deployment, r.deployment_id)
        deps.append({"deployment": d.name, "deployment_id": d.id, "revision": r.revision, "status": r.status,
                     "created_at": r.created_at.isoformat()})
    run = db.get(TrainingRun, mv.run_id) if mv.run_id else None
    ds = db.get(Dataset, run.dataset_id) if run else None
    return serialize(mv) | {
        "model": serialize(m),
        "contract": contract_from_signature(mv.signature),
        "deployment_history": deps,
        "lineage_graph": {
            "source_datasets": (ds.lineage or {}).get("parents", []) if ds else [],
            "dataset": {"id": ds.id, "name": ds.name, "version": ds.version, "digest": ds.digest,
                        "validation_status": ds.validation_status} if ds else None,
            "training_run": {"id": run.id, "template": run.template, "code_ref": run.code_ref, "seed": run.seed} if run else None,
        },
    }


class StageIn(BaseModel):
    stage: str
    reason: str | None = None


@router.post("/model-versions/{mv_id}/stage", tags=["registry"])
def set_stage(mv_id: str, body: StageIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    from ..services.approvals import policy
    from .approvals import gate

    mv = fetch(db, ModelVersion, mv_id, "model version")
    model = db.get(Model, mv.model_id)
    project = project_for(db, actor, model.project_id)
    if body.stage == "production" and mv.stage != "production":
        if body.stage not in lifecycle.ALLOWED_TRANSITIONS.get(mv.stage, set()):
            raise ApiError(409, "precondition_failed", f"cannot move from {mv.stage} to production")
        pending = gate(db, actor, project, needed=policy(project)["production_promotion"], kind="model_stage",
                       resource_type="model_version", resource_id=mv.id,
                       summary=f"Promote {model.name} v{mv.version} to production",
                       payload={"model_version_id": mv.id, "stage": "production", "reason": body.reason}, reason=body.reason)
        if pending:
            return pending
    return serialize(lifecycle.transition(db, actor, mv, body.stage, body.reason))


class AliasIn(BaseModel):
    alias: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,40}$")
    model_version_id: str | None = None


@router.post("/models/{model_id}/aliases", tags=["registry"])
def set_alias(model_id: str, body: AliasIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    m = fetch(db, Model, model_id, "model")
    project_for(db, actor, m.project_id)
    mv = fetch(db, ModelVersion, body.model_version_id, "model version") if body.model_version_id else None
    if mv and mv.model_id != m.id:
        raise ApiError(400, "invalid_version", "version belongs to another model")
    lifecycle.set_alias(db, actor, m, body.alias, mv)
    return serialize(m)


class EvaluateIn(BaseModel):
    dataset_id: str
    gates: list[dict[str, Any]] = Field(default_factory=list,
                                        examples=[[{"metric": "f1", "op": ">=", "threshold": 0.8}]])
    split: str | None = Field(None, description="evaluate only rows with this value in the `split` column")
    environment_id: str | None = None
    allow_warnings: bool = False


@router.post("/model-versions/{mv_id}/evaluate", status_code=202, tags=["registry"])
def evaluate(mv_id: str, body: EvaluateIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    mv = fetch(db, ModelVersion, mv_id, "model version")
    m = db.get(Model, mv.model_id)
    project_for(db, actor, m.project_id)
    ds = fetch(db, Dataset, body.dataset_id, "dataset")
    ev = lifecycle.start_evaluation(db, actor, mv, ds, body.gates, body.split, body.environment_id, body.allow_warnings)
    return serialize(ev)


@router.get("/evaluations/{eval_id}", tags=["registry"])
def get_evaluation(eval_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    ev = fetch(db, EvaluationRun, eval_id, "evaluation")
    mv = db.get(ModelVersion, ev.model_version_id)
    project_for(db, actor, db.get(Model, mv.model_id).project_id)
    ds = db.get(Dataset, ev.dataset_id)
    return serialize(ev) | {"dataset": {"id": ds.id, "name": ds.name, "version": ds.version} if ds else None}


class CardIn(BaseModel):
    summary: str | None = None
    owners: str | None = None
    intended_use: str | None = None
    out_of_scope: str | None = None
    limitations: str | None = Field(None, description="one per line; appended to auto-detected limitations")
    ethical_considerations: str | None = None
    caveats: str | None = None
    contact: str | None = None


@router.patch("/models/{model_id}/card", tags=["registry"])
def edit_card(model_id: str, body: CardIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    m = fetch(db, Model, model_id, "model")
    project_for(db, actor, m.project_id)
    before = dict(m.card or {})
    m.card = {**before, **body.model_dump(exclude_none=True)}
    audit.record(db, actor, "model.card_updated", "model", m.id, project_id=m.project_id,
                 details=audit.diff(before, m.card))
    return m.card


@router.get("/model-versions/{mv_id}/card", tags=["registry"])
def model_card(mv_id: str, fmt: str = Query("json", pattern="^(json|md|html)$"), actor=Depends(current_actor),
               db: Session = Depends(get_db, scope="function")):
    """Generated model card (governance documentation). ``fmt=html`` is print-ready (Save as PDF)."""
    from fastapi.responses import HTMLResponse, PlainTextResponse

    from ..services import cards

    mv = fetch(db, ModelVersion, mv_id, "model version")
    m = db.get(Model, mv.model_id)
    project_for(db, actor, m.project_id)
    c = cards.build(db, mv)
    if fmt == "html":
        return HTMLResponse(cards.render_html(c))
    if fmt == "md":
        return PlainTextResponse(cards.markdown(c), media_type="text/markdown",
                                 headers={"Content-Disposition": f'inline; filename="{m.name}-v{mv.version}-model-card.md"'})
    return c


@router.get("/model-versions/{mv_id}/download", tags=["registry"])
def download_version(mv_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    from fastapi.responses import Response

    mv = fetch(db, ModelVersion, mv_id, "model version")
    m = db.get(Model, mv.model_id)
    project_for(db, actor, m.project_id)
    audit.record(db, actor, "model.downloaded", "model_version", mv.id, project_id=m.project_id)
    return Response(get_store().read_bytes(mv.artifact_uri), media_type="application/gzip",
                    headers={"Content-Disposition": f'attachment; filename="{m.name}-v{mv.version}.tar.gz"',
                             "X-Orrery-Digest": mv.digest})
