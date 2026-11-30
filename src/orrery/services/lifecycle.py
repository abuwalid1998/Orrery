"""Training runs, pipelines, model registry and evaluation — plus their job handlers."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .. import audit
from ..data.transforms import validate_definition
from ..ml.metrics import apply_gates
from ..ml.templates import TEMPLATES, coerce_params, learning_of
from ..models import (
    Dataset,
    EvaluationRun,
    Experiment,
    Job,
    Metric,
    Model,
    ModelVersion,
    Pipeline,
    PipelineRun,
    TrainingRun,
    utcnow,
)
from ..storage import get_store
from . import jobs
from .data import DataError, require_valid, snapshot
from .notify import notify

STAGES = ["candidate", "validated", "staging", "production", "archived", "deprecated"]
ALLOWED_TRANSITIONS = {
    "candidate": {"validated", "staging", "archived", "deprecated"},
    "validated": {"staging", "production", "archived", "deprecated"},
    "staging": {"production", "validated", "archived", "deprecated"},
    "production": {"staging", "archived", "deprecated"},
    "archived": {"candidate"},
    "deprecated": {"archived"},
}


class LifecycleError(Exception):
    pass


def default_environment(db: Session):
    from ..models import Environment

    env = db.execute(select(Environment).where(Environment.type == "local").order_by(Environment.created_at)).scalars().first()
    if env is None:
        env = db.execute(select(Environment).order_by(Environment.created_at)).scalars().first()
    if env is None:
        raise LifecycleError("no execution environment registered")
    return env


# ------------------------------------------------------------------------------- training


def framework_available(db: Session, env_id: str, tpl) -> bool:
    """A template is usable when its library is importable where the job will run.

    Remote agents report the frameworks they can import in their capabilities; the built-in local
    environment runs inside this process' Python, so a local import check is authoritative there.
    """
    if not tpl.requires:
        return True
    from ..models import Agent, Environment

    env = db.get(Environment, env_id)
    agents = db.execute(select(Agent).where(Agent.environment_id == env_id)).scalars().all() if env else []
    reported = [a.capabilities.get("frameworks") for a in agents if isinstance((a.capabilities or {}).get("frameworks"), dict)]
    if reported:
        return any(r.get(tpl.requires) for r in reported)
    return tpl.available


def normalize_tuning(tuning: dict[str, Any] | None, learning: str) -> dict[str, Any]:
    t = dict(tuning or {})
    if not t.get("enabled"):
        return {"enabled": False}
    if learning == "generative":
        raise LifecycleError("automatic tuning is not available for LLM fine-tuning; compare runs with different "
                             "learning rates instead")
    method = t.get("method", "random")
    if method not in ("random", "grid"):
        raise LifecycleError("tuning.method must be 'random' or 'grid'")
    trials = int(t.get("trials", 20))
    cv = int(t.get("cv", 3))
    if not 1 <= trials <= 500:
        raise LifecycleError("tuning.trials must be between 1 and 500")
    if not 2 <= cv <= 10:
        raise LifecycleError("tuning.cv must be between 2 and 10")
    out = {"enabled": True, "method": method, "trials": trials, "cv": cv}
    if t.get("metric"):
        out["metric"] = str(t["metric"])
    if isinstance(t.get("space"), dict):
        out["space"] = t["space"]
    return out


def get_or_create_experiment(db: Session, project_id: str, name: str) -> Experiment:
    exp = db.execute(select(Experiment).where(Experiment.project_id == project_id, Experiment.name == name)).scalar_one_or_none()
    if exp is None:
        exp = Experiment(project_id=project_id, name=name)
        db.add(exp)
        db.flush()
    return exp


def start_training(db: Session, actor: audit.Actor, *, project_id: str, dataset: Dataset, template: str, task_type: str,
                   target: str | None, params: dict[str, Any], experiment: str = "default", name: str | None = None,
                   seed: int = 42, test_size: float = 0.2, exclude_columns: list[str] | None = None,
                   environment_id: str | None = None, resources: dict[str, Any] | None = None,
                   register_as: str | None = None, code: bytes | None = None, allow_warnings: bool = False,
                   override_reason: str | None = None, idempotency_key: str | None = None,
                   parent_run_id: str | None = None, tuning: dict[str, Any] | None = None) -> TrainingRun:
    if template not in TEMPLATES:
        raise LifecycleError(f"unknown template '{template}'; available: {sorted(TEMPLATES)}")
    tpl = TEMPLATES[template]
    if task_type not in tpl.task_types:
        raise LifecycleError(f"template '{template}' supports {tpl.task_types}, not '{task_type}'")
    if template == "custom" and not code:
        raise LifecycleError("the custom template requires a train.py upload")
    env_id = environment_id or default_environment(db).id
    if not framework_available(db, env_id, tpl):
        raise LifecycleError(f"template '{template}' needs the '{tpl.requires}' library on the execution environment "
                             f"(pip install 'orrery[{'llm' if tpl.framework == 'transformers' else tpl.framework}]')")
    try:
        params = coerce_params(tpl, params or {})
    except ValueError as e:
        raise LifecycleError(str(e)) from e
    learning = learning_of(task_type)
    columns = [c["name"] for c in dataset.schema_.get("columns", [])]
    if learning == "supervised":
        target = target or dataset.target_column
        if not target:
            raise LifecycleError(f"{task_type} is supervised learning: choose the target (label) column to predict")
    elif target == "":
        target = None
    if target and target not in columns:
        raise LifecycleError(f"target column '{target}' is not in dataset {dataset.name}")
    tuning = normalize_tuning(tuning, learning)
    override = require_valid(db, dataset, actor, operation="training", allow_warnings=allow_warnings, reason=override_reason)
    exp = get_or_create_experiment(db, project_id, experiment)
    run = TrainingRun(project_id=project_id, experiment_id=exp.id, name=name, task_type=task_type, template=template,
                      params=params, dataset_id=dataset.id, dataset_digest=dataset.digest, target_column=target, seed=seed,
                      resources=resources or {}, environment_id=env_id, register_as=register_as,
                      validation_override=override, created_by=actor.id, parent_run_id=parent_run_id,
                      config={"test_size": test_size, "exclude_columns": exclude_columns or [], "learning": learning,
                              "tuning": tuning})
    db.add(run)
    db.flush()
    code_uri = None
    if code:
        from ..storage import sha256_bytes

        run.code_digest = sha256_bytes(code)
        code_uri = get_store().put_bytes(f"code/{project_id}/{run.id}/train.py", code)
        run.code_ref = code_uri
    else:
        from .. import __version__

        run.code_ref = f"orrery-template://{template}@{__version__}"
    payload = {
        "run_id": run.id, "dataset_uri": dataset.artifact_uri, "dataset_digest": dataset.digest, "code_uri": code_uri,
        "resources": resources or {},
        "spec": {"template": template, "task_type": task_type, "target": target, "params": params, "seed": seed,
                 "test_size": test_size, "exclude_columns": exclude_columns or [], "dataset_digest": dataset.digest,
                 "tuning": tuning},
    }
    job = jobs.enqueue(db, "train", env_id, payload, project_id=project_id, idempotency_key=idempotency_key,
                       timeout_s=int((resources or {}).get("timeout_s", 3600)), created_by=actor.id)
    run.job_id = job.id
    audit.record(db, actor, "training.started", "training_run", run.id, project_id=project_id,
                 details={"template": template, "dataset": f"{dataset.name}:v{dataset.version}", "params": params,
                          "environment_id": env_id, "job_id": job.id, "validation_override": override})
    return run


def _run_for_job(db: Session, job: Job) -> TrainingRun | None:
    return db.execute(select(TrainingRun).where(TrainingRun.job_id == job.id)).scalar_one_or_none()


@jobs.on_event("train")
def _train_event(db: Session, job: Job, kind: str, payload: dict[str, Any]) -> None:
    run = _run_for_job(db, job)
    if run is None:
        return
    if run.status == "queued":
        run.status, run.started_at = "running", utcnow()
    if kind == "metrics":
        for m in payload.get("metrics", []):
            db.add(Metric(run_id=run.id, name=m["name"], value=m["value"], step=m.get("step", 0)))


@jobs.on_complete("train")
def _train_done(db: Session, job: Job, result: dict[str, Any]) -> None:
    run = _run_for_job(db, job)
    if run is None:
        return
    manifest = result.get("manifest", {})
    run.status, run.ended_at = "succeeded", utcnow()
    run.started_at = run.started_at or job.claimed_at
    run.artifact_uri, run.artifact_digest = result["artifact_uri"], result["digest"]
    run.metrics = manifest.get("metrics", {})
    run.runtime_env = manifest.get("environment", {})
    audit.record(db, audit.Actor(job.agent_id, None, "agent"), "training.completed", "training_run", run.id,
                 project_id=run.project_id, details={"metrics": run.metrics, "digest": run.artifact_digest})
    if run.register_as:
        model = get_or_create_model(db, run.project_id, run.register_as, run.task_type)
        mv = register_version(db, audit.SYSTEM, model, artifact_uri=run.artifact_uri, digest=run.artifact_digest,
                              manifest=manifest, run=run)
        run.model_version_id = mv.id
    from .automation import after_training

    after_training(db, run)
    notify(db, run.project_id, "training.succeeded", f"Training run {run.name or run.id} succeeded",
           f"Template {run.template}; test metrics: " + ", ".join(f"{k}={v:.4f}" for k, v in list(run.metrics.items())[:4]),
           link=f"/runs/{run.id}")


@jobs.on_fail("train")
def _train_failed(db: Session, job: Job, result: dict[str, Any]) -> None:
    run = _run_for_job(db, job)
    if run is None:
        return
    run.status = "cancelled" if result.get("cancelled") else "failed"
    run.error, run.ended_at = job.error, utcnow()
    audit.record(db, audit.SYSTEM, f"training.{run.status}", "training_run", run.id, project_id=run.project_id,
                 result="failure", details={"error": (job.error or "")[:500]})
    if run.status == "failed":
        notify(db, run.project_id, "training.failed", f"Training run {run.name or run.id} failed", job.error or "",
               severity="warning", link=f"/runs/{run.id}")


# ------------------------------------------------------------------------------- registry


def get_or_create_model(db: Session, project_id: str, name: str, task_type: str, description: str | None = None) -> Model:
    m = db.execute(select(Model).where(Model.project_id == project_id, Model.name == name)).scalar_one_or_none()
    if m is None:
        m = Model(project_id=project_id, name=name, task_type=task_type, description=description)
        db.add(m)
        db.flush()
    return m


def register_version(db: Session, actor: audit.Actor, model: Model, *, artifact_uri: str, digest: str,
                     manifest: dict[str, Any], run: TrainingRun | None = None, description: str | None = None,
                     trusted: bool = True) -> ModelVersion:
    for mv in db.execute(select(ModelVersion).where(ModelVersion.model_id == model.id)).scalars():
        if mv.digest == digest:
            return mv  # idempotent re-registration of identical bytes
    version = int(db.execute(select(func.max(ModelVersion.version)).where(ModelVersion.model_id == model.id)).scalar() or 0) + 1
    if not manifest.get("signature", {}).get("inputs"):
        raise LifecycleError("a model signature (inputs) is required before registration")
    lineage = {
        "training_run_id": run.id if run else None,
        "dataset_id": run.dataset_id if run else None,
        "dataset_digest": run.dataset_digest if run else manifest.get("training", {}).get("dataset_digest"),
        "code_ref": run.code_ref if run else None,
        "code_digest": run.code_digest if run else None,
        "template": run.template if run else manifest.get("training", {}).get("template"),
        "params": run.params if run else manifest.get("training", {}).get("params"),
        "seed": run.seed if run else manifest.get("training", {}).get("seed"),
        "environment": manifest.get("environment"),
    }
    mv = ModelVersion(model_id=model.id, version=version, digest=digest, framework=manifest.get("framework", "unknown"),
                      format=manifest.get("flavor", "unknown"), signature=manifest.get("signature", {}),
                      artifact_uri=artifact_uri, metrics=manifest.get("metrics", {}), run_id=run.id if run else None,
                      lineage={**lineage, "manifest": {k: manifest.get(k) for k in (
                          "task_type", "target", "classes", "input_example", "prediction_baseline", "evaluation")}},
                      stage="candidate", trusted=trusted, description=description, created_by=actor.id)
    db.add(mv)
    db.flush()
    model.aliases = {**(model.aliases or {}), "latest-candidate": mv.id}
    audit.record(db, actor, "model.registered", "model_version", mv.id, project_id=model.project_id,
                 details={"model": model.name, "version": version, "digest": digest, "run_id": mv.run_id})
    return mv


def transition(db: Session, actor: audit.Actor, mv: ModelVersion, stage: str, reason: str | None = None) -> ModelVersion:
    if stage not in STAGES:
        raise LifecycleError(f"unknown stage '{stage}'")
    if stage == mv.stage:
        return mv
    if stage not in ALLOWED_TRANSITIONS[mv.stage]:
        raise LifecycleError(f"cannot move from {mv.stage} to {stage}; allowed: {sorted(ALLOWED_TRANSITIONS[mv.stage])}")
    if stage == "production":
        gate_ok = db.execute(select(EvaluationRun).where(EvaluationRun.model_version_id == mv.id,
                                                         EvaluationRun.status == "passed")).first()
        if not gate_ok and mv.stage != "staging":
            raise LifecycleError("promotion to production requires a passed evaluation (quality gates) or staging first")
    before = mv.stage
    mv.stage = stage
    model = db.get(Model, mv.model_id)
    if stage == "production" and model:
        model.aliases = {**(model.aliases or {}), "production": mv.id, "champion": mv.id}
    audit.record(db, actor, "model.stage_changed", "model_version", mv.id, project_id=model.project_id if model else None,
                 reason=reason, details={"from": before, "to": stage})
    return mv


def set_alias(db: Session, actor: audit.Actor, model: Model, alias: str, mv: ModelVersion | None) -> None:
    if alias == "latest":
        raise LifecycleError("'latest' is ambiguous and cannot be used as an alias")
    aliases = dict(model.aliases or {})
    before = aliases.get(alias)
    if mv is None:
        aliases.pop(alias, None)
    else:
        aliases[alias] = mv.id
    model.aliases = aliases
    audit.record(db, actor, "model.alias_set", "model", model.id, project_id=model.project_id,
                 details={"alias": alias, "before": before, "after": mv.id if mv else None})


# ------------------------------------------------------------------------------- evaluation


def start_evaluation(db: Session, actor: audit.Actor, mv: ModelVersion, dataset: Dataset, gates: list[dict[str, Any]],
                     split: str | None = None, environment_id: str | None = None, allow_warnings: bool = False) -> EvaluationRun:
    require_valid(db, dataset, actor, operation="evaluation", allow_warnings=allow_warnings)
    model = db.get(Model, mv.model_id)
    ev = EvaluationRun(model_version_id=mv.id, dataset_id=dataset.id, gates=gates)
    db.add(ev)
    db.flush()
    target = (mv.lineage.get("manifest") or {}).get("target") or dataset.target_column
    payload = {"evaluation_id": ev.id, "model_uri": mv.artifact_uri, "model_digest": mv.digest,
               "dataset_uri": dataset.artifact_uri, "target": target, "split": split}
    prod_id = (model.aliases or {}).get("production")
    if prod_id and prod_id != mv.id and any(g.get("relative_to") == "baseline" for g in gates):
        prod = db.get(ModelVersion, prod_id)
        # Champion/challenger: score the production model on the *same* data in the same job, so relative
        # gates compare like with like (never candidate-on-eval-set vs. champion-on-its-own-holdout).
        payload |= {"baseline_model_version_id": prod.id, "baseline_model_uri": prod.artifact_uri,
                    "baseline_model_digest": prod.digest}
    job = jobs.enqueue(db, "evaluate", environment_id or default_environment(db).id, payload,
                       project_id=model.project_id, created_by=actor.id)
    ev.job_id = job.id
    ev.status = "running"
    audit.record(db, actor, "model.evaluation_started", "model_version", mv.id, project_id=model.project_id,
                 details={"evaluation_id": ev.id, "dataset": f"{dataset.name}:v{dataset.version}", "gates": gates})
    return ev


@jobs.on_complete("evaluate")
def _eval_done(db: Session, job: Job, result: dict[str, Any]) -> None:
    ev = db.get(EvaluationRun, job.payload["evaluation_id"])
    mv = db.get(ModelVersion, ev.model_version_id)
    model = db.get(Model, mv.model_id)
    baseline = None
    if (result.get("baseline") or {}).get("metrics"):
        baseline = result["baseline"]["metrics"]  # champion scored on the same evaluation data
        result["baseline"]["model_version_id"] = job.payload.get("baseline_model_version_id")
        result["baseline_source"] = "production model evaluated on the same dataset"
    else:
        prod_id = (model.aliases or {}).get("production")
        if prod_id and prod_id != mv.id:
            prod = db.get(ModelVersion, prod_id)
            if prod:
                baseline = {k.removeprefix("test_"): v for k, v in (prod.metrics or {}).items()}
                result["baseline_source"] = "production model's training-holdout metrics (fallback)"
    passed, gate_results = apply_gates(result.get("metrics", {}), ev.gates, baseline)
    ev.metrics = result
    ev.gate_results = gate_results
    ev.status = "passed" if passed else "failed"
    ev.finished_at = utcnow()
    if passed and mv.stage == "candidate":
        mv.stage = "validated"
    audit.record(db, audit.SYSTEM, "model.evaluated", "model_version", mv.id, project_id=model.project_id,
                 result="success" if passed else "failure",
                 details={"evaluation_id": ev.id, "status": ev.status, "metrics": result.get("metrics")})
    notify(db, model.project_id, "evaluation.completed",
           f"{model.name} v{mv.version} quality gates {'PASSED' if passed else 'FAILED'}",
           "\n".join(g["message"] for g in gate_results) or "no gates configured",
           severity="info" if passed else "warning", link=f"/models/{model.id}")
    from .automation import after_evaluation

    after_evaluation(db, ev, passed)


@jobs.on_fail("evaluate")
def _eval_failed(db: Session, job: Job, result: dict[str, Any]) -> None:
    ev = db.get(EvaluationRun, job.payload["evaluation_id"])
    if ev:
        ev.status, ev.error, ev.finished_at = "error", job.error, utcnow()


# ------------------------------------------------------------------------------- pipelines


def save_pipeline(db: Session, actor: audit.Actor, project_id: str, name: str, definition: dict[str, Any],
                  description: str | None = None) -> Pipeline:
    try:
        validate_definition(definition)
    except ValueError as e:
        raise LifecycleError(str(e)) from e
    latest = db.execute(select(Pipeline).where(Pipeline.project_id == project_id, Pipeline.name == name)
                        .order_by(Pipeline.version.desc()).limit(1)).scalar_one_or_none()
    if latest and latest.definition == definition:
        return latest
    p = Pipeline(project_id=project_id, name=name, version=(latest.version + 1) if latest else 1, definition=definition,
                 description=description)
    db.add(p)
    db.flush()
    audit.record(db, actor, "pipeline.saved", "pipeline", p.id, project_id=project_id,
                 details={"name": name, "version": p.version, "steps": len(definition.get("steps", []))})
    return p


def run_pipeline(db: Session, actor: audit.Actor, p: Pipeline, environment_id: str | None = None,
                 input_overrides: dict[str, str] | None = None, allow_warnings: bool = False) -> PipelineRun:
    inputs = {**p.definition.get("inputs", {}), **(input_overrides or {})}
    refs = {}
    for name, ds_id in inputs.items():
        ds = db.get(Dataset, ds_id)
        if ds is None:
            raise LifecycleError(f"input '{name}' references unknown dataset {ds_id}")
        # Preprocessing exists to fix warnings (nulls, duplicates…), so warnings may flow in — audited.
        require_valid(db, ds, actor, operation="pipeline", allow_warnings=True,
                      reason="pipeline input: warnings permitted for preprocessing")
        refs[name] = {"uri": ds.artifact_uri, "digest": ds.digest, "dataset_id": ds.id}
    run = PipelineRun(pipeline_id=p.id, project_id=p.project_id, input_refs=[r["dataset_id"] for r in refs.values()])
    db.add(run)
    db.flush()
    job = jobs.enqueue(db, "pipeline", environment_id or default_environment(db).id,
                       {"pipeline_run_id": run.id, "definition": p.definition, "inputs": refs},
                       project_id=p.project_id, max_attempts=int(p.definition.get("retry", 1)) + 1,
                       timeout_s=int(p.definition.get("timeout_s", 1800)), created_by=actor.id)
    run.job_id, run.status = job.id, "queued"
    audit.record(db, actor, "pipeline.run_started", "pipeline_run", run.id, project_id=p.project_id,
                 details={"pipeline": f"{p.name}:v{p.version}", "inputs": run.input_refs, "job_id": job.id})
    return run


@jobs.on_complete("pipeline")
def _pipeline_done(db: Session, job: Job, result: dict[str, Any]) -> None:
    run = db.get(PipelineRun, job.payload["pipeline_run_id"])
    p = db.get(Pipeline, run.pipeline_id)
    outs = []
    store = get_store()
    for name, ref in result.get("outputs", {}).items():
        with tempfile.TemporaryDirectory() as d:
            df = pd.read_parquet(store.get_file(ref["uri"], Path(d) / "o.parquet"))
        parent_target = next((db.get(Dataset, i).target_column for i in run.input_refs if db.get(Dataset, i)), None)
        ds = snapshot(db, project_id=run.project_id, name=name, df=df, original_format="pipeline",
                      actor=audit.SYSTEM, target_column=parent_target if parent_target in df.columns else None,
                      lineage={"origin": "pipeline", "pipeline_id": p.id, "pipeline_version": p.version,
                               "pipeline_run_id": run.id, "parents": run.input_refs})
        outs.append(ds.id)
    run.output_refs, run.step_status, run.status, run.finished_at = outs, result.get("step_status", {}), "succeeded", utcnow()
    audit.record(db, audit.SYSTEM, "pipeline.run_completed", "pipeline_run", run.id, project_id=run.project_id,
                 details={"outputs": outs})


@jobs.on_fail("pipeline")
def _pipeline_failed(db: Session, job: Job, result: dict[str, Any]) -> None:
    run = db.get(PipelineRun, job.payload["pipeline_run_id"])
    if run:
        run.status, run.error, run.finished_at = "failed", job.error, utcnow()
        notify(db, run.project_id, "pipeline.failed", f"Pipeline run {run.id} failed", job.error or "",
               severity="warning", link=f"/pipelines/{run.pipeline_id}")


__all__ = ["DataError", "LifecycleError"]
