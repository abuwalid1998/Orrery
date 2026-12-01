"""Projects, secrets, data sources, datasets, validation and pipelines."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import audit
from ..data.connectors import CONNECTORS, SUPPORTED_FORMATS, get_connector
from ..data.profiling import preview
from ..data.transforms import OPS
from ..data.validation import RULES
from ..db import get_db
from ..models import Dataset, DataSource, Pipeline, PipelineRun, Project, ProjectMember, Secret, ValidationRun
from ..secrets_store import delete_secret, put_secret, resolve_secret
from ..services import data as data_svc
from ..services import lifecycle
from .common import (
    ApiError,
    current_actor,
    fetch,
    member_project_ids,
    not_found,
    project_for,
    require_admin,
    serialize,
)

router = APIRouter()


# ------------------------------------------------------------------------------ projects
class ProjectIn(BaseModel):
    name: str = Field(min_length=2, max_length=200)
    description: str | None = None
    tags: list[str] = Field(default_factory=list)


class ProjectPatch(BaseModel):
    description: str | None = None
    tags: list[str] | None = None
    status: str | None = None


@router.get("/projects", tags=["projects"])
def list_projects(actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    ids = member_project_ids(db, actor)
    rows = db.execute(select(Project).where(Project.id.in_(ids or ["-"])).order_by(Project.created_at)).scalars()
    return [serialize(p) for p in rows]


@router.post("/projects", status_code=201, tags=["projects"])
def create_project(body: ProjectIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    if db.execute(select(Project).where(Project.name == body.name)).scalar_one_or_none():
        raise ApiError(409, "conflict", "a project with this name exists")
    p = Project(name=body.name, description=body.description, tags=body.tags, owner_id=actor.id)
    db.add(p)
    db.flush()
    db.add(ProjectMember(project_id=p.id, user_id=actor.id, role="owner"))
    audit.record(db, actor, "project.created", "project", p.id, project_id=p.id, details=body.model_dump())
    return serialize(p)


@router.get("/projects/{project_id}", tags=["projects"])
def get_project(project_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    return serialize(project_for(db, actor, project_id))


@router.patch("/projects/{project_id}", tags=["projects"])
def patch_project(project_id: str, body: ProjectPatch, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    p = project_for(db, actor, project_id, "manage")
    before = serialize(p)
    for k, v in body.model_dump(exclude_none=True).items():
        setattr(p, k, v)
    audit.record(db, actor, "project.updated", "project", p.id, project_id=p.id, details=audit.diff(before, serialize(p)))
    return serialize(p)


@router.get("/projects/{project_id}/members", tags=["projects"])
def list_members(project_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    from ..models import User

    project_for(db, actor, project_id, "read")
    out = []
    for m in db.execute(select(ProjectMember).where(ProjectMember.project_id == project_id)).scalars():
        u = db.get(User, m.user_id)
        out.append({"user_id": m.user_id, "username": u.username if u else None, "display_name": u.display_name if u else None,
                    "role": "editor" if m.role == "engineer" else m.role, "source": m.source or "manual",
                    "global_role": (u.role or "user") if u else None, "added_at": m.created_at.isoformat()})
    return out


class MemberIn(BaseModel):
    username: str
    role: str = "editor"


def _check_role(role: str) -> None:
    from ..access import PROJECT_ROLES

    if role not in PROJECT_ROLES:
        raise ApiError(400, "invalid_role", f"role must be one of {list(PROJECT_ROLES)}")


def _owners_left(db: Session, project_id: str, excluding: str) -> int:
    return sum(1 for m in db.execute(select(ProjectMember).where(ProjectMember.project_id == project_id,
                                                                 ProjectMember.role == "owner")).scalars()
               if m.user_id != excluding)


@router.post("/projects/{project_id}/members", tags=["projects"])
def add_member(project_id: str, body: MemberIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    from ..models import User

    project_for(db, actor, project_id, "manage")
    _check_role(body.role)
    user = db.execute(select(User).where(User.username == body.username)).scalar_one_or_none()
    if user is None:
        raise not_found("user")
    m = db.get(ProjectMember, {"project_id": project_id, "user_id": user.id})
    if m is None:
        db.add(ProjectMember(project_id=project_id, user_id=user.id, role=body.role))
    else:
        m.role, m.source = body.role, None
    audit.record(db, actor, "project.member_added", "project", project_id, project_id=project_id,
                 details={"username": user.username, "role": body.role})
    return {"ok": True, "username": user.username, "role": body.role}


class RoleIn(BaseModel):
    role: str


@router.patch("/projects/{project_id}/members/{user_id}", tags=["projects"])
def change_member(project_id: str, user_id: str, body: RoleIn, actor=Depends(current_actor),
                  db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, project_id, "manage")
    _check_role(body.role)
    m = db.get(ProjectMember, {"project_id": project_id, "user_id": user_id})
    if m is None:
        raise not_found("member")
    if m.role == "owner" and body.role != "owner" and _owners_left(db, project_id, user_id) == 0:
        raise ApiError(409, "last_owner", "a project needs at least one owner")
    before = m.role
    m.role, m.source = body.role, None
    audit.record(db, actor, "project.member_role_changed", "project", project_id, project_id=project_id,
                 details={"user_id": user_id, "from": before, "to": body.role})
    return {"ok": True}


@router.delete("/projects/{project_id}/members/{user_id}", tags=["projects"])
def remove_member(project_id: str, user_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, project_id, "manage")
    m = db.get(ProjectMember, {"project_id": project_id, "user_id": user_id})
    if m is None:
        raise not_found("member")
    if m.role == "owner" and _owners_left(db, project_id, user_id) == 0:
        raise ApiError(409, "last_owner", "a project needs at least one owner")
    db.delete(m)
    audit.record(db, actor, "project.member_removed", "project", project_id, project_id=project_id,
                 details={"user_id": user_id})
    return {"ok": True}


# ------------------------------------------------------------------------------ secrets
class SecretIn(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,200}$")
    value: str
    project_id: str | None = None


@router.get("/secrets", tags=["secrets"])
def list_secrets(project_id: str | None = None, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    if project_id:
        project_for(db, actor, project_id)
    rows = db.execute(select(Secret).where(Secret.project_id == project_id)).scalars()
    return [{"name": s.name, "ref": f"secret://{s.name}", "project_id": s.project_id, "updated_at": s.updated_at.isoformat()}
            for s in rows]


@router.put("/secrets", tags=["secrets"])
def upsert_secret(body: SecretIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    if body.project_id:
        project_for(db, actor, body.project_id)
    else:
        require_admin(db, actor, "global secrets")
    ref = put_secret(db, body.name, body.value, body.project_id)
    audit.record(db, actor, "secret.upserted", "secret", body.name, project_id=body.project_id, details={"ref": ref})
    return {"ref": ref}


@router.delete("/secrets/{name}", tags=["secrets"])
def remove_secret(name: str, project_id: str | None = None, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    if project_id:
        project_for(db, actor, project_id)
    else:
        require_admin(db, actor, "global secrets")
    if not delete_secret(db, name, project_id):
        raise not_found("secret")
    audit.record(db, actor, "secret.deleted", "secret", name, project_id=project_id)
    return {"ok": True}


# ------------------------------------------------------------------------------ data sources
class DataSourceIn(BaseModel):
    project_id: str
    name: str
    connector_type: str
    config: dict[str, Any] = Field(default_factory=dict)
    secret_ref: str | None = None
    refresh: dict[str, Any] = Field(default_factory=dict)
    owner_ref: str | None = None


@router.get("/connectors", tags=["data"])
def connectors(actor=Depends(current_actor)):
    return {"connectors": [{"name": n, "incremental": c.supports_incremental, "doc": (c.__doc__ or "").strip()}
                           for n, c in CONNECTORS.items()],
            "file_formats": SUPPORTED_FORMATS}


@router.get("/data-sources", tags=["data"])
def list_sources(project_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, project_id)
    return [serialize(s) for s in db.execute(select(DataSource).where(DataSource.project_id == project_id)).scalars()]


@router.post("/data-sources", status_code=201, tags=["data"])
def create_source(body: DataSourceIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, body.project_id)
    if body.connector_type not in CONNECTORS:
        raise ApiError(400, "unknown_connector", f"available connectors: {sorted(CONNECTORS)}")
    if any(k.lower() in ("password", "secret", "token", "secret_access_key") for k in body.config):
        raise ApiError(400, "secret_in_config", "credentials must be stored as a secret and referenced via secret_ref")
    s = DataSource(**body.model_dump())
    db.add(s)
    db.flush()
    audit.record(db, actor, "data_source.created", "data_source", s.id, project_id=s.project_id,
                 details={"name": s.name, "connector": s.connector_type})
    return serialize(s)


@router.post("/data-sources/{source_id}/test", tags=["data"])
def test_source(source_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    s = fetch(db, DataSource, source_id, "data source")
    project_for(db, actor, s.project_id)
    conn = get_connector(s.connector_type, s.config, resolve_secret(db, s.secret_ref, s.project_id))
    res = conn.health_check()
    if res["healthy"]:
        try:
            res["schema"] = conn.discover_schema()
        except Exception as e:  # noqa: BLE001
            res["schema_error"] = str(e)
    return res


@router.post("/datasets/ingest", status_code=201, tags=["data"])
def ingest(body: dict[str, Any], actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    s = fetch(db, DataSource, body.get("source_id"), "data source")
    project_for(db, actor, s.project_id)
    ds = data_svc.ingest_source(db, s, actor, body.get("name"), body.get("target_column"))
    return serialize(ds)


# ------------------------------------------------------------------------------ samples & hub imports
@router.get("/samples", tags=["data"])
def list_samples(actor=Depends(current_actor)):
    """Built-in example datasets (work offline) used by the Getting Started guide."""
    from ..samples import catalog

    return catalog()


class SampleImportIn(BaseModel):
    project_id: str
    name: str | None = None


@router.post("/samples/{key}/import", status_code=201, tags=["data"])
def import_sample(key: str, body: SampleImportIn, actor=Depends(current_actor),
                  db: Session = Depends(get_db, scope="function")):
    from ..samples import SAMPLES

    project_for(db, actor, body.project_id)
    s = SAMPLES.get(key)
    if s is None:
        raise ApiError(404, "not_found", f"unknown sample '{key}'; available: {sorted(SAMPLES)}")
    df = s.loader()
    db.commit()
    ds = data_svc.snapshot(db, project_id=body.project_id, name=body.name or key, df=df, original_format="sample",
                           actor=actor, target_column=s.target, description=s.description,
                           lineage={"origin": "sample", "sample": key, "source": s.source})
    vr = data_svc.validate(db, ds, actor)
    return serialize(ds) | {"validation": serialize(vr), "validation_status": vr.status,
                            "recommended_template": s.recommended_template, "suggested_gate": s.suggested_gate,
                            "task_type": s.task_type}


class HubIn(BaseModel):
    project_id: str
    provider: str = Field(pattern="^(huggingface|kaggle)$")
    config: dict[str, Any] = Field(default_factory=dict, examples=[
        {"repo": "scikit-learn/iris"}, {"dataset": "uciml/iris", "username": "my-kaggle-user", "file": "Iris.csv"}])
    secret_ref: str | None = None
    token: str | None = Field(None, description="HF token / Kaggle key; stored encrypted as a project secret, never returned")


class HubImportIn(HubIn):
    name: str = Field(min_length=1, max_length=200)
    target_column: str | None = None


def _hub_connector(db: Session, actor, body: HubIn):
    from ..data.connectors import get_connector
    from ..data.hub import HubError

    project_for(db, actor, body.project_id)
    if body.token:
        body.secret_ref = put_secret(db, f"{body.provider}-token", body.token, body.project_id)
        audit.record(db, actor, "secret.upserted", "secret", f"{body.provider}-token", project_id=body.project_id,
                     details={"ref": body.secret_ref, "via": "dataset import"})
    secret = resolve_secret(db, body.secret_ref, body.project_id) if body.secret_ref else None
    return get_connector(body.provider, body.config, secret), HubError


@router.post("/datasets/import/browse", tags=["data"])
def hub_browse(body: HubIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    """List configs/splits (Hugging Face) or files (Kaggle) available for import."""
    conn, err = _hub_connector(db, actor, body)
    db.commit()
    try:
        return conn.browse() | {"secret_ref": body.secret_ref}
    except (err, ValueError) as e:
        raise ApiError(400, "import_failed", str(e)) from e
    except Exception as e:  # noqa: BLE001 - network/proxy errors surface with context
        raise ApiError(502, "provider_unreachable", f"could not reach {body.provider}: {e}") from e


@router.post("/datasets/import/preview", tags=["data"])
def hub_preview(body: HubIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    conn, err = _hub_connector(db, actor, body)
    db.commit()
    try:
        return conn.preview(20)
    except (err, ValueError) as e:
        raise ApiError(400, "import_failed", str(e)) from e
    except Exception as e:  # noqa: BLE001
        raise ApiError(502, "provider_unreachable", f"could not reach {body.provider}: {e}") from e


@router.post("/datasets/import", status_code=201, tags=["data"])
def hub_import(body: HubImportIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    """Import a Hugging Face or Kaggle dataset as a new immutable, validated dataset version.

    A data source is saved alongside, so the same import can be re-run or scheduled on the Automation page.
    """
    conn, err = _hub_connector(db, actor, body)
    src = DataSource(project_id=body.project_id, name=body.name, connector_type=body.provider, config=body.config,
                     secret_ref=body.secret_ref, owner_ref=body.provider)
    db.add(src)
    db.flush()
    audit.record(db, actor, "data_source.created", "data_source", src.id, project_id=src.project_id,
                 details={"name": src.name, "connector": src.connector_type, "config": body.config})
    db.commit()
    try:
        ds = data_svc.ingest_source(db, src, actor, body.name, body.target_column)
    except (err, ValueError) as e:
        raise ApiError(400, "import_failed", str(e)) from e
    except data_svc.DataError:
        raise
    except Exception as e:  # noqa: BLE001
        raise ApiError(502, "provider_unreachable", f"could not import from {body.provider}: {e}") from e
    ds.lineage = {**(ds.lineage or {}), "provider": body.provider,
                  "reference": body.config.get("repo") or body.config.get("dataset"),
                  "config": {k: v for k, v in body.config.items() if k in ("config", "split", "file", "revision", "version")}}
    vr = data_svc.validate(db, ds, actor)
    return serialize(ds) | {"validation": serialize(vr), "validation_status": vr.status, "source_id": src.id}


# ------------------------------------------------------------------------------ datasets
@router.post("/datasets/upload", status_code=201, tags=["data"])
async def upload(
    project_id: str = Form(...),
    name: str = Form(...),
    file: UploadFile = File(...),
    format: str | None = Form(None),
    target_column: str | None = Form(None),
    description: str | None = Form(None),
    options: str | None = Form(None, description="JSON reader options, e.g. {\"sep\": \";\"}"),
    run_validation: bool = Form(True, alias="validate"),
    actor=Depends(current_actor),
    db: Session = Depends(get_db, scope="function"),
):
    project_for(db, actor, project_id)
    db.commit()  # do not hold the database while the upload is parsed and profiled
    content = await file.read()
    ds = data_svc.ingest_upload(db, project_id=project_id, name=name, filename=file.filename or "upload",
                                content=content, actor=actor, fmt=format or None,
                                options=json.loads(options) if options else None,
                                target_column=target_column or None, description=description)
    out = serialize(ds)
    if run_validation:
        vr = data_svc.validate(db, ds, actor)
        out["validation"] = serialize(vr)
        out["validation_status"] = vr.status
    return out


@router.get("/datasets", tags=["data"])
def list_datasets(project_id: str, name: str | None = None, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, project_id)
    q = select(Dataset).where(Dataset.project_id == project_id)
    if name:
        q = q.where(Dataset.name == name)
    return [serialize(d, {"profile"}) for d in db.execute(q.order_by(Dataset.name, Dataset.version.desc())).scalars()]


def _dataset(db: Session, actor, dataset_id: str) -> Dataset:
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise not_found("dataset")
    project_for(db, actor, ds.project_id)
    return ds


@router.get("/datasets/{dataset_id}", tags=["data"])
def get_dataset(dataset_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    ds = _dataset(db, actor, dataset_id)
    out = serialize(ds)
    vr = data_svc.latest_validation(db, ds.id)
    out["latest_validation"] = serialize(vr) if vr else None
    out["lineage_children"] = [d.id for d in db.execute(select(Dataset).where(Dataset.project_id == ds.project_id)).scalars()
                               if ds.id in (d.lineage or {}).get("parents", [])]
    return out


@router.get("/datasets/{dataset_id}/preview", tags=["data"])
def dataset_preview(dataset_id: str, rows: int = Query(50, le=500), actor=Depends(current_actor),
                    db: Session = Depends(get_db, scope="function")):
    ds = _dataset(db, actor, dataset_id)
    return preview(data_svc.load_frame(ds), rows)


@router.patch("/datasets/{dataset_id}", tags=["data"])
def patch_dataset(dataset_id: str, body: dict[str, Any], actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    """Only descriptive metadata is mutable; the data snapshot itself is immutable."""
    ds = _dataset(db, actor, dataset_id)
    before = {"target_column": ds.target_column, "description": ds.description}
    if "target_column" in body:
        cols = [c["name"] for c in ds.schema_.get("columns", [])]
        if body["target_column"] and body["target_column"] not in cols:
            raise ApiError(400, "invalid_target", f"column not in dataset: {body['target_column']}")
        ds.target_column = body["target_column"]
    if "description" in body:
        ds.description = body["description"]
    audit.record(db, actor, "dataset.updated", "dataset", ds.id, project_id=ds.project_id,
                 details=audit.diff(before, {"target_column": ds.target_column, "description": ds.description}))
    return serialize(ds)


class ValidateIn(BaseModel):
    rules: list[dict[str, Any]] | None = None


@router.post("/datasets/{dataset_id}/validate", tags=["data"])
def validate_dataset(dataset_id: str, body: ValidateIn | None = None, actor=Depends(current_actor),
                     db: Session = Depends(get_db, scope="function")):
    ds = _dataset(db, actor, dataset_id)
    return serialize(data_svc.validate(db, ds, actor, body.rules if body else None))


@router.get("/datasets/{dataset_id}/validations", tags=["data"])
def list_validations(dataset_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    ds = _dataset(db, actor, dataset_id)
    return [serialize(v) for v in db.execute(select(ValidationRun).where(ValidationRun.dataset_id == ds.id)
                                             .order_by(ValidationRun.created_at.desc())).scalars()]


@router.get("/validation-rules", tags=["data"])
def validation_rules(actor=Depends(current_actor)):
    return [{"type": k, "description": d} for k, (_, d) in RULES.items()]


# ------------------------------------------------------------------------------ pipelines
class PipelineIn(BaseModel):
    project_id: str
    name: str
    definition: dict[str, Any]
    description: str | None = None


@router.get("/pipeline-ops", tags=["pipelines"])
def pipeline_ops(actor=Depends(current_actor)):
    return [{"op": k, "description": d} for k, (_, d) in OPS.items()]


@router.get("/pipelines", tags=["pipelines"])
def list_pipelines(project_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, project_id)
    return [serialize(p) for p in db.execute(select(Pipeline).where(Pipeline.project_id == project_id)
                                             .order_by(Pipeline.name, Pipeline.version.desc())).scalars()]


@router.post("/pipelines", status_code=201, tags=["pipelines"])
def create_pipeline(body: PipelineIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, body.project_id)
    return serialize(lifecycle.save_pipeline(db, actor, body.project_id, body.name, body.definition, body.description))


class PipelineRunIn(BaseModel):
    pipeline_id: str
    environment_id: str | None = None
    inputs: dict[str, str] | None = None


@router.post("/pipeline-runs", status_code=202, tags=["pipelines"])
def start_pipeline_run(body: PipelineRunIn, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    p = fetch(db, Pipeline, body.pipeline_id, "pipeline")
    project_for(db, actor, p.project_id)
    run = lifecycle.run_pipeline(db, actor, p, body.environment_id, body.inputs)
    return serialize(run) | {"status_url": f"/api/v1/pipeline-runs/{run.id}"}


@router.get("/pipeline-runs", tags=["pipelines"])
def list_pipeline_runs(project_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    project_for(db, actor, project_id)
    return [serialize(r) for r in db.execute(select(PipelineRun).where(PipelineRun.project_id == project_id)
                                             .order_by(PipelineRun.created_at.desc()).limit(100)).scalars()]


@router.get("/pipeline-runs/{run_id}", tags=["pipelines"])
def get_pipeline_run(run_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    from ..models import Job

    r = fetch(db, PipelineRun, run_id, "pipeline run")
    project_for(db, actor, r.project_id)
    job = db.get(Job, r.job_id) if r.job_id else None
    return serialize(r) | {"logs": job.logs if job else ""}
