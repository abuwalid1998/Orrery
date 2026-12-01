"""Four-eyes approvals for sensitive actions.

A project's approval policy decides which actions need a second person:

    production_promotion   moving a model version to the ``production`` stage
    quality_gate_override  deploying a version that has not passed its quality gates (skip_quality_gates)
    knowledge_override     activating a knowledge-base version that failed validation
    protected_environments deploying to or updating deployments on these environments (ids)

When a policy applies, the request is stored instead of executed. A member with the ``approve`` permission who is
*not* the requester approves or rejects it; on approval the original action runs on behalf of the requester and both
names are recorded in the audit trail. Pending requests expire after ``ORRERY_APPROVAL_TTL_DAYS``.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import audit
from ..config import get_settings
from ..models import ApprovalRequest, Project, utcnow
from .notify import notify

DEFAULT_POLICY: dict[str, Any] = {"production_promotion": False, "quality_gate_override": False,
                                  "knowledge_override": False, "protected_environments": []}
EXECUTORS: dict[str, Callable[[Session, ApprovalRequest, audit.Actor], dict[str, Any]]] = {}


class ApprovalError(Exception):
    pass


def executor(kind: str):
    def deco(fn):
        EXECUTORS[kind] = fn
        return fn
    return deco


def policy(project: Project) -> dict[str, Any]:
    return {**DEFAULT_POLICY, **(project.approval_policy or {})}


def normalize_policy(p: dict[str, Any]) -> dict[str, Any]:
    out = {**DEFAULT_POLICY}
    for k in ("production_promotion", "quality_gate_override", "knowledge_override"):
        if k in p:
            out[k] = bool(p[k])
    envs = p.get("protected_environments", out["protected_environments"])
    if not isinstance(envs, list) or not all(isinstance(e, str) for e in envs):
        raise ApprovalError("protected_environments must be a list of environment ids")
    out["protected_environments"] = envs
    return out


def _requester(apr: ApprovalRequest) -> audit.Actor:
    return audit.Actor(id=apr.requested_by, name=apr.requested_by_name, type="user")


def expire_stale(db: Session) -> None:
    now = utcnow()
    for a in db.execute(select(ApprovalRequest).where(ApprovalRequest.status == "pending")).scalars():
        exp = a.expires_at if a.expires_at is None or a.expires_at.tzinfo else a.expires_at.replace(tzinfo=now.tzinfo)
        if exp and exp < now:
            a.status, a.decided_at = "expired", now


def request(db: Session, actor: audit.Actor, *, project_id: str, kind: str, resource_type: str, resource_id: str | None,
            summary: str, payload: dict[str, Any], reason: str | None) -> ApprovalRequest:
    if kind not in EXECUTORS:
        raise ApprovalError(f"unknown approval kind '{kind}'")
    dup = db.execute(select(ApprovalRequest).where(ApprovalRequest.project_id == project_id, ApprovalRequest.kind == kind,
                                                   ApprovalRequest.resource_id == resource_id,
                                                   ApprovalRequest.status == "pending")).scalars().first()
    if dup is not None and dup.payload == payload:
        return dup
    apr = ApprovalRequest(project_id=project_id, kind=kind, resource_type=resource_type, resource_id=resource_id,
                          summary=summary, payload=payload, reason=reason, requested_by=actor.id,
                          requested_by_name=actor.name,
                          expires_at=utcnow() + timedelta(days=get_settings().approval_ttl_days))
    db.add(apr)
    db.flush()
    audit.record(db, actor, "approval.requested", "approval", apr.id, project_id=project_id, reason=reason,
                 details={"kind": kind, "resource": f"{resource_type}:{resource_id}", "summary": summary})
    notify(db, project_id, "approval.requested", f"Approval needed: {summary}",
           f"{actor.name} asks for approval{': ' + reason if reason else ''}. Approvers and owners can approve or "
           "reject it in Approvals.", severity="warning", link=f"/approvals/{apr.id}")
    return apr


def decide(db: Session, actor: audit.Actor, apr: ApprovalRequest, approve: bool, note: str | None = None) -> ApprovalRequest:
    expire_stale(db)
    if apr.status != "pending":
        raise ApprovalError(f"this request is already {apr.status}")
    if actor.id and actor.id == apr.requested_by:
        raise ApprovalError("four-eyes rule: you cannot approve or reject your own request")
    apr.decided_by, apr.decided_by_name, apr.decision_note, apr.decided_at = actor.id, actor.name, note, utcnow()
    if not approve:
        apr.status = "rejected"
        audit.record(db, actor, "approval.rejected", "approval", apr.id, project_id=apr.project_id, reason=note,
                     details={"kind": apr.kind, "summary": apr.summary, "requested_by": apr.requested_by_name})
        notify(db, apr.project_id, "approval.rejected", f"Rejected: {apr.summary}",
               f"{actor.name} rejected the request{': ' + note if note else ''}.", link=f"/approvals/{apr.id}")
        return apr
    audit.record(db, actor, "approval.approved", "approval", apr.id, project_id=apr.project_id, reason=note,
                 details={"kind": apr.kind, "summary": apr.summary, "requested_by": apr.requested_by_name})
    try:
        with db.begin_nested():
            apr.result = EXECUTORS[apr.kind](db, apr, actor) or {}
        apr.status = "approved"
        notify(db, apr.project_id, "approval.approved", f"Approved and applied: {apr.summary}",
               f"Approved by {actor.name}; requested by {apr.requested_by_name}.", link=f"/approvals/{apr.id}")
    except Exception as e:  # noqa: BLE001 - the approval stands; the action itself failed (e.g. state changed)
        apr.status, apr.error = "failed", f"{type(e).__name__}: {e}"
        audit.record(db, actor, "approval.execution_failed", "approval", apr.id, project_id=apr.project_id,
                     result="failure", details={"error": apr.error})
    return apr


def cancel(db: Session, actor: audit.Actor, apr: ApprovalRequest) -> ApprovalRequest:
    if apr.status != "pending":
        raise ApprovalError(f"this request is already {apr.status}")
    if actor.id != apr.requested_by:
        raise ApprovalError("only the requester can cancel a request")
    apr.status, apr.decided_at = "cancelled", utcnow()
    audit.record(db, actor, "approval.cancelled", "approval", apr.id, project_id=apr.project_id)
    return apr


def approved_by(apr: ApprovalRequest) -> str:
    return f"approved by {apr.decided_by_name} (request {apr.id})"


# ------------------------------------------------------------------------------------------ executors


@executor("model_stage")
def _exec_stage(db: Session, apr: ApprovalRequest, approver: audit.Actor) -> dict[str, Any]:
    from ..models import ModelVersion
    from . import lifecycle

    p = apr.payload
    mv = db.get(ModelVersion, p["model_version_id"])
    if mv is None:
        raise ApprovalError("the model version no longer exists")
    lifecycle.transition(db, _requester(apr), mv, p["stage"], f"{p.get('reason') or ''} — {approved_by(apr)}".strip(" —"))
    return {"model_version_id": mv.id, "stage": mv.stage}


@executor("deployment_create")
def _exec_deploy(db: Session, apr: ApprovalRequest, approver: audit.Actor) -> dict[str, Any]:
    from ..models import Environment, ModelVersion
    from . import deployments

    p = apr.payload
    mv = db.get(ModelVersion, p["model_version_id"])
    env = db.get(Environment, p["environment_id"])
    if mv is None or env is None:
        raise ApprovalError("the model version or environment no longer exists")
    d = deployments.create(db, _requester(apr), project_id=apr.project_id, name=p["name"], mv=mv, environment=env,
                           replicas=p.get("replicas", 1), resources=p.get("resources"), autoscaling=p.get("autoscaling"),
                           serving=p.get("serving"), adapter=p.get("adapter", "process"),
                           auth_required=p.get("auth_required", True), skip_quality_gates=p.get("skip_quality_gates", False),
                           reason=f"{p.get('reason') or ''} — {approved_by(apr)}".strip(" —"))
    return {"deployment_id": d.id, "name": d.name}


@executor("deployment_update")
def _exec_update(db: Session, apr: ApprovalRequest, approver: audit.Actor) -> dict[str, Any]:
    from ..models import Deployment, ModelVersion
    from . import deployments

    p = apr.payload
    d = db.get(Deployment, p["deployment_id"])
    mv = db.get(ModelVersion, p["model_version_id"])
    if d is None or mv is None:
        raise ApprovalError("the deployment or model version no longer exists")
    rev = deployments.update(db, _requester(apr), d, mv, strategy=p.get("strategy", "rolling"),
                             canary_weight=p.get("canary_weight", 10), skip_quality_gates=p.get("skip_quality_gates", False),
                             reason=f"{p.get('reason') or ''} — {approved_by(apr)}".strip(" —"), analysis=p.get("analysis"))
    return {"deployment_id": d.id, "revision": rev.revision}


@executor("kb_activate")
def _exec_kb(db: Session, apr: ApprovalRequest, approver: audit.Actor) -> dict[str, Any]:
    from ..models import KnowledgeBase
    from . import knowledge

    p = apr.payload
    kb = db.get(KnowledgeBase, p["kb_id"])
    if kb is None:
        raise ApprovalError("the knowledge base no longer exists")
    knowledge.activate(db, _requester(apr), kb, int(p["version"]),
                       f"{p.get('override_reason') or ''} — {approved_by(apr)}".strip(" —"))
    return {"kb_id": kb.id, "active_version": kb.active_version}
