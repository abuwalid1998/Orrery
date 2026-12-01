"""Approval requests (four-eyes) and project approval policies."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import audit
from ..db import get_db
from ..models import ApprovalRequest, Project
from ..services import approvals as svc
from .common import ApiError, current_actor, fetch, member_project_ids, project_for, serialize

router = APIRouter(tags=["approvals"])


def pending_response(apr: ApprovalRequest, what: str) -> JSONResponse:
    """202 returned instead of performing an action that needs a second person's approval."""
    return JSONResponse(status_code=202, content={
        "approval_required": True, "approval": serialize(apr),
        "message": f"{what} needs approval under this project's policy; request {apr.id} was sent to the approvers"})


def gate(db: Session, actor: audit.Actor, project: Project, *, needed: bool, kind: str, resource_type: str,
         resource_id: str | None, summary: str, payload: dict[str, Any], reason: str | None):
    if not needed:
        return None
    try:
        apr = svc.request(db, actor, project_id=project.id, kind=kind, resource_type=resource_type,
                          resource_id=resource_id, summary=summary, payload=payload, reason=reason)
    except svc.ApprovalError as e:
        raise ApiError(400, "approval_error", str(e)) from e
    return pending_response(apr, summary)


@router.get("/projects/{project_id}/approval-policy")
def get_policy(project_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    return svc.policy(project_for(db, actor, project_id, "read"))


@router.put("/projects/{project_id}/approval-policy")
def put_policy(project_id: str, body: dict[str, Any], actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    p = project_for(db, actor, project_id, "manage")
    try:
        new = svc.normalize_policy(body)
    except svc.ApprovalError as e:
        raise ApiError(400, "invalid_policy", str(e)) from e
    before = svc.policy(p)
    p.approval_policy = new
    audit.record(db, actor, "project.approval_policy_changed", "project", p.id, project_id=p.id,
                 details={"before": before, "after": new})
    return new


@router.get("/approvals")
def list_approvals(project_id: str | None = None, status: str | None = None, mine: bool = False, actor=Depends(current_actor),
                   db: Session = Depends(get_db, scope="function")):
    from ..access import permissions, project_role

    svc.expire_stale(db)
    ids = [project_id] if project_id else member_project_ids(db, actor)
    if project_id:
        project_for(db, actor, project_id, "read")
    q = select(ApprovalRequest).where(ApprovalRequest.project_id.in_(ids or ["-"]))
    if status:
        q = q.where(ApprovalRequest.status == status)
    if mine:
        q = q.where(ApprovalRequest.requested_by == actor.id)
    out = []
    for a in db.execute(q.order_by(ApprovalRequest.created_at.desc()).limit(300)).scalars():
        can = a.status == "pending" and a.requested_by != actor.id and "approve" in permissions(project_role(db, actor, a.project_id))
        out.append(serialize(a) | {"can_decide": can, "project_name": (db.get(Project, a.project_id).name)})
    return out


@router.get("/approvals/{approval_id}")
def get_approval(approval_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    from ..access import permissions, project_role

    a = fetch(db, ApprovalRequest, approval_id, "approval request")
    project_for(db, actor, a.project_id, "read")
    can = a.status == "pending" and a.requested_by != actor.id and "approve" in permissions(project_role(db, actor, a.project_id))
    return serialize(a) | {"can_decide": can}


class DecisionIn(BaseModel):
    note: str | None = None


def _decide(approval_id: str, approve: bool, body: DecisionIn | None, actor, db: Session):
    a = fetch(db, ApprovalRequest, approval_id, "approval request")
    project_for(db, actor, a.project_id, "approve")
    try:
        svc.decide(db, actor, a, approve, (body or DecisionIn()).note)
    except svc.ApprovalError as e:
        raise ApiError(409, "approval_error", str(e)) from e
    return serialize(a)


@router.post("/approvals/{approval_id}/approve")
def approve(approval_id: str, body: DecisionIn | None = None, actor=Depends(current_actor),
            db: Session = Depends(get_db, scope="function")):
    return _decide(approval_id, True, body, actor, db)


@router.post("/approvals/{approval_id}/reject")
def reject(approval_id: str, body: DecisionIn | None = None, actor=Depends(current_actor),
           db: Session = Depends(get_db, scope="function")):
    return _decide(approval_id, False, body, actor, db)


@router.post("/approvals/{approval_id}/cancel")
def cancel(approval_id: str, actor=Depends(current_actor), db: Session = Depends(get_db, scope="function")):
    a = fetch(db, ApprovalRequest, approval_id, "approval request")
    project_for(db, actor, a.project_id, "read")
    try:
        svc.cancel(db, actor, a)
    except svc.ApprovalError as e:
        raise ApiError(409, "approval_error", str(e)) from e
    return serialize(a)
