"""Authorisation: global roles, per-project roles and permissions.

Global roles
    admin   everything: users, identity providers, environments, global secrets/connections, every project
    user    what their project roles allow (default)

Project roles → permissions
    viewer    read
    approver  read, approve          (separation of duties: approves others' requests, changes nothing itself)
    editor    read, write            (data, pipelines, training, evaluation, deployments, knowledge bases…)
    owner     read, write, approve, manage (members, roles, approval policy)

API keys act with the permissions of the user who created them, limited to their project when they are scoped.
Endpoints default to ``read`` for GET/HEAD and ``write`` for everything else; sensitive operations ask for more.
"""

from __future__ import annotations

from contextvars import ContextVar

from sqlalchemy import select
from sqlalchemy.orm import Session

from .audit import Actor
from .models import Project, ProjectMember, User

PROJECT_ROLES = ("viewer", "approver", "editor", "owner")
ROLE_PERMISSIONS: dict[str, set[str]] = {
    "viewer": {"read"},
    "approver": {"read", "approve"},
    "editor": {"read", "write"},
    "engineer": {"read", "write"},  # legacy name for editor
    "owner": {"read", "write", "approve", "manage"},
}
NEED_WORDS = {"read": "view", "write": "make changes in", "approve": "approve requests in", "manage": "manage"}
request_method_var: ContextVar[str | None] = ContextVar("request_method", default=None)


def user_id_of(actor: Actor) -> str | None:
    return actor.id if actor.type in ("user", "api_key") else None


def is_admin(db: Session, actor: Actor) -> bool:
    if actor.type == "system":
        return True
    uid = user_id_of(actor)
    if not uid:
        return False
    u = db.get(User, uid)
    return bool(u and u.status == "active" and (u.role or "user") == "admin")


def project_role(db: Session, actor: Actor, project_id: str) -> str | None:
    if actor.type in ("system", "agent"):
        return "owner"
    if is_admin(db, actor):
        return "owner"
    uid = user_id_of(actor)
    if not uid:
        return None
    m = db.get(ProjectMember, {"project_id": project_id, "user_id": uid})
    if m is None:
        return None
    return "editor" if m.role == "engineer" else m.role


def permissions(role: str | None) -> set[str]:
    return set(ROLE_PERMISSIONS.get(role or "", set()))


def default_need() -> str:
    return "read" if (request_method_var.get() or "GET").upper() in ("GET", "HEAD", "OPTIONS") else "write"


def visible_project_ids(db: Session, actor: Actor) -> list[str]:
    restricted = getattr(actor, "api_key_project", None)
    if restricted:
        return [restricted]
    if actor.type in ("system", "agent") or is_admin(db, actor):
        return [p.id for p in db.execute(select(Project)).scalars()]
    uid = user_id_of(actor)
    return [m.project_id for m in db.execute(select(ProjectMember).where(ProjectMember.user_id == uid)).scalars()]


def approvers(db: Session, project_id: str) -> list[User]:
    ids = [m.user_id for m in db.execute(select(ProjectMember).where(ProjectMember.project_id == project_id)).scalars()
           if "approve" in permissions("editor" if m.role == "engineer" else m.role)]
    users = [db.get(User, i) for i in ids]
    users += list(db.execute(select(User).where(User.role == "admin", User.status == "active")).scalars())
    seen, out = set(), []
    for u in users:
        if u and u.id not in seen and u.status == "active":
            seen.add(u.id)
            out.append(u)
    return out
