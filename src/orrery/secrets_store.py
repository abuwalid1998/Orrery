"""Secret management (spec §12.3).

Secrets are referenced everywhere by ``secret://<name>`` and resolved only at the
moment of use. Two backends are provided:

* ``EncryptedDbSecrets`` — Fernet (AES-128-CBC + HMAC-SHA256) encrypted rows, keyed
  from ``ORRERY_SECRET_KEY``. Default; works on localhost with no extra services.
* ``VaultSecrets`` — HashiCorp Vault KV v2, enabled when ``ORRERY_VAULT_ADDR`` is set.

Secret values are never returned by the API, logged, or written to audit events.
"""

from __future__ import annotations

import base64
import hashlib

from cryptography.fernet import Fernet
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import net
from .config import get_settings
from .models import Secret, utcnow

REF_PREFIX = "secret://"


def _fernet() -> Fernet:
    raw = hashlib.sha256(("orrery-secrets:" + get_settings().secret_key).encode()).digest()
    return Fernet(base64.urlsafe_b64encode(raw))


def _vault_path(project_id: str | None, name: str) -> str:
    return f"orrery/{project_id or 'global'}/{name}"


def put_secret(db: Session, name: str, value: str, project_id: str | None = None) -> str:
    s = get_settings()
    if s.vault_addr:
        r = net.post(
            f"{s.vault_addr}/v1/{s.vault_mount}/data/{_vault_path(project_id, name)}",
            headers={"X-Vault-Token": s.vault_token or ""},
            json={"data": {"value": value}},
            timeout=10,
        )
        r.raise_for_status()
        ciphertext = "vault"
    else:
        ciphertext = _fernet().encrypt(value.encode()).decode()
    row = db.execute(select(Secret).where(Secret.project_id == project_id, Secret.name == name)).scalar_one_or_none()
    if row is None:
        row = Secret(project_id=project_id, name=name, ciphertext=ciphertext)
        db.add(row)
    else:
        row.ciphertext = ciphertext
        row.updated_at = utcnow()
    db.flush()
    return REF_PREFIX + name


def resolve_secret(db: Session, ref: str | None, project_id: str | None = None) -> str | None:
    if not ref:
        return None
    if not ref.startswith(REF_PREFIX):
        raise ValueError("secret references must use the secret:// scheme")
    name = ref[len(REF_PREFIX) :]
    row = db.execute(
        select(Secret).where(Secret.name == name, (Secret.project_id == project_id) | (Secret.project_id.is_(None)))
    ).scalars().first()
    if row is None:
        raise KeyError(f"secret not found: {name}")
    s = get_settings()
    if row.ciphertext == "vault":
        r = net.get(
            f"{s.vault_addr}/v1/{s.vault_mount}/data/{_vault_path(row.project_id, name)}",
            headers={"X-Vault-Token": s.vault_token or ""},
            timeout=10,
        )
        r.raise_for_status()
        return r.json()["data"]["data"]["value"]
    return _fernet().decrypt(row.ciphertext.encode()).decode()


def delete_secret(db: Session, name: str, project_id: str | None = None) -> bool:
    row = db.execute(select(Secret).where(Secret.project_id == project_id, Secret.name == name)).scalar_one_or_none()
    if row is None:
        return False
    db.delete(row)
    return True
