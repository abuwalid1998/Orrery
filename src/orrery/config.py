"""Runtime configuration.

Every setting can be supplied as an environment variable prefixed with ``ORRERY_``
(e.g. ``ORRERY_DATABASE_URL``). Defaults are chosen so that ``orrery up`` works on a
laptop with zero configuration (SQLite + local filesystem + embedded agent), while the
same binary scales to PostgreSQL + S3/MinIO + remote agents in an enterprise install.
"""

from __future__ import annotations

import os
import secrets
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_home() -> Path:
    return Path(os.environ.get("ORRERY_HOME", Path.home() / ".orrery")).expanduser()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ORRERY_", env_file=".env", extra="ignore")

    home: Path = Field(default_factory=_default_home)
    mode: Literal["all", "api", "gateway"] = "all"
    host: str = "127.0.0.1"
    port: int = 8600
    public_url: str = ""

    database_url: str = ""
    artifact_store: str = ""  # file:///path or s3://bucket/prefix
    s3_endpoint_url: str | None = None
    s3_region: str | None = None

    secret_key: str = ""
    vault_addr: str | None = None
    vault_token: str | None = None
    vault_mount: str = "secret"

    session_ttl_minutes: int = 12 * 60
    cookie_secure: bool = False
    login_max_attempts: int = 10
    # Password sign-in: enabled | admins_only (break-glass for administrators when SSO is the norm) | disabled
    local_login: str = "enabled"
    approval_ttl_days: int = 14

    embedded_agent: bool = True
    agent_heartbeat_timeout_s: int = 45
    job_lease_s: int = 120

    # telemetry & privacy
    capture_payloads: bool = True
    payload_sample_rate: float = 1.0
    mask_fields: list[str] = Field(default_factory=lambda: ["ssn", "password", "email", "phone", "card_number"])
    telemetry_retention_days: int = 30

    # background loops
    monitor_interval_s: float = 15.0
    autoscale_interval_s: float = 20.0

    # notifications
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_user: str | None = None
    smtp_password: str | None = None
    smtp_from: str = "orrery@localhost"
    smtp_tls: bool = True

    # validation policy
    allow_warning_override: bool = True

    def resolved(self) -> Settings:
        self.home = self.home.expanduser().resolve()
        self.home.mkdir(parents=True, exist_ok=True)
        if not self.database_url:
            self.database_url = f"sqlite:///{self.home / 'orrery.db'}"
        if not self.artifact_store:
            self.artifact_store = (self.home / "artifacts").as_uri()
        if not self.public_url:
            host = "localhost" if self.host in ("0.0.0.0", "127.0.0.1") else self.host
            self.public_url = f"http://{host}:{self.port}"
        if not self.secret_key:
            key_file = self.home / "secret.key"
            if key_file.exists():
                self.secret_key = key_file.read_text().strip()
            else:
                self.secret_key = secrets.token_urlsafe(48)
                key_file.write_text(self.secret_key)
                try:
                    key_file.chmod(0o600)
                except OSError:
                    pass
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings().resolved()


def reset_settings() -> None:
    get_settings.cache_clear()
