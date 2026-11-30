"""Notifications (spec §3.11): in-platform inbox + pluggable channels (email, webhook, Slack, Teams).

Deliveries are recorded; failed deliveries are retried with backoff by the background loop.
"""

from __future__ import annotations

import json
import logging
import smtplib
import ssl
from email.message import EmailMessage
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import net
from ..config import get_settings
from ..models import Notification, NotificationChannel
from ..secrets_store import resolve_secret

log = logging.getLogger("orrery.notify")


def notify(db: Session, project_id: str | None, event: str, subject: str, body: str, *, severity: str = "info",
           link: str | None = None, channel_ids: list[str] | None = None) -> list[Notification]:
    out = [Notification(project_id=project_id, channel="in_app", event=event, severity=severity, subject=subject,
                        body=body, link=link, status="delivered")]
    q = select(NotificationChannel).where(NotificationChannel.enabled.is_(True))
    if channel_ids is not None:
        q = q.where(NotificationChannel.id.in_(channel_ids or ["-"]))
    else:  # default: channels subscribed to all events of this project (or global)
        q = q.where((NotificationChannel.project_id == project_id) | (NotificationChannel.project_id.is_(None)))
    for ch in db.execute(q).scalars():
        events = ch.config.get("events")
        if channel_ids is None and events and event not in events and "*" not in events:
            continue
        if channel_ids is None and severity == "info" and ch.config.get("min_severity") in ("warning", "critical"):
            continue
        out.append(Notification(project_id=project_id, channel=ch.type, channel_id=ch.id, event=event,
                                severity=severity, subject=subject, body=body, link=link, status="pending"))
    for n in out:
        db.add(n)
    db.flush()
    return out


def _deliver(db: Session, n: Notification) -> None:
    ch = db.get(NotificationChannel, n.channel_id) if n.channel_id else None
    if ch is None:
        raise RuntimeError("channel no longer exists")
    secret = resolve_secret(db, ch.secret_ref, ch.project_id) if ch.secret_ref else None
    url = secret if ch.type in ("slack", "teams") and secret else ch.config.get("url")
    title = f"[{n.severity.upper()}] {n.subject}"
    if ch.type == "email":
        s = get_settings()
        if not s.smtp_host:
            raise RuntimeError("SMTP is not configured (ORRERY_SMTP_HOST)")
        msg = EmailMessage()
        msg["Subject"] = title
        msg["From"] = s.smtp_from
        msg["To"] = ", ".join(ch.config.get("to", []))
        msg.set_content(f"{n.body}\n\n{n.link or ''}")
        with smtplib.SMTP(s.smtp_host, s.smtp_port, timeout=15) as smtp:
            if s.smtp_tls:
                smtp.starttls(context=ssl.create_default_context())
            if s.smtp_user:
                smtp.login(s.smtp_user, s.smtp_password or "")
            smtp.send_message(msg)
        return
    if not url:
        raise RuntimeError("channel has no URL")
    payload: dict[str, Any]
    if ch.type == "slack":
        payload = {"text": f"*{title}*\n{n.body}" + (f"\n<{n.link}|Open in Orrery>" if n.link else "")}
    elif ch.type == "teams":
        payload = {"@type": "MessageCard", "@context": "https://schema.org/extensions", "summary": n.subject,
                   "themeColor": {"critical": "D7263D", "warning": "F4A259"}.get(n.severity, "5B8CFF"),
                   "title": title, "text": n.body}
    else:
        payload = {"event": n.event, "severity": n.severity, "subject": n.subject, "body": n.body, "link": n.link,
                   "project_id": n.project_id, "notification_id": n.id, "created_at": n.created_at.isoformat()}
    headers = {"Content-Type": "application/json", "User-Agent": "orrery-notifier"}
    if ch.type == "webhook" and secret:
        headers["Authorization"] = f"Bearer {secret}"
    r = net.post(url, content=json.dumps(payload), headers=headers, timeout=10)
    r.raise_for_status()


def deliver_pending(db: Session, max_attempts: int = 5) -> int:
    sent = 0
    for n in db.execute(select(Notification).where(Notification.status.in_(["pending", "failed"]),
                                                   Notification.attempts < max_attempts).limit(50)).scalars():
        n.attempts += 1
        try:
            _deliver(db, n)
            n.status = "delivered"
            n.error = None
            sent += 1
        except Exception as e:  # noqa: BLE001
            n.status = "failed"
            n.error = str(e)[:500]
            log.warning("notification %s via %s failed (attempt %s): %s", n.id, n.channel, n.attempts, e)
    return sent
