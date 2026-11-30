"""Minimal, dependency-free 5-field cron (minute hour day-of-month month day-of-week), evaluated in UTC.

Supports ``*``, ``*/n``, ``a``, ``a-b``, ``a-b/n`` and comma lists, plus the aliases
``@hourly``, ``@daily``, ``@weekly``, ``@monthly``. Day-of-week: 0-6 with 0 = Sunday (7 also = Sunday).
As in Vixie cron, when both day-of-month and day-of-week are restricted, either may match.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

ALIASES = {"@hourly": "0 * * * *", "@daily": "0 0 * * *", "@midnight": "0 0 * * *",
           "@weekly": "0 0 * * 0", "@monthly": "0 0 1 * *"}
RANGES = [(0, 59), (0, 23), (1, 31), (1, 12), (0, 7)]


class CronError(ValueError):
    pass


def _field(spec: str, lo: int, hi: int) -> set[int]:
    out: set[int] = set()
    for part in spec.split(","):
        step = 1
        if "/" in part:
            part, s = part.split("/", 1)
            if not s.isdigit() or int(s) < 1:
                raise CronError(f"invalid step '{s}'")
            step = int(s)
        if part in ("*", ""):
            a, b = lo, hi
        elif "-" in part:
            x, y = part.split("-", 1)
            if not (x.isdigit() and y.isdigit()):
                raise CronError(f"invalid range '{part}'")
            a, b = int(x), int(y)
        elif part.isdigit():
            a = b = int(part)
            if step > 1:
                b = hi
        else:
            raise CronError(f"invalid value '{part}'")
        if a < lo or b > hi or a > b:
            raise CronError(f"'{part}' outside {lo}-{hi}")
        out.update(range(a, b + 1, step))
    return out


class Cron:
    def __init__(self, expr: str):
        self.expr = expr.strip()
        fields = ALIASES.get(self.expr, self.expr).split()
        if len(fields) != 5:
            raise CronError("cron needs 5 fields: minute hour day-of-month month day-of-week")
        self.minute, self.hour, self.dom, self.month, dow = (_field(f, *r) for f, r in zip(fields, RANGES, strict=True))
        self.dow = {d % 7 for d in dow}
        self.dom_any, self.dow_any = fields[2] == "*", fields[4] == "*"

    def _day_ok(self, t: datetime) -> bool:
        dom_ok = t.day in self.dom
        dow_ok = ((t.weekday() + 1) % 7) in self.dow  # Python Monday=0 → cron Sunday=0
        if self.dom_any and self.dow_any:
            return True
        if self.dom_any:
            return dow_ok
        if self.dow_any:
            return dom_ok
        return dom_ok or dow_ok

    def next_after(self, after: datetime) -> datetime:
        t = (after.astimezone(timezone.utc) if after.tzinfo else after.replace(tzinfo=timezone.utc))
        t = t.replace(second=0, microsecond=0) + timedelta(minutes=1)
        for _ in range(366 * 24 * 60 * 5):  # bounded search (≤ 5 years of minutes, early-exits by day/hour)
            if t.month not in self.month:
                t = (t.replace(day=1, hour=0, minute=0) + timedelta(days=32)).replace(day=1)
                continue
            if not self._day_ok(t):
                t = t.replace(hour=0, minute=0) + timedelta(days=1)
                continue
            if t.hour not in self.hour:
                t = t.replace(minute=0) + timedelta(hours=1)
                continue
            if t.minute not in self.minute:
                t += timedelta(minutes=1)
                continue
            return t
        raise CronError(f"'{self.expr}' never fires")


def validate(expr: str) -> str:
    Cron(expr)
    return expr


def next_run(expr: str, after: datetime | None = None) -> datetime:
    return Cron(expr).next_after(after or datetime.now(timezone.utc))
