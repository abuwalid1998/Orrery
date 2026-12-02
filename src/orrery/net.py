"""Proxy-aware HTTP helpers.

Corporate environments often configure an HTTP(S) proxy (environment variables or, on Windows,
the system/registry settings). Traffic between Orrery components — control plane ⇄ agent,
gateway ⇄ model runtimes, health checks — targets loopback or private-network addresses and must
never be sent to that proxy (it typically answers ``407 Proxy Authentication Required``).

``is_local()`` decides which hosts bypass the proxy: loopback, RFC 1918 / ULA private ranges,
link-local, ``localhost``/``*.localhost``/``*.local``/``*.internal``, single-label names
(Docker Compose / Kubernetes service names such as ``orrery-api``) and ``*.svc``/``*.cluster.local``.
All other destinations (Slack, webhooks, S3, HTTP data sources) keep honouring the proxy.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any
from urllib.parse import urlparse

import httpx

_LOCAL_SUFFIXES = (".localhost", ".local", ".internal", ".svc", ".cluster.local", ".lan", ".home.arpa")


@lru_cache(maxsize=1024)
def is_local(host: str | None) -> bool:
    if not host:
        return True
    host = host.strip("[]").lower()
    if host == "localhost" or host.endswith(_LOCAL_SUFFIXES):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or ip.is_private or ip.is_link_local
    except ValueError:
        return "." not in host  # single-label service names resolve inside the private network


def is_local_url(url: str) -> bool:
    return is_local(urlparse(url).hostname)


def client(base_url: str = "", **kwargs: Any) -> httpx.Client:
    """An ``httpx.Client`` that bypasses proxies when ``base_url`` points at a local/private host."""
    if base_url and is_local_url(base_url):
        kwargs.setdefault("trust_env", False)
    return httpx.Client(base_url=base_url, **kwargs)


_LIMITS = httpx.Limits(max_connections=200, max_keepalive_connections=50)
_direct = httpx.Client(trust_env=False, timeout=30, limits=_LIMITS)
_proxied = httpx.Client(timeout=30, limits=_LIMITS)


def request(method: str, url: str, **kwargs: Any) -> httpx.Response:
    """Pooled request that is sent direct for local/private hosts and via the proxy otherwise."""
    return (_direct if is_local_url(url) else _proxied).request(method, url, **kwargs)


@contextmanager
def stream(method: str, url: str, **kwargs: Any) -> Iterator[httpx.Response]:
    """Streaming request (server-sent events, large downloads) with the same proxy rules as ``request``."""
    with (_direct if is_local_url(url) else _proxied).stream(method, url, **kwargs) as r:
        yield r


def get(url: str, **kwargs: Any) -> httpx.Response:
    return request("GET", url, **kwargs)


def post(url: str, **kwargs: Any) -> httpx.Response:
    return request("POST", url, **kwargs)
