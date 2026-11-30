"""Authentication primitives: Argon2id password hashing, opaque session tokens, API keys."""

from __future__ import annotations

import hashlib
import secrets
import threading
import time
from collections import defaultdict, deque

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

_hasher = PasswordHasher()  # Argon2id with library-recommended parameters

API_KEY_PREFIX = "ork_"
AGENT_TOKEN_PREFIX = "ora_"
ENROLL_TOKEN_PREFIX = "ore_"


def hash_password(password: str) -> str:
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters")
    return _hasher.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def token_digest(token: str) -> str:
    """Tokens are high-entropy, so a fast SHA-256 lookup digest is appropriate."""
    return hashlib.sha256(token.encode()).hexdigest()


def new_token(prefix: str = "") -> str:
    return prefix + secrets.token_urlsafe(32)


def new_api_key() -> tuple[str, str, str]:
    """Return (plaintext_key, display_prefix, digest). Plaintext is shown exactly once."""
    key = new_token(API_KEY_PREFIX)
    return key, key[:10], token_digest(key)


class LoginThrottle:
    """In-process sliding-window brute-force throttle (per username + IP)."""

    def __init__(self, max_attempts: int = 10, window_s: int = 300):
        self.max_attempts = max_attempts
        self.window_s = window_s
        self._failures: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, key: str) -> deque[float]:
        q = self._failures[key]
        now = time.monotonic()
        while q and now - q[0] > self.window_s:
            q.popleft()
        return q

    def blocked(self, key: str) -> bool:
        with self._lock:
            return len(self._prune(key)) >= self.max_attempts

    def fail(self, key: str) -> None:
        with self._lock:
            self._prune(key).append(time.monotonic())

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)
