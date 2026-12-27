"""Who may use the service: everyone on this computer, or only callers with a key.

Without a key, the service is open. That is fine as long as only your own computer can
reach it. Online, it refuses to start without a key.
"""

import os
import secrets

from fastapi.security import APIKeyHeader

from src.utils.config import is_online

KEY_VARIABLE = "CICPP_API_KEY"
MIN_KEY_LENGTH = 32
# Hosting platforms check /health, and the other two only describe the service
OPEN_PATHS = frozenset({"/health", "/docs", "/openapi.json"})

# Only for the documentation, which then has a field for the key
key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
    description=f"The value of {KEY_VARIABLE}, if the service has one",
)


class AccessError(RuntimeError):
    """The service would not be protected."""


def load_access_key() -> str | None:
    """Return the key from the environment, or None if the service is open."""
    key = os.environ.get(KEY_VARIABLE, "").strip()
    if key and len(key) < MIN_KEY_LENGTH:
        raise AccessError(f"{KEY_VARIABLE} needs at least {MIN_KEY_LENGTH} characters")
    if not key and is_online():
        raise AccessError(f"An online service needs a key. Set {KEY_VARIABLE}")
    return key or None


def may_enter(path: str, given: str | None, key: str | None) -> bool:
    """Check a request. The comparison takes the same time for every wrong key."""
    if key is None or path in OPEN_PATHS:
        return True
    return given is not None and secrets.compare_digest(given.encode(), key.encode())
