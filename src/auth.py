"""API keys: one reader key and one admin key, compared in constant time.

Reader: search, read, list sources, ask. Admin: also add and disable sources.
Health is always open so probes work. With both keys empty the API is open
(local development); set them before the API is exposed.
"""

import logging
import secrets
from typing import Annotated, Optional

from fastapi import Header, HTTPException
from src.config import Settings
from src.dependencies import SettingsDep

logger = logging.getLogger(__name__)

API_KEY_HEADER = "X-API-Key"


def _configured(settings: Settings) -> bool:
    return bool(settings.auth.reader_key or settings.auth.admin_key)


def _matches(given: Optional[str], expected: str) -> bool:
    return (
        bool(given)
        and bool(expected)
        and secrets.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))
    )


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=401, detail=detail, headers={"WWW-Authenticate": API_KEY_HEADER}
    )


def require_reader(
    settings: SettingsDep,
    x_api_key: Annotated[Optional[str], Header(alias=API_KEY_HEADER)] = None,
) -> str:
    """Allow the reader key, the admin key, or anyone when no keys are configured."""
    if not _configured(settings):
        return "open"
    if _matches(x_api_key, settings.auth.admin_key):
        return "admin"
    if _matches(x_api_key, settings.auth.reader_key):
        return "reader"
    raise _unauthorized("Missing or invalid API key")


def require_admin(
    settings: SettingsDep,
    x_api_key: Annotated[Optional[str], Header(alias=API_KEY_HEADER)] = None,
) -> str:
    """Only the admin key may change sources; a reader key is refused with 403."""
    if not _configured(settings):
        return "open"
    if _matches(x_api_key, settings.auth.admin_key):
        return "admin"
    if _matches(x_api_key, settings.auth.reader_key):
        raise HTTPException(status_code=403, detail="Admin key required")
    raise _unauthorized("Missing or invalid API key")
