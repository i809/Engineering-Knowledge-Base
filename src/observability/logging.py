"""Request IDs and JSON log formatting with the same secret redaction as traces."""

import json
import logging
import sys
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Optional

from src.services.langfuse.client import scrub

REQUEST_ID_HEADER = "X-Request-ID"
request_id_var: ContextVar[Optional[str]] = ContextVar("request_id", default=None)


def get_request_id() -> Optional[str]:
    return request_id_var.get()


class RequestIdFilter(logging.Filter):
    """Attach the current request ID to every record handled by this handler."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = request_id_var.get()
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per log line; message and exception are scrubbed."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(
                record.created, timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        request_id = getattr(record, "request_id", None) or request_id_var.get()
        if request_id:
            payload["request_id"] = request_id
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)
        cleaned = scrub(payload)
        return json.dumps(cleaned, ensure_ascii=False, default=str)


def configure_logging(level: int = logging.INFO) -> None:
    """Install one idempotent JSON handler on the root and uvicorn loggers."""
    root = logging.getLogger()
    handler = next(
        (
            existing
            for existing in root.handlers
            if getattr(existing, "_rag_json_handler", False)
        ),
        None,
    )
    if handler is None:
        handler = logging.StreamHandler(sys.stdout)
        handler._rag_json_handler = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    handler.setFormatter(JsonFormatter())
    handler.filters = [RequestIdFilter()]
    root.setLevel(level)

    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uvicorn_logger = logging.getLogger(name)
        if handler not in uvicorn_logger.handlers:
            uvicorn_logger.handlers = [handler]
        uvicorn_logger.propagate = False
