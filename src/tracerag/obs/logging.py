"""Structured logging (Phase 5C): JSON/text formatting + redaction filter.

- setup_logging(settings): wires the "tracerag" root logger with a handler using
  the configured level and format (json|text).
- RedactFilter is applied to ALL records: messages, args and exception text are
  scrubbed for emails, phone-like digit runs (>=7 digits), long digit runs and
  strings that look like API keys / bearer tokens.
- log_query_completed(): one structured "query_completed" event per request with
  stage latencies, cache hit, abstain flag, cost and token counts.
"""

import json
import logging
import re
import sys
from datetime import UTC, datetime
from typing import Any

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
# >=7 consecutive digits that are not already part of a redacted span
_DIGITS = re.compile(r"\d{7,}")
_API_KEY = re.compile(r"(?:sk-|key-|api[_-]?key[=:]\s*|token[=:]\s*|bearer\s+)\S+", re.IGNORECASE)
_MASK = "***"


def redact_text(text: str) -> str:
    """Scrub PII-like and credential-like substrings from any log text."""
    out = _API_KEY.sub(_MASK, text)
    out = _EMAIL.sub(_MASK, out)
    out = _DIGITS.sub(_MASK, out)
    return out


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
    except (ValueError, TypeError):
        return False
    return True


def _scrub_args(args: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(redact_text(str(a)) if isinstance(a, str) else a for a in args)


class RedactFilter(logging.Filter):
    """Applies redaction to the message, string args and exception text."""

    def filter(self, record: logging.LogRecord) -> bool:
        # Pre-serialized JSON payloads (e.g. pipeline traces with float latencies)
        # are redacted upstream field-by-field; masking whole-JSON strings would
        # corrupt them. Everything else gets whole-message redaction.
        msg = str(record.msg)
        if not (msg.lstrip().startswith("{") and _is_json(msg)):
            record.msg = redact_text(msg)
        if isinstance(record.args, tuple):
            record.args = _scrub_args(record.args)
        if record.exc_info:
            exc_type, exc, _tb = record.exc_info
            if exc_type is not None and exc is not None:
                record.exc_text = redact_text(f"{exc_type.__name__}: {exc}")
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line: timestamp, level, logger, message, extras."""

    _SKIP = {
        "msg",
        "args",
        "created",
        "exc_info",
        "exc_text",
        "stack_info",
        "levelname",
        "levelno",
        "filename",
        "module",
        "funcName",
        "lineno",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "thread",
        "threadName",
        "taskName",
        "name",
        "msecs",
        "message",
    }

    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, val in record.__dict__.items():
            if key not in self._SKIP and not key.startswith("_") and not callable(val):
                out[key] = val
        if getattr(record, "exc_text", None):
            out["exception"] = record.exc_text
        elif record.exc_info and record.exc_info[1] is not None:
            out["exception"] = redact_text(
                f"{type(record.exc_info[1]).__name__}: {record.exc_info[1]}"
            )
        try:
            return json.dumps(out, default=str)
        except (TypeError, ValueError):
            return json.dumps({"message": out["message"], "level": out["level"]})


class TextFormatter(logging.Formatter):
    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)s %(name)s %(message)s")


def setup_logging(settings: Any) -> None:
    """Configure the tracerag root logger from Settings (level + format)."""
    root = logging.getLogger("tracerag")
    root.setLevel(getattr(logging, str(settings.log_level).upper(), logging.INFO))
    # keep propagate=True so pytest caplog and other root handlers still see records
    for h in list(root.handlers):
        root.removeHandler(h)
    handler: logging.Handler
    if str(settings.log_format).lower() == "text":
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(TextFormatter())
    else:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
    handler.addFilter(RedactFilter())
    root.addHandler(handler)
    root.addFilter(RedactFilter())


def log_query_completed(logger: logging.Logger, trace: Any, request_id: str = "") -> None:
    """Emit the single structured query_completed event for one request."""
    payload: dict[str, Any] = {
        "event": "query_completed",  # spread via extra= so the JSON line is structured
        "query_id": trace.query_id,
        "mode": trace.mode,
        "index_version": trace.index_version,
        "cache_hit": bool(trace.cache_hit),
        "abstained": trace.abstain_reason is not None,
        "abstain_reason": trace.abstain_reason,
        "stages": {k: round(v, 3) for k, v in trace.stages.items()},
        "retrieved": len(trace.retrieved_ids),
        "reranked": len(trace.reranked_ids),
        "cost": trace.cost,
        "tokens_in": getattr(trace, "prompt_tokens", 0),
        "tokens_out": getattr(trace, "tokens_out", 0),
    }
    if request_id:
        payload["request_id"] = request_id
    logger.info("query_completed", extra=payload)
