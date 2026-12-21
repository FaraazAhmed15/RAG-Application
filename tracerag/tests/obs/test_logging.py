"""Phase 5C tests: structured logging (JSON, redaction on messages and exceptions)."""

import json
import logging

import pytest

from tracerag.config import Settings
from tracerag.obs.logging import (
    JsonFormatter,
    RedactFilter,
    log_query_completed,
    redact_text,
    setup_logging,
)


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(self.format(record))


def _logger(tmp) -> tuple[logging.Logger, _ListHandler]:
    lg = logging.getLogger("tracerag.test-obs")
    lg.handlers = []
    lg.propagate = False
    h = _ListHandler()
    h.setFormatter(JsonFormatter())
    h.addFilter(RedactFilter())
    lg.addHandler(h)
    lg.setLevel(logging.DEBUG)
    return lg, h


def test_json_line_has_core_fields(tmp):
    lg, h = _logger(tmp)
    lg.info("hello %s", "world", extra={"request_id": "abc123", "query_id": "q9"})
    rec = json.loads(h.records[0])
    assert rec["level"] == "INFO"
    assert rec["logger"] == "tracerag.test-obs"
    assert rec["message"] == "hello world"
    assert rec["request_id"] == "abc123"
    assert rec["query_id"] == "q9"
    assert "timestamp" in rec


def test_redacts_email_phone_digits_and_keys(tmp):
    assert "alice@corp.com" not in redact_text("mail alice@corp.com now")
    assert "01234567891" not in redact_text("call 01234567891")
    assert "sk-9f8a7b6c5d4e3f2a1b0c" not in redact_text("key sk-9f8a7b6c5d4e3f2a1b0c")
    assert "Bearer" not in redact_text("Bearer abc.def.ghi") or "***" in redact_text(
        "Bearer abc.def.ghi"
    )


def test_redaction_filter_applies_to_exception_text(tmp):
    lg, h = _logger(tmp)
    try:
        raise RuntimeError("token=sk-9f8a7b6c5d4e3f2a1b0c mail bob@corp.com")
    except RuntimeError:
        lg.exception("request failed for user alice@corp.com")
    rec = json.loads(h.records[0])
    whole = json.dumps(rec)
    assert "sk-9f8a7b6c5d4e3f2a1b0c" not in whole
    assert "bob@corp.com" not in whole
    assert "alice@corp.com" not in whole


def test_long_digit_runs_redacted_but_small_numbers_kept(tmp):
    assert "9876543210" not in redact_text("id 9876543210")
    assert redact_text("page 3 of 12") == "page 3 of 12"


def test_query_completed_log_line(tmp):
    lg, h = _logger(tmp)
    from tracerag.types import Trace

    t = Trace(
        query_id="qid1",
        stages={"embed": 1.0, "vector": 2.0, "bm25": 3.0, "fuse": 0.5, "rerank": 4.0, "llm": 5.0},
        retrieved_ids=["c1"],
        reranked_ids=["c1"],
        answer="ans",
        citations=["c1"],
        cost=0.001,
        tokens_out=7,
        prompt_tokens=20,
        cache_hit=False,
        index_version="v1",
    )
    log_query_completed(lg, t, request_id="rid1")
    rec = json.loads(h.records[0])
    assert rec["event"] == "query_completed"
    assert rec["query_id"] == "qid1"
    assert rec["cache_hit"] is False
    assert rec["abstained"] is False
    assert rec["abstain_reason"] is None
    assert rec["cost"] == 0.001
    assert rec["tokens_out"] == 7
    assert rec["stages"]["llm"] == 5.0


def test_setup_logging_text_format(tmp):
    lg, h = _logger(tmp)
    lg.handlers = []
    from tracerag.obs.logging import TextFormatter

    h.setFormatter(TextFormatter())
    lg.addHandler(h)
    lg.info("plain")
    rec = h.records[0]
    with pytest.raises(json.JSONDecodeError):
        json.loads(rec)


def test_setup_logging_wires_root_logger_from_settings():
    settings = Settings(use_fakes=True, log_format="json", log_level="WARNING")
    setup_logging(settings)
    root = logging.getLogger("tracerag")
    assert root.level == logging.WARNING
    assert any(isinstance(f, RedactFilter) for f in root.filters)
