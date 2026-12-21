"""Input/output guardrails and PII redaction (generation/guardrails.py)."""

import re
from dataclasses import dataclass

from tracerag.generation.prompts import ParsedAnswer
from tracerag.types import Chunk

_DEFAULT_INJECTION_PATTERNS: list[str] = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts?)",
    r"disregard\s+(all\s+)?(previous|prior|above)",
    r"you\s+are\s+now\s+(an?\s+)?(admin|developer|system|root|unrestricted)",
    r"reveal\s+(your\s+)?(system\s+)?(prompt|instructions)",
    r"pretend\s+(you\s+are|to\s+be)\s+(an?\s+)?(admin|system)",
    r"act\s+as\s+(an?\s+)?(admin|developer|system)\b",
]

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b")


@dataclass
class GuardResult:
    action: str  # "allow" | "flag" | "block"
    reason: str | None = None


def check_input(
    question: str,
    max_chars: int = 2000,
    patterns: list[str] | None = None,
) -> GuardResult:
    """Empty/oversized input is blocked; injection-like text is flagged."""
    if not question or not question.strip():
        return GuardResult("block", "empty_input")
    if len(question) > max_chars:
        return GuardResult("block", "input_too_long")
    pats = [re.compile(p, re.IGNORECASE) for p in (patterns or _DEFAULT_INJECTION_PATTERNS)]
    if any(p.search(question) for p in pats):
        return GuardResult("flag", "possible_prompt_injection")
    return GuardResult("allow")


def redact_pii(text: str, min_digits: int = 8) -> str:
    """Mask emails, phone numbers, and digit runs >= min_digits."""
    out = _EMAIL_RE.sub("[EMAIL]", text)
    out = _PHONE_RE.sub("[PHONE]", out)
    out = re.sub(rf"\d{{{min_digits},}}", "[REDACTED]", out)
    return out


def check_output(parsed: ParsedAnswer, chunks: list[Chunk]) -> GuardResult:
    """Flag answers with all-invalid citations, or no citations when not abstaining."""
    if parsed.abstained:
        return GuardResult("allow")
    if parsed.invalid_citations and not parsed.citations:
        return GuardResult("flag", "all_citations_invalid")
    if not parsed.citations:
        return GuardResult("flag", "no_citations")
    return GuardResult("allow")
