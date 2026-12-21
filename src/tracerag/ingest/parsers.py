"""Parsers: file path -> Document with normalized text and section structure.

Normalization contract: Document.text is NFKC-normalized, control chars removed,
spaces collapsed, trailing/leading per-line spaces stripped, 3+ newlines -> 2.
All offsets (sections, chunks) index into this normalized text.
"""

import hashlib
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, Tag
from pypdf import PdfReader

from tracerag.types import Document

MAX_PAGE_LINE = 100  # lines shorter than this can be headers/footers


class ParseError(Exception):
    """Raised when a file cannot be parsed. Callers must catch per-file."""


_MD_HEAD = re.compile(r"(?m)^(#{1,6})\s+([^\n]+)$")
_NUM_HEAD = re.compile(r"(?m)^(\d+(?:\.\d+)*)\.?\s+([A-Z][^\n]{2,80})$")
_PURE_NUM = re.compile(r"^\s*\d{1,4}\s*$")


def _normalize(raw: str) -> str:
    text = unicodedata.normalize("NFKC", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    text = "".join(c for c in text if c == "\n" or not unicodedata.category(c).startswith("C"))
    text = re.sub(r"(?m)^ +", "", text)
    text = re.sub(r" +", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def _find_sections(text: str) -> list[dict[str, Any]]:
    marks: list[tuple[int, str, int]] = []  # (start, title, level)
    md_marks: list[tuple[int, int]] = []  # (start, end) of markdown heading lines
    for m in _MD_HEAD.finditer(text):
        marks.append((m.start(), m.group(2).strip(), len(m.group(1))))
        md_marks.append((m.start(), m.end()))
    for m in _NUM_HEAD.finditer(text):
        inside_md = any(a <= m.start() < b for a, b in md_marks)
        if not inside_md:
            marks.append((m.start(), m.group(2).strip(), m.group(1).count(".") + 1))
    marks.sort(key=lambda x: x[0])
    sections = []
    for i, (start, title, level) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        sections.append({"title": title, "level": level, "start": start, "end": end})
    return sections


def _strip_page_furniture(pages: list[str]) -> list[str]:
    """Remove repeated short lines (headers/footers) and pure page numbers."""
    counts: Counter[str] = Counter()
    for page in pages:
        for line in {ln.strip() for ln in page.split("\n")}:
            if len(line) < MAX_PAGE_LINE:
                counts[line] += 1
    n = len(pages)
    out = []
    for page in pages:
        keep = []
        for line in page.split("\n"):
            s = line.strip()
            if _PURE_NUM.match(s):
                continue
            # appears on >= 2 pages -> header/footer; repeated body lines are rare
            if s and len(s) < MAX_PAGE_LINE and n >= 2 and counts[s] >= 2:
                continue
            keep.append(line)
        out.append("\n".join(keep))
    return out


def _parse_pdf(path: Path) -> Document:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    pages = _strip_page_furniture(pages)
    normalized_pages = [_normalize(p) for p in pages]
    parts: list[str] = []
    offsets: dict[str, int] = {}
    pos = 0
    for i, p in enumerate(normalized_pages, start=1):
        if not p.strip():
            continue
        parts.append(p)
        offsets[str(i)] = pos
        pos += len(p)
    text = "\n".join(parts)
    meta: dict[str, Any] = {"source": path.name, "sections": _find_sections(text), "pages": offsets}
    return _doc(text, meta)


def _parse_html(raw: str, path: Path) -> Document:
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    for tag in soup.find_all(re.compile(r"^h[1-6]$")):
        assert isinstance(tag, Tag)
        level = int(tag.name[1])
        title = " ".join(tag.get_text(" ", strip=True).split())
        tag.clear()
        tag.append("#" * level + " " + title)
    text = _normalize(soup.get_text("\n"))
    meta: dict[str, Any] = {"source": path.name, "sections": _find_sections(text)}
    return _doc(text, meta)


def _parse_text(raw: str, path: Path) -> Document:
    text = _normalize(raw)
    meta: dict[str, Any] = {"source": path.name, "sections": _find_sections(text)}
    return _doc(text, meta)


def _doc(text: str, meta: dict[str, Any]) -> Document:
    doc_id = "doc-" + hashlib.sha256(text.encode()).hexdigest()[:12]
    return Document(id=doc_id, source=str(meta["source"]), text=text, meta=meta)


def parse(path: str | Path) -> Document:
    """Parse a file into a Document. Raises ParseError; never crashes the batch."""
    p = Path(path)
    try:
        ext = p.suffix.lower()
        if ext == ".pdf":
            return _parse_pdf(p)
        raw = p.read_text(encoding="utf-8")
        if ext in (".html", ".htm"):
            return _parse_html(raw, p)
        return _parse_text(raw, p)  # .md, .txt, anything else
    except ParseError:
        raise
    except Exception as exc:
        raise ParseError(f"unreadable file: {p} ({type(exc).__name__}: {exc})") from exc
