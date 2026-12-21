"""StructureAwareChunker: sections first, then sentence-packing with overlap."""

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from tracerag.config import get_settings
from tracerag.types import Chunk, Document

# Implements the Chunker protocol structurally (no inheritance: Protocols cannot
# be instantiated, so a concrete class must not subclass it).

_SENT_RE = re.compile(r"[^.!?\n]+[.!?\n]*")
_LINE_RE = re.compile(r"[^\n]*\n|[^\n]+")
_FENCE_RE = re.compile(r"^\s*```")
_TABLE_RE = re.compile(r"^\s*\|")
_MD_HEAD_LINE = re.compile(r"^#{1,6}\s+")
_NUM_HEAD_LINE = re.compile(r"^\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,80}$")


@dataclass
class _Unit:
    start: int
    end: int
    atomic: bool = False  # code block / table: keep whole if it fits
    boundary: bool = False  # heading: flush current chunk, never included


class StructureAwareChunker:
    def __init__(self, chunk_size: int | None = None, chunk_overlap: int | None = None):
        cfg = get_settings()
        self.chunk_size = chunk_size if chunk_size is not None else cfg.chunk_size
        self.chunk_overlap = chunk_overlap if chunk_overlap is not None else cfg.chunk_overlap

    def chunk(self, doc: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        pages: dict[str, int] = doc.meta.get("pages") or {}
        idx = 0
        for title, s, e in self._sections(doc):
            for core_start, core_end, prefix in self._pack(doc.text, s, e):
                core = doc.text[core_start:core_end]
                text_out = (prefix + "\n" + core) if prefix else core
                idx += 1
                meta = {
                    "source": doc.source,
                    "content_hash": hashlib.sha256(text_out.encode()).hexdigest()[:16],
                }
                page_starts = {int(k): v for k, v in pages.items()}
                candidates = [p for p, off in page_starts.items() if off <= core_start]
                if candidates:
                    meta["page"] = str(max(candidates))
                chunks.append(
                    Chunk(
                        id=f"{doc.id}-{idx:04d}",
                        doc_id=doc.id,
                        text=text_out,
                        start=core_start,
                        end=core_end,
                        section=title,
                        meta=meta,
                    )
                )
        return chunks

    def _sections(self, doc: Document) -> list[tuple[str, int, int]]:
        secs: list[dict[str, Any]] = doc.meta.get("sections") or []
        out: list[tuple[str, int, int]] = []
        prev_end = 0
        for sec in secs:
            start, end = sec["start"], sec["end"]
            if start > prev_end:
                out.append(("", prev_end, start))
            out.append((str(sec["title"]), start, end))
            prev_end = end
        if prev_end < len(doc.text):
            out.append(("", prev_end, len(doc.text)))
        return out or [("", 0, len(doc.text))]

    def _units(self, text: str, s: int, e: int) -> list[_Unit]:
        units: list[_Unit] = []
        kind: str | None = None  # "code" | "table"
        block_start = 0
        for m in _LINE_RE.finditer(text, s, e):
            a = m.start()  # absolute: compiled finditer(pos, endpos) returns absolute offsets
            line = text[a : m.end()]
            if kind == "code":
                if _FENCE_RE.match(line):
                    units.append(_Unit(block_start, a + len(line), atomic=True))
                    kind = None
                continue
            if kind == "table" and not _TABLE_RE.match(line):
                units.append(_Unit(block_start, a, atomic=True))
                kind = None
            if _FENCE_RE.match(line):
                kind = "code"
                block_start = a
                continue
            if _TABLE_RE.match(line):
                kind = "table"
                block_start = a
                continue
            stripped = line.strip()
            if _MD_HEAD_LINE.match(stripped) or _NUM_HEAD_LINE.fullmatch(stripped):
                units.append(_Unit(a, a, boundary=True))  # headings are metadata
                continue
            for sm in _SENT_RE.finditer(line):
                a2, b2 = a + sm.start(), a + sm.end()
                while a2 < b2 and text[a2] in " \n":
                    a2 += 1
                while b2 > a2 and text[b2 - 1] in " \n":
                    b2 -= 1
                if b2 > a2:
                    units.append(_Unit(a2, b2))
        if kind == "code" or kind == "table":
            units.append(_Unit(block_start, e, atomic=True))
        return [u for u in units if u.end > u.start or u.boundary]

    def _tok(self, text: str, unit: _Unit) -> int:
        return len(text[unit.start : unit.end].split())

    def _pack(self, text: str, s: int, e: int) -> list[tuple[int, int, str]]:
        """Yield (core_start, core_end, overlap_prefix) per chunk."""
        units = self._units(text, s, e)
        out: list[tuple[int, int, str]] = []
        cur: list[_Unit] = []
        prefix: list[_Unit] = []

        def emit() -> None:
            if not cur:
                return
            core_start, core_end = cur[0].start, cur[-1].end
            pre = "\n".join(text[u.start : u.end] for u in prefix) if prefix else ""
            out.append((core_start, core_end, pre))

        for u in units:
            if u.boundary:
                emit()
                cur, prefix = [], []
                continue
            u_tokens = self._tok(text, u)
            if cur and sum(self._tok(text, x) for x in cur) + u_tokens > self.chunk_size:
                emit()
                tail: list[_Unit] = []
                t = 0
                for x in reversed(cur):
                    tt = self._tok(text, x)
                    if t + tt > self.chunk_overlap:
                        break
                    tail.insert(0, x)
                    t += tt
                prefix, cur = tail, []
            if u.atomic and u_tokens > self.chunk_size:
                emit()
                prefix, cur = [], _split_big(text, u, self.chunk_size)
                continue
            cur.append(u)
        emit()
        return out


def _split_big(text: str, u: _Unit, chunk_size: int) -> list[_Unit]:
    """Oversized atomic block: split by lines (never mid-sentence within a line)."""
    out: list[_Unit] = []
    cur: _Unit | None = None
    for m in _LINE_RE.finditer(text, u.start, u.end):
        line_tokens = len(m.group().split())
        if cur is not None and len(text[cur.start : cur.end].split()) + line_tokens > chunk_size:
            out.append(cur)
            cur = None
        if cur is None:
            cur = _Unit(m.start(), m.end())
        else:
            cur.end = m.end()
    if cur is not None:
        out.append(cur)
    return out
