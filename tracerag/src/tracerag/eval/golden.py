"""Golden set format, loader, validation, and span-to-chunk mapping (Phase 4A).

Design: gold evidence is anchored to *source spans* (doc source + character
range + exact quoted text), not chunk ids, because chunk ids change across
chunking configs. Chunk-level gold (GoldMapping) is derived on demand from the
current chunking.

Trace fields consumed by the eval runner are the stable Phase 3C fields on
tracerag.types.Trace (query_id, stages, retrieved_ids, vector_ranks, bm25_ranks,
reranked_ids, rerank_scores, answer, citations, abstain_reason, ...).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from tracerag.types import Chunk

TYPES = ("factoid", "multi_hop", "numeric", "unanswerable", "boundary")
SPLITS = ("dev", "test")
GOLDEN_DIR = "data/golden"
GOLDEN_FILE = "golden.jsonl"


@dataclass
class GoldenEvidence:
    source: str
    start: int
    end: int
    text: str


@dataclass
class GoldenItem:
    id: str
    question: str
    answer: str
    type: str
    split: str
    evidence: list[GoldenEvidence] = field(default_factory=list)


@dataclass
class GoldMapping:
    """Span-to-chunk gold derived from the current chunking.

    chunk_ids are chunk *sequence numbers* (1-based suffix of
    ``<doc_id>-<seq:04d>``), stable only within one chunking config.
    """

    chunk_ids: set[int] = field(default_factory=set)
    fully_contained_in_single_chunk: bool = False
    spans_chunks: bool = False
    # Phase 4C: per-span chunk-id sets (parallel to item.evidence) for split-span reports.
    span_chunk_ids: list[set[int]] = field(default_factory=list)


def load_golden(path: str, split: str | None = None) -> list[GoldenItem]:
    """Load golden.jsonl; optionally filter by split. Raises on malformed lines."""
    items: list[GoldenItem] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {e}") from e
            items.append(
                GoldenItem(
                    id=raw["id"],
                    question=raw["question"],
                    answer=raw["answer"],
                    type=raw["type"],
                    split=raw["split"],
                    evidence=[
                        GoldenEvidence(
                            source=ev["source"], start=ev["start"], end=ev["end"], text=ev["text"]
                        )
                        for ev in raw.get("evidence", [])
                    ],
                )
            )
    if split is not None:
        items = [i for i in items if i.split == split]
    return items


def validate_golden(items: list[GoldenItem], documents: dict[str, str]) -> list[str]:
    """Validate all items; return ALL problems (one human-readable line each, with id).

    documents maps evidence ``source`` to the full stored document text.
    """
    problems: list[str] = []
    seen: set[str] = set()
    for it in items:
        if it.id in seen:
            problems.append(f"{it.id}: duplicate id")
        seen.add(it.id)
        if it.type not in TYPES:
            problems.append(f"{it.id}: invalid type {it.type!r} (expected one of {TYPES})")
        if it.split not in SPLITS:
            problems.append(f"{it.id}: invalid split {it.split!r} (expected one of {SPLITS})")
        if not it.question:
            problems.append(f"{it.id}: empty question")
        if it.type == "unanswerable" and it.evidence:
            problems.append(f"{it.id}: unanswerable item must have empty evidence")
        if it.type != "unanswerable" and not it.evidence:
            problems.append(f"{it.id}: answerable item must have at least one evidence span")
        for k, ev in enumerate(it.evidence):
            prefix = f"{it.id}: evidence[{k}]"
            doc = documents.get(ev.source)
            if doc is None:
                problems.append(f"{prefix}: unknown source {ev.source!r}")
                continue
            if not (0 <= ev.start < ev.end <= len(doc)):
                problems.append(
                    f"{prefix}: offsets [{ev.start}:{ev.end}] out of range (doc length {len(doc)})"
                )
                continue
            if doc[ev.start : ev.end] != ev.text:
                problems.append(
                    f"{prefix}: span mismatch at [{ev.start}:{ev.end}]: "
                    f"expected {ev.text!r}, document has {doc[ev.start : ev.end]!r}"
                )
    return problems


def _chunk_seq(chunk: Chunk) -> int:
    """1-based sequence number from chunk id ``<doc_id>-<seq:04d>``."""
    return int(chunk.id.rsplit("-", 1)[-1])


def map_gold_chunks(item: GoldenItem, chunks_for_doc: list[Chunk]) -> GoldMapping:
    """Map every evidence span of ``item`` onto the current chunks of its doc.

    A span *overlaps* a chunk if their character ranges intersect. Each span
    that overlaps exactly one chunk which fully contains it counts as
    contained; a span intersecting 2+ chunks marks the item as spanning.
    """
    mapping = GoldMapping()
    if not item.evidence:
        return mapping
    for ev in item.evidence:
        hits = [c for c in chunks_for_doc if c.start < ev.end and ev.start < c.end]
        mapping.chunk_ids.update(_chunk_seq(c) for c in hits)
        mapping.span_chunk_ids.append({_chunk_seq(c) for c in hits})
        if len(hits) == 1 and hits[0].start <= ev.start and ev.end <= hits[0].end:
            mapping.fully_contained_in_single_chunk = True
        elif len(hits) > 1:
            mapping.spans_chunks = True
    return mapping


def find_span_offsets(doc_text: str, quoted: str) -> tuple[int, int]:
    """Find [start, end) offsets of ``quoted`` in ``doc_text``.

    Fails loudly (ValueError) on zero or multiple exact matches, so the caller
    never silently anchors evidence to the wrong span.
    """
    n = doc_text.count(quoted)
    if n == 0:
        raise ValueError(f"quoted span not found in document (0 matches): {quoted[:80]!r}")
    if n > 1:
        raise ValueError(f"quoted span matches {n} locations; add context to the quote")
    start = doc_text.index(quoted)
    return start, start + len(quoted)


def stats(items: list[GoldenItem]) -> dict[str, dict[str, int]]:
    """Counts by type and by split."""
    by_type: dict[str, int] = {}
    by_split: dict[str, int] = {}
    for it in items:
        by_type[it.type] = by_type.get(it.type, 0) + 1
        by_split[it.split] = by_split.get(it.split, 0) + 1
    return {"by_type": by_type, "by_split": by_split}


def _cmd_add(args: argparse.Namespace) -> int:
    doc_path = Path(args.source)
    doc_text = doc_path.read_text(encoding="utf-8")
    try:
        start, end = find_span_offsets(doc_text, args.quote)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    record = {
        "id": args.id,
        "question": args.question,
        "answer": args.answer,
        "type": args.type,
        "split": args.split,
        "evidence": [
            {
                "source": args.source_name or doc_path.name,
                "start": start,
                "end": end,
                "text": args.quote,
            }
        ],
    }
    golden_path = Path(args.golden)
    golden_path.parent.mkdir(parents=True, exist_ok=True)
    with open(golden_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"added {args.id}: span [{start}:{end}] of {record['evidence'][0]['source']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m tracerag.eval.golden")
    sub = p.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add", help="append a golden record, auto-locating the span")
    add.add_argument("--golden", default=f"{GOLDEN_DIR}/{GOLDEN_FILE}")
    add.add_argument("--source", required=True, help="path to the source document file")
    add.add_argument(
        "--source-name", default=None, help="value stored as evidence.source (default: file name)"
    )
    add.add_argument("--id", required=True)
    add.add_argument("--question", required=True)
    add.add_argument("--answer", required=True)
    add.add_argument("--type", required=True, choices=TYPES)
    add.add_argument("--split", required=True, choices=SPLITS)
    add.add_argument("--quote", required=True, help="exact evidence span text")
    args = p.parse_args(argv)
    if args.cmd == "add":
        return _cmd_add(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
