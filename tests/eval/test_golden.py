"""Tests for golden set format, validation, and span-to-chunk mapping (Phase 4A)."""

import json

import pytest

from tracerag.eval.golden import (
    GoldenEvidence,
    GoldenItem,
    GoldMapping,
    find_span_offsets,
    load_golden,
    map_gold_chunks,
    stats,
    validate_golden,
)
from tracerag.ingest.chunker import StructureAwareChunker
from tracerag.types import Chunk, Document


def make_doc(text: str, doc_id: str = "doc1") -> Document:
    return Document(id=doc_id, source=doc_id, text=text)


def make_chunk(doc_id: str, seq: int, start: int, end: int, text: str) -> Chunk:
    return Chunk(
        id=f"{doc_id}-{seq:04d}",
        doc_id=doc_id,
        text=text,
        start=start,
        end=end,
        section="",
    )


def write_golden(path, items: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")


def gold_item(**over) -> dict:
    base = {
        "id": "q1",
        "question": "What is TraceRAG?",
        "answer": "A RAG engine",
        "type": "factoid",
        "split": "dev",
        "evidence": [{"source": "doc1", "start": 0, "end": 10, "text": "abcdefghij"}],
    }
    base.update(over)
    return base


DOC_TEXT = (
    "TraceRAG is a retrieval augmented generation engine. "
    "It uses an HNSW vector index and a BM25 keyword index. "
    "The hybrid retriever fuses both with reciprocal rank fusion. "
    "Answers cite their evidence chunks."
)


class TestRoundTrip:
    def test_load_golden_round_trip(self, tmp_path):
        p = tmp_path / "golden.jsonl"
        items = [gold_item(), gold_item(id="q2", type="numeric", split="test", evidence=[])]
        write_golden(p, items)
        loaded = load_golden(str(p))
        assert len(loaded) == 2
        a, b = loaded
        assert isinstance(a, GoldenItem)
        assert a.id == "q1" and a.type == "factoid" and a.split == "dev"
        assert a.evidence == [GoldenEvidence(source="doc1", start=0, end=10, text="abcdefghij")]
        assert b.evidence == []

    def test_load_golden_split_filter_and_blank_lines(self, tmp_path):
        p = tmp_path / "golden.jsonl"
        items = [gold_item(), gold_item(id="q2", split="test")]
        write_golden(p, items)
        with open(p, "a", encoding="utf-8") as f:
            f.write("\n")
        assert [i.id for i in load_golden(str(p), split="dev")] == ["q1"]
        assert [i.id for i in load_golden(str(p), split="test")] == ["q2"]


class TestValidate:
    def test_valid_items_pass(self):
        docs = {"doc1": "abcdefghij"}
        items = [
            GoldenItem(
                id="q1",
                question="q?",
                answer="a",
                type="factoid",
                split="dev",
                evidence=[GoldenEvidence("doc1", 0, 10, "abcdefghij")],
            )
        ]
        assert validate_golden(items, docs) == []

    def test_bad_offset_reported_with_id(self):
        docs = {"doc1": "abcdefghij"}
        items = [
            GoldenItem(
                id="q1",
                question="q?",
                answer="a",
                type="factoid",
                split="dev",
                evidence=[GoldenEvidence("doc1", 2, 6, "zzzz")],
            ),
            GoldenItem(
                id="q2",
                question="q?",
                answer="a",
                type="numeric",
                split="test",
                evidence=[GoldenEvidence("doc1", 0, 4, "wxyz")],
            ),
        ]
        problems = validate_golden(items, docs)
        assert len(problems) == 2
        assert "q1" in problems[0] and "q2" in problems[1]

    def test_all_problems_reported_at_once(self):
        docs = {"doc1": "abcdefghij"}
        items = [
            GoldenItem(id="q1", question="q?", answer="a", type="bogus", split="dev", evidence=[]),
            GoldenItem(
                id="q1",
                question="q?",
                answer="a",
                type="factoid",
                split="prod",
                evidence=[GoldenEvidence("doc1", 99, 120, "x")],
            ),
            GoldenItem(
                id="q2",
                question="q?",
                answer="a",
                type="unanswerable",
                split="dev",
                evidence=[GoldenEvidence("doc1", 0, 4, "abcd")],
            ),
            GoldenItem(
                id="q3", question="q?", answer="a", type="factoid", split="dev", evidence=[]
            ),
        ]
        problems = validate_golden(items, docs)
        joined = "\n".join(problems)
        assert "q1" in joined and "duplicate" in joined
        assert "bogus" in joined and "prod" in joined
        assert "out of range" in joined
        assert "q2" in joined  # unanswerable with evidence
        assert "q3" in joined  # answerable without evidence
        assert len(problems) >= 6  # all reported together, not first-fail

    def test_unknown_source_and_empty_question(self):
        docs = {"doc1": "abc"}
        items = [
            GoldenItem(
                id="q1",
                question="",
                answer="a",
                type="factoid",
                split="dev",
                evidence=[GoldenEvidence("nope", 0, 3, "abc")],
            )
        ]
        problems = validate_golden(items, docs)
        joined = "\n".join(problems)
        assert "unknown source" in joined and "empty question" in joined


class TestMapGoldChunks:
    def test_span_inside_one_chunk(self):
        chunks = [make_chunk("doc1", 1, 0, 40, DOC_TEXT[0:40])]
        item = GoldenItem(
            id="q",
            question="q?",
            answer="a",
            type="factoid",
            split="dev",
            evidence=[GoldenEvidence("doc1", 10, 30, DOC_TEXT[10:30])],
        )
        m = map_gold_chunks(item, chunks)
        assert isinstance(m, GoldMapping)
        assert m.chunk_ids == {1}
        assert m.fully_contained_in_single_chunk is True
        assert m.spans_chunks is False

    def test_span_across_two_chunks(self):
        chunks = [
            make_chunk("doc1", 1, 0, 20, DOC_TEXT[0:20]),
            make_chunk("doc1", 2, 20, 40, DOC_TEXT[20:40]),
        ]
        item = GoldenItem(
            id="q",
            question="q?",
            answer="a",
            type="factoid",
            split="dev",
            evidence=[GoldenEvidence("doc1", 10, 30, DOC_TEXT[10:30])],
        )
        m = map_gold_chunks(item, chunks)
        assert m.chunk_ids == {1, 2}
        assert m.fully_contained_in_single_chunk is False
        assert m.spans_chunks is True

    def test_span_in_no_chunk(self):
        chunks = [make_chunk("doc1", 1, 0, 10, DOC_TEXT[0:10])]
        item = GoldenItem(
            id="q",
            question="q?",
            answer="a",
            type="factoid",
            split="dev",
            evidence=[GoldenEvidence("doc1", 50, 60, "whatever")],
        )
        m = map_gold_chunks(item, chunks)
        assert m == GoldMapping(
            chunk_ids=set(),
            fully_contained_in_single_chunk=False,
            spans_chunks=False,
            span_chunk_ids=[set()],
        )

    def test_unanswerable_empty_evidence(self):
        item = GoldenItem(
            id="q", question="q?", answer="", type="unanswerable", split="test", evidence=[]
        )
        m = map_gold_chunks(item, [make_chunk("doc1", 1, 0, 10, "0123456789")])
        assert m == GoldMapping(
            chunk_ids=set(),
            fully_contained_in_single_chunk=False,
            spans_chunks=False,
            span_chunk_ids=[],
        )

    def test_two_spans_both_single_chunk(self):
        chunks = [
            make_chunk("doc1", 1, 0, 20, DOC_TEXT[0:20]),
            make_chunk("doc1", 2, 20, 40, DOC_TEXT[20:40]),
        ]
        item = GoldenItem(
            id="q",
            question="q?",
            answer="a",
            type="multi_hop",
            split="dev",
            evidence=[
                GoldenEvidence("doc1", 2, 8, DOC_TEXT[2:8]),
                GoldenEvidence("doc1", 25, 32, DOC_TEXT[25:32]),
            ],
        )
        m = map_gold_chunks(item, chunks)
        assert m.chunk_ids == {1, 2}
        assert m.fully_contained_in_single_chunk is True
        assert m.spans_chunks is False


class TestRechunking:
    def test_mapping_recomputed_after_rechunk(self):
        long_text = " ".join(
            f"Fact number {i} says the value is {i * 7} units today."
            f" Extra note {i} explains the mechanism in plain words here."
            for i in range(1, 15)
        )
        doc = make_doc(long_text)
        s = long_text.index("units today. Extra note 7 explains")
        e = s + len("units today. Extra note 7 explains")
        item = GoldenItem(
            id="q",
            question="q?",
            answer="a",
            type="factoid",
            split="dev",
            evidence=[GoldenEvidence("doc1", s, e, long_text[s:e])],
        )
        # ~11 tokens per sentence: size 400 packs everything into one chunk,
        # size 15 emits exactly one chunk per sentence, so a span crossing a
        # sentence boundary straddles two chunks.
        big = StructureAwareChunker(chunk_size=400, chunk_overlap=0).chunk(doc)
        small = StructureAwareChunker(chunk_size=15, chunk_overlap=0).chunk(doc)
        assert len(big) < len(small)
        m_big = map_gold_chunks(item, big)
        m_small = map_gold_chunks(item, small)
        assert m_big.fully_contained_in_single_chunk is True
        assert m_small.spans_chunks is True
        assert m_small.chunk_ids != m_big.chunk_ids


class TestFindSpanOffsets:
    def test_single_match(self):
        s = DOC_TEXT.index("HNSW vector index")
        assert find_span_offsets(DOC_TEXT, "HNSW vector index") == (
            s,
            s + len("HNSW vector index"),
        )

    def test_zero_matches_fail_loudly(self):
        with pytest.raises(ValueError, match="0 matches"):
            find_span_offsets(DOC_TEXT, "not in the text")

    def test_multiple_matches_fail_loudly(self):
        with pytest.raises(ValueError, match="2 locations"):
            find_span_offsets(DOC_TEXT, "index")


class TestStats:
    def test_counts_by_type_and_split(self):
        items = [
            GoldenItem(id="a", question="q", answer="x", type="factoid", split="dev", evidence=[]),
            GoldenItem(id="b", question="q", answer="x", type="factoid", split="test", evidence=[]),
            GoldenItem(
                id="c", question="q", answer="x", type="unanswerable", split="test", evidence=[]
            ),
        ]
        s = stats(items)
        assert s["by_type"] == {"factoid": 2, "unanswerable": 1}
        assert s["by_split"] == {"dev": 1, "test": 2}


class TestCli:
    def test_add_locates_offsets_and_appends(self, tmp_path):
        doc = tmp_path / "report.txt"
        doc.write_text(DOC_TEXT, encoding="utf-8")
        golden = tmp_path / "golden.jsonl"
        rc = pytest.importorskip("subprocess").run(
            [
                __import__("sys").executable,
                "-m",
                "tracerag.eval.golden",
                "add",
                "--golden",
                str(golden),
                "--source",
                str(doc),
                "--id",
                "q1",
                "--question",
                "what?",
                "--answer",
                "RRF",
                "--type",
                "factoid",
                "--split",
                "dev",
                "--quote",
                "reciprocal rank fusion",
            ],
            capture_output=True,
            text=True,
            cwd=str(tmp_path),
        )
        assert rc.returncode == 0, rc.stderr
        item = load_golden(str(golden))[0]
        ev = item.evidence[0]
        assert ev.source == "report.txt"
        assert DOC_TEXT[ev.start : ev.end] == "reciprocal rank fusion"

    def test_add_fails_loudly_on_multiple_matches(self, tmp_path):
        doc = tmp_path / "dup.txt"
        doc.write_text("index here and index there", encoding="utf-8")
        golden = tmp_path / "golden.jsonl"
        rc = pytest.importorskip("subprocess").run(
            [
                __import__("sys").executable,
                "-m",
                "tracerag.eval.golden",
                "add",
                "--golden",
                str(golden),
                "--source",
                str(doc),
                "--id",
                "q1",
                "--question",
                "what?",
                "--answer",
                "x",
                "--type",
                "factoid",
                "--split",
                "dev",
                "--quote",
                "index",
            ],
            capture_output=True,
            text=True,
            cwd=str(tmp_path),
        )
        assert rc.returncode == 2
        assert "2 locations" in rc.stderr
        assert not golden.exists()
