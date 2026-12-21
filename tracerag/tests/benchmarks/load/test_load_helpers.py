"""Unit tests for the load-test helper code (queries + analysis). No network."""

from __future__ import annotations

import csv
import io
import json

from benchmarks.load.analysis import (
    MATRIX_COLUMNS,
    find_saturation,
    parse_matrix_csv,
    summarize_records,
)
from benchmarks.load.queries import load_dev_questions, vary_question

# ---------- query pool + variation generator ----------


def _write_golden(path: object, items: list[dict]) -> None:
    with open(str(path), "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item) + "\n")


def test_load_dev_questions_filters_split_and_dedupes(tmp_path: object) -> None:
    golden = tmp_path / "golden.jsonl"
    _write_golden(
        golden,
        [
            {
                "id": "a",
                "question": "what is RAG?",
                "answer": "x",
                "type": "factoid",
                "split": "dev",
                "evidence": [],
            },
            {
                "id": "b",
                "question": "what is RAG?",
                "answer": "x",
                "type": "factoid",
                "split": "dev",
                "evidence": [],
            },  # duplicate question -> deduped
            {
                "id": "c",
                "question": "hidden test question",
                "answer": "x",
                "type": "factoid",
                "split": "test",
                "evidence": [],
            },
            {
                "id": "d",
                "question": "how does HNSW work?",
                "answer": "x",
                "type": "factoid",
                "split": "dev",
                "evidence": [],
            },
        ],
    )
    assert load_dev_questions(str(golden)) == ["what is RAG?", "how does HNSW work?"]


def test_load_dev_questions_requires_dev(tmp_path: object) -> None:
    golden = tmp_path / "golden.jsonl"
    _write_golden(
        golden,
        [{"id": "a", "question": "q", "answer": "x", "type": "factoid", "split": "test"}],
    )
    try:
        load_dev_questions(str(golden))
    except ValueError as e:
        assert "split=dev" in str(e)
    else:
        raise AssertionError("expected ValueError for golden file without dev items")


def test_vary_question_deterministic_and_distinct() -> None:
    base = "What is retrieval augmented generation?"
    assert vary_question(base, 7) == vary_question(base, 7)  # deterministic per seed
    variants = {vary_question(base, s) for s in range(20)}
    assert len(variants) > 1  # different seeds give different cache keys
    assert base not in variants
    # light variation: the question core survives and the wrapper is short
    for v in variants:
        assert "retrieval augmented generation" in v
        assert len(v) < len(base) + 60


def test_vary_question_varies_many_bases() -> None:
    bases = [f"question number {i} about the corpus?" for i in range(5)]
    seen: set[str] = set()
    for b in bases:
        for s in range(10):
            seen.add(vary_question(b, s))
    assert len(seen) >= 40  # near-unique keys for a whole cell


# ---------- CSV aggregation of per-request records ----------


def _records_csv(rows: list[list[object]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["ts", "user_class", "status", "latency_ms", "abstained"])
    writer.writerows(rows)
    return buf.getvalue()


def test_summarize_records_metrics() -> None:
    text = _records_csv(
        [
            ["1.0", "cold", 200, 100.0, 0],
            ["2.0", "cold", 200, 200.0, 1],
            ["3.0", "cold", 200, 300.0, 1],
            ["4.0", "cold", 500, 50.0, 0],
            ["5.0", "warm", 0, 400.0, 0],  # shape failure -> status 0 -> error
        ]
    )
    m = summarize_records(text, duration_s=10.0)
    assert m["requests"] == 5
    assert m["rps"] == 0.5
    assert m["p50_ms"] == 200.0  # sorted: 50,100,200,300,400 -> median 200
    # 95th percentile of 5 samples with linear interpolation: 300..400 at 0.8 -> 380
    assert m["p95_ms"] == 380.0
    assert m["error_rate"] == 0.4  # status 500 + status 0 (shape failure)
    assert m["abstain_rate"] == 0.4  # abstentions counted among all requests


def test_summarize_records_abstain_separate_from_errors() -> None:
    text = _records_csv(
        [[f"{i}.0", "warm", 200, 10.0, 1] for i in range(8)] + [["9.0", "warm", 200, 10.0, 0]]
    )
    m = summarize_records(text, duration_s=1.0)
    assert m["error_rate"] == 0.0
    assert m["abstain_rate"] == 8 / 9


def test_summarize_records_rejects_bad_csv() -> None:
    try:
        summarize_records("ts,user_class\n1,cold\n", duration_s=1.0)
    except ValueError as e:
        assert "missing columns" in str(e)
    else:
        raise AssertionError("expected ValueError on malformed records CSV")
    try:
        summarize_records("", duration_s=1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on empty records CSV")


# ---------- saturation detection on synthetic matrix CSV ----------


def _matrix_csv(users_p95: list[tuple[int, float]], error_rate: float = 0.0) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(MATRIX_COLUMNS)
    for users, p95 in users_p95:
        writer.writerow(
            [
                "cold",
                "800.0",
                "1",
                str(users),
                str(users * 30),
                str(users),
                str(p95 / 2),
                str(p95),
                str(p95 * 1.2),
                str(error_rate),
                "0.1",
                "50.0",
                "60.0",
                "80.0",
            ]
        )
    return buf.getvalue()


def test_find_saturation_p95_doubling() -> None:
    rows = parse_matrix_csv(_matrix_csv([(1, 100.0), (5, 150.0), (10, 240.0), (25, 60.0)]))
    sat = find_saturation(rows)
    assert sat["users"] == 10  # first p95 > 2x the single-user p95 (100 -> 240)
    assert "2x" in str(sat["reason"])


def test_find_saturation_error_rate() -> None:
    rows = parse_matrix_csv(_matrix_csv([(1, 100.0), (5, 105.0), (10, 110.0)], error_rate=0.02))
    sat = find_saturation(rows)
    assert sat["users"] == 1  # error rate exceeds 1% already at 1 user
    assert "error_rate" in str(sat["reason"])


def test_find_saturation_none_when_healthy() -> None:
    rows = parse_matrix_csv(_matrix_csv([(1, 100.0), (5, 120.0), (10, 195.0), (25, 199.0)]))
    sat = find_saturation(rows)
    assert sat["users"] is None
    assert "not saturated" in str(sat["reason"])


def test_find_saturation_empty_rows_rejected() -> None:
    try:
        find_saturation([])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on empty rows")


def test_seed_offset_is_deterministic_and_unique_per_cell() -> None:
    from benchmarks.load.queries import seed_offset

    a, b, warmup = (
        seed_offset("records_cold_u1.csv"),
        seed_offset("records_cold_u10.csv"),
        seed_offset(""),  # warmup runs record nothing
    )
    assert a == seed_offset("records_cold_u1.csv")  # deterministic
    assert len({a, b, warmup}) == 3  # cells never share a seed window
