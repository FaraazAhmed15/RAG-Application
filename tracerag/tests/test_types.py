from tracerag.types import Chunk, Document, LLMResult, Trace


def test_document() -> None:
    d = Document(id="d1", source="a.txt", text="hello")
    assert d.meta == {}
    assert d.text == "hello"


def test_chunk() -> None:
    c = Chunk(id="c1", doc_id="d1", text="hi", start=0, end=2, section="intro")
    assert c.doc_id == "d1" and c.start == 0


def test_trace() -> None:
    t = Trace(
        query_id="q1",
        stages={"retrieve": 12.0},
        retrieved_ids=["c1"],
        reranked_ids=["c1"],
        answer="ans",
        citations=["c1"],
        cost=0.01,
    )
    assert t.stages["retrieve"] == 12.0


def test_llm_result() -> None:
    r = LLMResult(text="x", tokens_in=1, tokens_out=2, cost=0.0)
    assert r.tokens_out == 2
