from tracerag.retrieval.rerank import CrossEncoderReranker, FakeReranker, NoOpReranker
from tracerag.types import Chunk


def _chunk(i: int, text: str) -> Chunk:
    return Chunk(id=f"c-{i}", doc_id="d", text=text, start=0, end=10, section="", meta={})


CANDS = [
    _chunk(0, "the dog sleeps all day"),
    _chunk(1, "fox fox fox runs fast"),
    _chunk(2, "a fox and a dog meet"),
]


class TestNoOpReranker:
    def test_keeps_order_and_truncates(self) -> None:
        res = NoOpReranker().rerank("fox dog", CANDS, k=2)
        assert [c.id for c, _s in res] == ["c-0", "c-1"]
        assert all(isinstance(s, float) for _c, s in res)


class TestFakeReranker:
    def test_orders_by_query_term_matches(self) -> None:
        res = FakeReranker().rerank("fox fox dog", CANDS, k=3)
        # terms={fox,dog}: c-2 matches both (2); c-0, c-1 match one each (tie -> input order)
        assert [c.id for c, _s in res] == ["c-2", "c-0", "c-1"]
        scores = [s for _c, s in res]
        assert scores == sorted(scores, reverse=True)

    def test_deterministic_and_k(self) -> None:
        r = FakeReranker()
        a = r.rerank("fox", CANDS, k=1)
        b = r.rerank("fox", CANDS, k=1)
        assert a == b and a[0][0].id == "c-1"

    def test_cross_encoder_lazy_load(self) -> None:
        """Model loads lazily; rerank would need a download, so construction is safe."""
        ce = CrossEncoderReranker(model_name="fake/model")  # no load yet
        assert ce._model is None
