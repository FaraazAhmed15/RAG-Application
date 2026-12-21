from tracerag.ingest.dedup import BloomFilter, Deduplicator
from tracerag.ingest.store import Store


class TestBloomFilter:
    def test_no_false_negatives(self) -> None:
        bf = BloomFilter(capacity=1000, fpr=0.01)
        items = [f"hash-{i}" for i in range(500)]
        for it in items:
            bf.add(it)
        assert all(bf.might_contain(it) for it in items)

    def test_fpr_within_tolerance(self) -> None:
        bf = BloomFilter(capacity=10_000, fpr=0.01)
        for i in range(10_000):
            bf.add(f"real-{i}")
        fps = sum(1 for i in range(10_000) if bf.might_contain(f"absent-{i}"))
        assert fps <= 200  # 2% tolerance for nominal 1%

    def test_estimated_fpr_close(self) -> None:
        bf = BloomFilter(capacity=10_000, fpr=0.01)
        for i in range(10_000):
            bf.add(f"real-{i}")
        assert 0.005 <= bf.estimated_fpr() <= 0.03

    def test_configurable(self) -> None:
        bf = BloomFilter(capacity=100, fpr=0.1)
        assert bf.num_bits > 0 and bf.num_hashes >= 1


class TestDeduplicator:
    def _chunk(self, text: str, hash_: str):
        from tracerag.types import Chunk

        return Chunk(
            id=f"c-{hash_[:8]}",
            doc_id="d1",
            text=text,
            start=0,
            end=len(text),
            section="",
            meta={"content_hash": hash_},
        )

    def test_exact_duplicate(self) -> None:
        store = Store(":memory:")
        from tracerag.types import Document

        store.add_document(Document(id="d1", source="s", text="t", meta={}), "dh")
        dedup = Deduplicator(store)
        c = self._chunk("hello", "a" * 16)
        res1 = dedup.check([c])
        assert res1.exact_duplicates == 0
        store.add_chunks([c])
        dedup2 = Deduplicator(store)  # fresh, seeds bloom from store
        res2 = dedup2.check([self._chunk("hello", "a" * 16)])
        assert res2.exact_duplicates == 1 and len(res2.new_chunks) == 0

    def test_bloom_false_positive_counted(self) -> None:
        store = Store(":memory:")
        dedup = Deduplicator(store)
        dedup.bloom.add("b" * 16)  # force a bloom hit with nothing in the DB
        res = dedup.check([self._chunk("x", "b" * 16)])
        assert res.bloom_false_positives == 1 and len(res.new_chunks) == 1

    def test_new_chunks_pass(self) -> None:
        dedup = Deduplicator(Store(":memory:"))
        res = dedup.check([self._chunk("hi", "c" * 16), self._chunk("yo", "d" * 16)])
        assert len(res.new_chunks) == 2
