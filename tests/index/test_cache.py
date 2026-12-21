import threading

import pytest

from tracerag.index.cache import LRUCache, cache_key


def _filled(cap: int) -> LRUCache:
    c = LRUCache(capacity=cap)
    for i in range(cap):
        c.put(f"k{i}", i)
    return c


class TestLRUCache:
    def test_get_put(self) -> None:
        c = _filled(2)
        assert c.get("k0") == 0 and c.get("k1") == 1
        assert c.misses == 0 and c.hits == 2

    def test_eviction_order(self) -> None:
        c = _filled(2)
        c.put("k2", 2)  # evicts k0 (oldest)
        assert c.get("k0") is None
        assert c.get("k2") == 2

    def test_get_refreshes_recency(self) -> None:
        c = _filled(2)
        c.get("k0")  # k0 now most recent, k1 oldest
        c.put("k2", 2)
        assert c.get("k1") is None and c.get("k0") == 0

    def test_put_updates_existing(self) -> None:
        c = _filled(2)
        c.put("k0", 10)
        assert c.get("k0") == 10 and len(c) == 2

    def test_counters(self) -> None:
        c = _filled(2)
        c.get("k0")  # hit
        c.get("zzz")  # miss
        c.get("k1")  # hit
        assert (c.hits, c.misses) == (2, 1)

    def test_hit_rate(self) -> None:
        c = _filled(2)
        c.get("k0")
        c.get("zzz")
        assert c.hit_rate == pytest.approx(0.5)

    def test_concurrent_access(self) -> None:
        c = LRUCache(capacity=8)
        errs: list[Exception] = []

        def worker(n: int) -> None:
            try:
                for i in range(200):
                    c.put(f"w{n}-{i}", i)
                    c.get(f"w{n}-{i}")
            except Exception as e:  # pragma: no cover
                errs.append(e)

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errs == []


class TestCacheKey:
    def test_stable(self) -> None:
        assert cache_key("fox dog", "hybrid", 5, "v1") == cache_key("fox dog", "hybrid", 5, "v1")

    def test_normalized_query(self) -> None:
        assert cache_key("  Fox   dog ", "hybrid", 5, "v1") == cache_key(
            "fox dog", "hybrid", 5, "v1"
        )

    def test_sensitive_to_inputs(self) -> None:
        base = cache_key("fox", "hybrid", 5, "v1")
        assert cache_key("fox", "vector", 5, "v1") != base
        assert cache_key("fox", "hybrid", 6, "v1") != base
        assert cache_key("fox", "hybrid", 5, "v2") != base
