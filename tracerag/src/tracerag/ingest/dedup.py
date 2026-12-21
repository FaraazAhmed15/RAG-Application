"""Bloom filter (double hashing) + DB-backed dedup for chunk content hashes."""

import hashlib
import math

from tracerag.ingest.store import Store
from tracerag.types import Chunk


class BloomFilter:
    """From-scratch Bloom filter: bytearray bit array, k hashes via double hashing."""

    def __init__(self, capacity: int, fpr: float):
        if capacity <= 0 or not 0 < fpr < 1:
            raise ValueError("need capacity > 0 and 0 < fpr < 1")
        self.capacity = capacity
        self.fpr = fpr
        self.num_bits = max(1, int(-capacity * math.log(fpr) / (math.log(2) ** 2)))
        self.num_hashes = max(1, round((self.num_bits / capacity) * math.log(2)))
        self.bits = bytearray((self.num_bits + 7) // 8)
        self.added = 0

    def _hashes(self, item: str) -> list[int]:
        digest = hashlib.sha256(item.encode()).digest()
        h1 = int.from_bytes(digest[:8], "big")
        h2 = int.from_bytes(digest[8:16], "big") | 1  # odd: h2 != 0
        return [(h1 + i * h2) % self.num_bits for i in range(self.num_hashes)]

    def add(self, item: str) -> None:
        for h in self._hashes(item):
            self.bits[h >> 3] |= 1 << (h & 7)
        self.added += 1

    def might_contain(self, item: str) -> bool:
        return all(self.bits[h >> 3] & (1 << (h & 7)) for h in self._hashes(item))

    def estimated_fpr(self) -> float:
        if self.added == 0:
            return 0.0
        k = self.num_hashes
        return (1.0 - math.exp(-k * self.added / self.num_bits)) ** k


class DedupResult:
    def __init__(
        self,
        new_chunks: list[Chunk],
        exact_duplicates: int,
        bloom_false_positives: int,
    ):
        self.new_chunks = new_chunks
        self.exact_duplicates = exact_duplicates
        self.bloom_false_positives = bloom_false_positives


class Deduplicator:
    """Bloom pre-check on content_hash, exact confirmation against the Store."""

    def __init__(self, store: Store, capacity: int = 1_000_000, fpr: float = 0.01):
        self.store = store
        self.bloom = BloomFilter(capacity, fpr)
        for h in store.iter_content_hashes():
            self.bloom.add(h)

    def check(self, chunks: list[Chunk]) -> DedupResult:
        new: list[Chunk] = []
        exact_dups = 0
        bloom_fps = 0
        for c in chunks:
            h = str(c.meta["content_hash"])
            if self.bloom.might_contain(h):
                if self.store.has_content_hash(h):
                    exact_dups += 1
                    continue
                bloom_fps += 1
            self.bloom.add(h)
            new.append(c)
        return DedupResult(new, exact_dups, bloom_fps)
