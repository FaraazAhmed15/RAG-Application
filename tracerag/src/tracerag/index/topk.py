"""Bounded min-heap top-k with stable tie-break by id."""

import heapq


class TopK:
    """Keep the k best (score, id) pairs; ties resolved by smaller id."""

    def __init__(self, k: int):
        self.k = k
        # min-heap keyed on (score, -id): top is the worst entry — lowest score,
        # and among equal scores the largest id (evicted first).
        self._heap: list[tuple[float, int]] = []

    def push(self, score: float, id: int) -> None:
        if self.k <= 0:
            return
        item = (score, -id)
        if len(self._heap) < self.k:
            heapq.heappush(self._heap, item)
        elif item > self._heap[0]:
            heapq.heapreplace(self._heap, item)

    def results(self) -> list[tuple[int, float]]:
        """Results sorted by score desc, ties by id asc."""
        return [
            (neg_id * -1, score)
            for score, neg_id in sorted(self._heap, key=lambda p: (-p[0], -p[1]))
        ]
