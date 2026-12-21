"""LRU cache: dict + hand-written doubly linked list, O(1) get/put, thread-safe."""

import hashlib
import threading


class _Node:
    __slots__ = ("key", "value", "prev", "next")

    prev: "_Node"
    next: "_Node"

    def __init__(self, key: object = None, value: object = None) -> None:
        self.key = key
        self.value = value
        self.prev = None  # type: ignore[assignment]
        self.next = None  # type: ignore[assignment]


class LRUCache:
    """get/put in O(1); evicts least-recently-used when over capacity."""

    def __init__(self, capacity: int = 128) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._map: dict[object, _Node] = {}
        self._lock = threading.Lock()
        self._head = _Node()  # sentinel: head.next is most recent
        self._tail = _Node()  # sentinel: tail.prev is least recent
        self._head.next = self._tail
        self._tail.prev = self._head
        self.hits = 0
        self.misses = 0

    def _unlink(self, node: _Node) -> None:
        node.prev.next = node.next
        node.next.prev = node.prev

    def _push_front(self, node: _Node) -> None:
        node.next = self._head.next
        node.prev = self._head
        self._head.next.prev = node
        self._head.next = node

    def get(self, key: object) -> object:
        with self._lock:
            node = self._map.get(key)
            if node is None:
                self.misses += 1
                return None
            self._unlink(node)
            self._push_front(node)
            self.hits += 1
            return node.value

    def put(self, key: object, value: object) -> None:
        with self._lock:
            node = self._map.get(key)
            if node is not None:
                node.value = value
                self._unlink(node)
                self._push_front(node)
                return
            node = _Node(key, value)
            self._map[key] = node
            self._push_front(node)
            if len(self._map) > self.capacity:
                lru = self._tail.prev
                self._unlink(lru)
                del self._map[lru.key]

    def __len__(self) -> int:
        with self._lock:
            return len(self._map)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


def cache_key(query: str, mode: str, k: int, index_version: str) -> str:
    """Stable key: hash of (normalized query, mode, k, index_version)."""
    normalized = " ".join(query.lower().split())
    raw = f"{normalized}|{mode}|{k}|{index_version}"
    return hashlib.sha256(raw.encode()).hexdigest()
