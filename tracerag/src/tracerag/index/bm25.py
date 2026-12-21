"""BM25 keyword index with an inverted index (formula per DATA_STRUCTURES.md)."""

import json
import math
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from tracerag.index.topk import TopK

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    (
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
    )
)


def tokenize_query(text: str) -> list[str]:
    """Query terms under the SERVED config (stopwords on, stemming off).

    Routers use this to ask shards for the global df of the exact terms the
    shard's BM25Index will tokenize the query into.
    """
    toks = _TOKEN_RE.findall(text.lower())
    return [t for t in toks if t not in _STOPWORDS]


@dataclass(frozen=True)
class GlobalStats:
    """Collection stats of the WHOLE corpus (all shards merged).

    Cross-shard BM25 scores are only comparable when every shard computes idf
    and avgdl from these global values instead of its local slice.
    """

    n: int
    avgdl: float
    df: dict[str, int] = field(default_factory=dict)


class BM25Index:
    def __init__(
        self,
        k1: float = 1.2,
        b: float = 0.75,
        use_stopwords: bool = True,
        use_stemming: bool = False,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.use_stopwords = use_stopwords
        self.use_stemming = use_stemming
        self._postings: dict[str, list[tuple[int, int]]] = {}  # term -> [(doc_id, tf)]
        self._doc_len: dict[int, int] = {}
        self._N = 0
        self._total_len = 0

    def _tokenize(self, text: str) -> list[str]:
        toks = _TOKEN_RE.findall(text.lower())
        if self.use_stopwords:
            toks = [t for t in toks if t not in _STOPWORDS]
        if self.use_stemming:
            toks = [self._stem(t) for t in toks]
        return toks

    @staticmethod
    def _stem(tok: str) -> str:
        """Minimal suffix stripper (optional, off by default)."""
        for suf in ("ing", "ed", "es", "s"):
            if tok.endswith(suf) and len(tok) > len(suf) + 1:
                return tok[: -len(suf)]
        return tok

    def add(self, ids: Sequence[int], texts: Sequence[str]) -> None:
        for doc_id, text in zip(ids, texts, strict=True):
            if int(doc_id) in self._doc_len:
                raise ValueError(f"duplicate doc id {doc_id}")
            toks = self._tokenize(text)
            self._N += 1
            self._total_len += len(toks)
            self._doc_len[int(doc_id)] = len(toks)
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            for term, f in tf.items():
                self._postings.setdefault(term, []).append((int(doc_id), f))

    @property
    def avgdl(self) -> float:
        return self._total_len / self._N if self._N else 0.0

    def _idf(self, term: str) -> float:
        n = len(self._postings.get(term, []))
        return math.log(1.0 + (self._N - n + 0.5) / (n + 0.5))

    def _idf_global(self, term: str, gs: GlobalStats) -> float:
        df = gs.df.get(term, 0)
        return math.log(1.0 + (gs.n - df + 0.5) / (df + 0.5))

    def search(
        self, query: str, k: int, global_stats: GlobalStats | None = None
    ) -> list[tuple[int, float]]:
        """Top-k (doc_id, score). With global_stats (all shards merged), idf
        and avgdl come from the whole corpus so scores are comparable across
        shards; without it, scoring is exactly the single-index behavior."""
        if k <= 0 or self._N == 0:
            return []
        terms = self._tokenize(query)
        if not terms:
            return []
        avgdl = global_stats.avgdl if global_stats is not None else self.avgdl
        scores: dict[int, float] = defaultdict(float)
        for term in terms:
            if global_stats is not None:
                idf = self._idf_global(term, global_stats)
            else:
                idf = self._idf(term)
            for doc_id, tf in self._postings.get(term, []):
                dl = self._doc_len[doc_id]
                scores[doc_id] += (
                    idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / avgdl))
                )
        tk = TopK(k)
        for doc_id, s in scores.items():
            tk.push(s, doc_id)
        return tk.results()

    def collection_stats(self, terms: list[str]) -> dict[str, object]:
        """Local slice stats (n, avgdl, df per requested term) for routers."""
        return {
            "n": self._N,
            "avgdl": self.avgdl,
            "df": {t: len(self._postings.get(t, [])) for t in terms},
        }

    def save(self, path: str) -> None:
        data = {
            "k1": self.k1,
            "b": self.b,
            "use_stopwords": self.use_stopwords,
            "use_stemming": self.use_stemming,
            "doc_len": self._doc_len,
            "total_len": self._total_len,
            "postings": {t: ns for t, ns in self._postings.items()},
        }
        with open(f"{path}.json", "w") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: str) -> "BM25Index":
        with open(f"{path}.json") as f:
            data = json.load(f)
        idx = cls(
            k1=data["k1"],
            b=data["b"],
            use_stopwords=data["use_stopwords"],
            use_stemming=data["use_stemming"],
        )
        idx._doc_len = {int(d): int(n) for d, n in data["doc_len"].items()}
        idx._total_len = int(data["total_len"])
        idx._N = len(idx._doc_len)
        idx._postings = {
            t: [(int(d), int(tf)) for d, tf in ns] for t, ns in data["postings"].items()
        }
        return idx
