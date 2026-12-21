"""Scalability report generator (Phase 6F).

Reads measured result files and writes PNG charts to reports/scalability/:

- reports/index_bench/*/*/summary.csv  (python -m benchmarks.run_index --out ...)
- reports/load_matrix/<ts>/matrix.csv   (python -m benchmarks.load.run_matrix)
- reports/shard_bench/shard.csv         (python -m benchmarks.shard_bench)
- docs/OPTIMIZATION_LOG.md              (verification table, Phase 6B)

No invented numbers: a chart is skipped with a printed reason when its input
file is missing ("not measured"). Error bars are the min/max across runs
where the CSV records them (asymmetric around the median). Extrapolated rows
(status=extrapolated) would be drawn dashed and labeled; every point written
by these charts is measured.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

OUT_DIR = Path("reports/scalability")
INDEX_GLOB = "reports/index_bench/*/*/summary.csv"
LOAD_GLOB = "reports/load_matrix/*/matrix.csv"
SHARD_CSV = Path("reports/shard_bench/shard.csv")
OPTIMIZATION_LOG = Path("docs/OPTIMIZATION_LOG.md")

FAISS_GAP_CAPTION = (
    "our HNSW (pure Python + NumPy, single-threaded) vs faiss HNSW (C++, "
    "single-threaded via omp_set_num_threads(1)): the gap is language/runtime "
    "overhead in graph traversal, not the algorithm"
)


# -- parsing (pure; unit-tested) ----------------------------------------------


def parse_csv(text: str) -> list[dict[str, Any]]:
    """CSV text -> rows with best-effort numeric coercion ("" stays "")."""
    rows: list[dict[str, Any]] = []
    for raw in csv.DictReader(text.splitlines()):
        row: dict[str, Any] = {}
        for k, v in raw.items():
            if v is None or v == "":
                row[k] = v
            else:
                try:
                    row[k] = float(v)
                except ValueError:
                    row[k] = v
        rows.append(row)
    return rows


def load_rows(glob: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(".").glob(glob)):
        rows.extend(parse_csv(path.read_text(encoding="utf-8")))
    return rows


def base_index(label: str) -> str:
    """'hnsw@ef50' -> 'hnsw' (ef-less index labels stay unchanged)."""
    return label.split("@")[0]


def ef_of(label: str) -> int | None:
    m = re.search(r"@ef(\d+)$", label)
    return int(m.group(1)) if m else None


def latest_matrix_rows() -> list[dict[str, Any]]:
    paths = sorted(Path(".").glob(LOAD_GLOB))
    if not paths:
        return []
    return parse_csv(paths[-1].read_text(encoding="utf-8"))


def parse_optimization_log(text: str) -> list[dict[str, Any]]:
    """Verification-table rows: (version, build_s, p50_ms, recall@10).

    Only the '## Verification' table rows match: `| baseline | 61.6 | 0.666 | 0.9915 |`
    and `| final | 40.9 | 0.672 | 0.9915 |` (other tables have a non-numeric 2nd column).
    """
    out: list[dict[str, Any]] = []
    for line in text.splitlines():
        m = re.match(r"\|\s*(\w+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", line)
        if m and m.group(1) in ("baseline", "final"):
            out.append(
                {
                    "version": m.group(1),
                    "build_s": float(m.group(2)),
                    "p50_ms": float(m.group(3)),
                    "recall": float(m.group(4)),
                }
            )
    return out


def speedup_at_recall(
    rows: list[dict[str, Any]], threshold: float = 0.95
) -> list[tuple[int, float]]:
    """(n, brute_p50/hnsw_p50) for the fastest hnsw row meeting the recall goal."""
    by_n: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        by_n.setdefault(int(r["n"]), []).append(r)
    out: list[tuple[int, float]] = []
    for n, rs in sorted(by_n.items()):
        brute = [r for r in rs if base_index(str(r["index"])) == "brute"]
        hnsw = [
            r
            for r in rs
            if base_index(str(r["index"])) == "hnsw" and float(r.get("recall") or 0) >= threshold
        ]
        if not brute or not hnsw:
            continue
        fastest = min(hnsw, key=lambda r: float(r["latency_p50_ms"]))
        out.append((n, float(brute[0]["latency_p50_ms"]) / float(fastest["latency_p50_ms"])))
    return out


def _err(r: dict[str, Any], median: str, lo: str, hi: str) -> tuple[float, float] | None:
    """(below, above) error around the median, from the min/max columns."""
    try:
        v, mn, mx = float(r[median]), float(r[lo]), float(r[hi])
    except (KeyError, TypeError, ValueError):
        return None
    return max(0.0, v - mn), max(0.0, mx - v)


# -- charts (matplotlib is a dev dependency; lazy Agg import) -----------------


def _plt() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save(fig: Any, name: str) -> str:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    fig.savefig(path, dpi=150)
    return str(path)


def _tradeoff_ns(data: list[dict[str, Any]]) -> list[int]:
    """Dataset sizes that actually have an ef sweep (>= 2 recall points)."""
    ns: list[int] = []
    for n in sorted({int(r["n"]) for r in data}):
        recs = {
            float(r["recall"])
            for r in data
            if int(r["n"]) == n and base_index(str(r["index"])) == "hnsw"
        }
        if len(recs) >= 2:
            ns.append(n)
    return ns


def chart_tradeoff(rows: list[dict[str, Any]]) -> str | None:
    """recall@10 vs p95 latency: one line per index, one panel per dataset size."""
    data = [r for r in rows if r.get("recall") not in (None, "") and r.get("latency_p95_ms") != ""]
    ns = _tradeoff_ns(data)
    if not ns:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, len(ns), figsize=(4.2 * len(ns), 3.6), squeeze=False)
    for ax, n in zip(axes[0], ns, strict=True):
        for index in sorted({base_index(str(r["index"])) for r in data if int(r["n"]) == n}):
            pts = sorted(
                (
                    float(r["recall"]),
                    float(r["latency_p95_ms"]),
                    _err(r, "recall", "recall_min", "recall_max"),
                )
                for r in data
                if int(r["n"]) == n and base_index(str(r["index"])) == index
            )
            xs, ys, errs = zip(*pts, strict=True)
            err = ([e[0] if e else 0.0 for e in errs], [e[1] if e else 0.0 for e in errs])
            if any(err[0]) or any(err[1]):
                ax.errorbar(xs, ys, xerr=err, marker="o", capsize=2, label=index)
            else:
                ax.plot(xs, ys, marker="o", label=index)
        ax.set_xlabel("recall@10 (x-error: min/max across runs)")
        ax.set_ylabel("p95 latency (ms)")
        ax.set_title(f"n = {n}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("ANN trade-off: recall@10 vs p95 latency (measured)", fontsize=10)
    fig.tight_layout()
    return _save(fig, "tradeoff_recall_latency.png")


def chart_scaling(rows: list[dict[str, Any]], field: str, ylabel: str, name: str) -> str | None:
    """log-log build time / peak RAM vs n at ef=50; extrapolated rows dashed."""
    data = [r for r in rows if ef_of(str(r["index"])) == 50 and r.get(field) not in (None, "")]
    if not data:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    for index in sorted({base_index(str(r["index"])) for r in data}):
        pts = sorted(
            (
                int(r["n"]),
                float(r[field]),
                _err(r, field, f"{field}_min", f"{field}_max"),
                str(r.get("status", "ok")),
            )
            for r in data
            if base_index(str(r["index"])) == index
        )
        solid = [p[:3] for p in pts if p[3] != "extrapolated"]
        dashed = [p[:3] for p in pts if p[3] == "extrapolated"]
        if solid:
            xs, ys, errs = zip(*solid, strict=True)
            err = ([e[0] if e else 0.0 for e in errs], [e[1] if e else 0.0 for e in errs])
            ax.errorbar(xs, ys, yerr=err, marker="o", capsize=2, label=index)
        if dashed:
            xs, ys, _ = zip(*dashed, strict=True)
            ax.plot(xs, ys, marker="o", linestyle="--", label=f"{index} (extrapolated)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("n vectors (log)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} vs n (log-log, measured; y-error: min/max across runs)", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, name)


def chart_speedup(rows: list[dict[str, Any]]) -> str | None:
    pts = speedup_at_recall(rows)
    if not pts:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    ns, vals = zip(*pts, strict=True)
    ax.bar([str(n) for n in ns], vals, color="#2a6f97")
    ax.axhline(1.0, color="gray", lw=1, ls=":")
    ax.set_xlabel("n vectors")
    ax.set_ylabel("brute p50 / hnsw p50 (x)")
    ax.set_title("Our HNSW speedup over brute force at recall@10 >= 0.95", fontsize=10)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.05, f"{v:.1f}x", ha="center", fontsize=9)
    fig.tight_layout()
    return _save(fig, "speedup_vs_brute.png")


def chart_hnsw_vs_faiss(rows: list[dict[str, Any]]) -> str | None:
    data = [r for r in rows if ef_of(str(r["index"])) == 50]
    have = {base_index(str(r["index"])) for r in data}
    if "hnsw" not in have or "faiss_hnsw" not in have:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))
    for ax, field, ylabel in (
        (axes[0], "latency_p50_ms", "query p50 (ms)"),
        (axes[1], "build_seconds", "build time (s)"),
    ):
        ns = sorted({int(r["n"]) for r in data})
        width = 0.38
        for index, color in (
            ("hnsw", "#2a6f97"),
            ("faiss_hnsw", "#bc4749"),
        ):
            vals = []
            for n in ns:
                rs = [
                    float(r[field])
                    for r in data
                    if int(r["n"]) == n and base_index(str(r["index"])) == index
                ]
                vals.append(rs[0] if rs else float("nan"))
            ax.bar([str(n) for n in ns], vals, width=width, color=color, label=index)
        ax.set_xlabel("n vectors")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8)
    fig.suptitle(FAISS_GAP_CAPTION, fontsize=8)
    fig.tight_layout()
    return _save(fig, "hnsw_vs_faiss.png")


def chart_optimization(text: str) -> str | None:
    rows = parse_optimization_log(text)
    if not rows:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    labels = [r["version"] for r in rows]
    for ax, field, ylabel, fmt in (
        (axes[0], "build_s", "build time (s)", "{:.1f}s"),
        (axes[1], "p50_ms", "query p50 (ms)", "{:.3f}ms"),
    ):
        vals = [r[field] for r in rows]
        ax.bar(labels, vals, color=["#999999", "#2a6f97"][: len(vals)])
        for i, v in enumerate(vals):
            ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=9)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, axis="y")
        ax.set_title(f"recall@10 = {rows[0]['recall']:.4f} (unchanged)", fontsize=9)
    fig.suptitle("HNSW before/after optimization (docs/OPTIMIZATION_LOG.md)", fontsize=10)
    fig.tight_layout()
    return _save(fig, "optimization_before_after.png")


def chart_load(matrix: list[dict[str, Any]]) -> list[str]:
    if not matrix:
        return []
    written = []
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharex=True)
    base_w = min(int(r["workers"]) for r in matrix)
    for w in sorted({int(r["workers"]) for r in matrix}):
        for cls, color in (("cold", "#bc4749"), ("warm", "#2a6f97")):
            pts = sorted(
                (int(r["users"]), r["rps"], r["p95_ms"])
                for r in matrix
                if int(r["workers"]) == w and str(r["user_class"]) == cls
            )
            if not pts:
                continue
            xs = [p[0] for p in pts]
            style = "-" if w == base_w else "--"
            axes[0].plot(
                xs,
                [p[1] for p in pts],
                marker="o",
                linestyle=style,
                color=color,
                label=f"{cls}, workers={w}",
            )
            axes[1].plot(
                xs,
                [p[2] for p in pts],
                marker="o",
                linestyle=style,
                color=color,
                label=f"{cls}, workers={w}",
            )
    axes[0].set_xlabel("concurrent users")
    axes[0].set_ylabel("throughput (req/s)")
    axes[1].set_xlabel("concurrent users")
    axes[1].set_ylabel("p95 latency (ms)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Load test: throughput and p95 vs users (cold vs warm cache)", fontsize=10)
    fig.tight_layout()
    written.append(_save(fig, "load_throughput_p95.png"))

    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    for cls in sorted({str(r["user_class"]) for r in matrix}):
        xs = sorted({int(r["workers"]) for r in matrix})
        ys = [
            max(
                float(r["rss_max_mb"])
                for r in matrix
                if int(r["workers"]) == w and str(r["user_class"]) == cls
            )
            for w in xs
        ]
        ax.plot([str(x) for x in xs], ys, marker="o", label=cls)
    ax.set_xlabel("uvicorn workers")
    ax.set_ylabel("server tree RSS max (MB)")
    ax.set_title("RAM vs worker count (max across user counts)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    written.append(_save(fig, "load_ram_workers.png"))
    return written


def chart_shard(rows: list[dict[str, Any]]) -> str | None:
    if not rows:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9))
    ns = [str(int(r["n_shards"])) for r in rows]
    axes[0].bar(ns, [float(r["recall"]) for r in rows], color="#2a6f97")
    axes[0].axhline(1.0, color="gray", lw=1, ls=":")
    axes[0].set_ylim(min(0.9, min(float(r["recall"]) for r in rows) - 0.02), 1.01)
    axes[0].set_xlabel("n shards")
    axes[0].set_ylabel("recall@10 vs unsharded")
    axes[0].set_title("sharded recall vs unsharded", fontsize=9)
    for i, r in enumerate(rows):
        axes[0].text(
            i, float(r["recall"]), f"{float(r['recall']):.4f}", ha="center", va="bottom", fontsize=8
        )
    axes[1].bar(ns, [float(r["per_shard_rss_mb"]) for r in rows], color="#bc4749")
    axes[1].set_xlabel("n shards")
    axes[1].set_ylabel("RSS per shard (MB)")
    axes[1].set_title("memory per shard", fontsize=9)
    fig.suptitle("Sharding: 1 vs 2 shards (reports/shard_bench/shard.csv)", fontsize=10)
    fig.tight_layout()
    return _save(fig, "sharding.png")


def main() -> int:
    index_rows = load_rows(INDEX_GLOB)
    matrix = latest_matrix_rows()
    shard = parse_csv(SHARD_CSV.read_text(encoding="utf-8")) if SHARD_CSV.exists() else []
    log = OPTIMIZATION_LOG.read_text(encoding="utf-8") if OPTIMIZATION_LOG.exists() else ""

    written: list[str] = []
    missing: list[str] = []

    def track(name: str, chart: str | None, needs: str) -> None:
        if chart:
            written.append(chart)
        else:
            missing.append(f"{name} (not measured: {needs})")

    track("tradeoff", chart_tradeoff(index_rows), "index_bench summary.csv with an ef sweep")
    track(
        "build_vs_n",
        chart_scaling(index_rows, "build_seconds", "build time (s)", "build_vs_n.png"),
        "index_bench summary.csv",
    )
    track(
        "ram_vs_n",
        chart_scaling(index_rows, "build_peak_rss_mb", "build peak RSS (MB)", "ram_vs_n.png"),
        "index_bench summary.csv",
    )
    track("speedup", chart_speedup(index_rows), "hnsw row with recall >= 0.95")
    track("hnsw_vs_faiss", chart_hnsw_vs_faiss(index_rows), "faiss_hnsw rows")
    track("optimization", chart_optimization(log), "OPTIMIZATION_LOG.md verification table")
    if matrix:
        written.extend(chart_load(matrix))
    else:
        missing.append("load charts (not measured: no reports/load_matrix/*/matrix.csv)")
    track("sharding", chart_shard(shard), "reports/shard_bench/shard.csv")
    print("int8 quantization: not measured (no float32-vs-int8 result file exists)")
    for p in written:
        print(f"wrote {p}")
    for m in missing:
        print(m)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
