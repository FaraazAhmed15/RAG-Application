"""Server lifecycle for load tests: uvicorn subprocess + psutil sampling.

The server ALWAYS runs with the load-test env: fake LLM only (never a paid
call), benchmark mode (per-key rate limiting off; the API logs a loud warning
at startup), simulated FakeLLM latency.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import psutil

HEALTH_TIMEOUT_S = 300  # embedding + reranker weights load at startup
SAMPLE_INTERVAL_S = 2.0


class ServerSampler:
    """Samples CPU% (system-normalized) and RSS (MB) of a process tree."""

    def __init__(self, pid: int) -> None:
        self._proc = psutil.Process(pid)
        self._samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        for p in self._procs():
            p.cpu_percent()  # prime the counter (first call always returns 0)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _procs(self) -> list[psutil.Process]:
        try:
            return [self._proc, *self._proc.children(recursive=True)]
        except psutil.Error:
            return [self._proc]

    def _loop(self) -> None:
        cores = float(psutil.cpu_count() or 1)
        while not self._stop.wait(SAMPLE_INTERVAL_S):
            procs = self._procs()
            cpu = sum(p.cpu_percent() for p in procs) / cores
            rss = sum(p.memory_info().rss for p in procs) / (1024 * 1024)
            self._samples.append((cpu, rss))

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=SAMPLE_INTERVAL_S * 2)
        if not self._samples:
            return {"cpu_mean": 0.0, "cpu_max": 0.0, "rss_max_mb": 0.0}
        cpus = [s[0] for s in self._samples]
        rss = [s[1] for s in self._samples]
        return {
            "cpu_mean": sum(cpus) / len(cpus),
            "cpu_max": max(cpus),
            "rss_max_mb": max(rss),
        }


def wait_health(url: str, timeout_s: int = HEALTH_TIMEOUT_S) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2) as resp:  # noqa: S310
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            time.sleep(1.0)
    raise RuntimeError(f"server did not become healthy within {timeout_s}s: {url}/health")


def start_server(
    host: str, port: int, workers: int, latency_ms: float, api_key: str, log_path: Path
) -> subprocess.Popen[bytes]:
    """Launch uvicorn with the load-test env (fake LLM, benchmark mode)."""
    env = dict(os.environ)
    env.update(
        {
            "TRACERAG_BENCHMARK_MODE": "true",  # per-key rate limiting OFF (loud server warning)
            "TRACERAG_USE_FAKES_FOR_LLM_ONLY": "true",  # never a paid LLM call
            "TRACERAG_FAKE_LLM_LATENCY_MS": str(latency_ms),
            "TRACERAG_API_KEYS": api_key,
        }
    )
    if os.environ.get("TRACERAG_LOAD_FULL_FAKES") == "true":
        # Escape hatch for environments where the real embedder is unusable
        # (e.g. broken torch install): swap USE_FAKES_FOR_LLM_ONLY for full
        # fakes so the server starts with FakeEmbedder/FakeReranker instead
        # of crashing at startup. Results then measure API + retrieval +
        # fusion + rerank + simulated-LLM latency overhead ONLY (no real
        # embedding compute); report numbers with that caveat.
        env["TRACERAG_USE_FAKES"] = "true"
        env.pop("TRACERAG_USE_FAKES_FOR_LLM_ONLY", None)
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "tracerag.api.main:app",
        "--host",
        host,
        "--port",
        str(port),
        "--workers",
        str(workers),
        "--log-level",
        "warning",
    ]
    return subprocess.Popen(cmd, stdout=open(log_path, "ab"), stderr=subprocess.STDOUT, env=env)


def stop_server(proc: subprocess.Popen[bytes]) -> None:
    """Terminate the uvicorn process tree (master + workers)."""
    try:
        parent = psutil.Process(proc.pid)
        kids = parent.children(recursive=True)
        for p in [parent, *kids]:
            p.terminate()
        _, alive = psutil.wait_procs([parent, *kids], timeout=10)
        for p in alive:
            p.kill()
    except psutil.Error:
        proc.terminate()
        proc.wait(timeout=10)
