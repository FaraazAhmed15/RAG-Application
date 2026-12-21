"""LLM layer: provider behind the LLM protocol, timeouts + retries, FakeLLM for tests."""

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from tracerag.config import Settings
from tracerag.types import LLMResult

DEFAULT_TIMEOUT_S = float(os.environ.get("TRACERAG_LLM_TIMEOUT_S", "30"))
RETRIES = 2
BASE_BACKOFF_S = 0.5


class LLMUnavailable(Exception):
    """Raised after all retries on transient errors are exhausted."""


def _run_with_retries(
    fn: Callable[[], Any],
    retries: int,
    base_backoff: float,
    sleep: Callable[[float], None],
) -> tuple[Any, int]:
    """Run fn; retry on TimeoutError/ConnectionError with exponential backoff.

    Returns (result, attempts_used). Raises LLMUnavailable after retries+1 tries.
    """
    attempts = 0
    while True:
        attempts += 1
        try:
            return fn(), attempts
        except (TimeoutError, ConnectionError, urllib.error.URLError) as exc:
            if attempts > retries:
                # never include prompt/response content in the error
                raise LLMUnavailable(
                    f"LLM timed out or unreachable after {attempts} attempts: {type(exc).__name__}"
                ) from exc
            sleep(base_backoff * (2 ** (attempts - 1)))


class FakeLLM:
    """Scripted LLM for tests: no network, injectable errors, full accounting."""

    def __init__(
        self,
        outputs: list[str],
        tokens_in: int = 10,
        tokens_out: int = 4,
        cost_per_1k: float = 0.0,
        errors: list[Exception] | None = None,
        latency_ms: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.outputs = outputs
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.cost_per_1k = cost_per_1k
        self.errors = list(errors or [])
        self.latency_ms = latency_ms  # Phase 6D: simulated LLM latency (load tests)
        self._sleep = sleep
        self.prompts: list[str] = []
        self.failed_calls = 0
        self._i = 0

    def generate(self, prompt: str, **kw: object) -> LLMResult:
        self.prompts.append(prompt)
        if self._i < len(self.errors):
            err = self.errors[self._i]
            self._i += 1
            self.failed_calls += 1
            raise LLMUnavailable(f"simulated failure: {type(err).__name__}")
        if self.latency_ms:
            self._sleep(self.latency_ms / 1000.0)
        text = self.outputs[min(self._i, len(self.outputs) - 1)]
        self._i += 1
        tokens = self.tokens_in + self.tokens_out
        return LLMResult(
            text=text,
            tokens_in=self.tokens_in,
            tokens_out=self.tokens_out,
            cost=tokens / 1000 * self.cost_per_1k,
            latency_ms=0.0,
        )


class OllamaLLM:
    """Local Ollama provider via stdlib urllib (no extra dependency).

    `post` is injectable for tests; default performs the real HTTP call.
    """

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        timeout_s: float = DEFAULT_TIMEOUT_S,
        retries: int = RETRIES,
        post: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.retries = retries
        self._post = post or self._http_post
        self._sleep = sleep

    def _http_post(self, url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            result: dict[str, Any] = json.loads(resp.read().decode())
            return result

    def generate(self, prompt: str, **kw: object) -> LLMResult:
        url = f"{self.base_url}/api/generate"
        payload: dict[str, Any] = {"model": self.model, "prompt": prompt, "stream": False}
        t0 = time.perf_counter()
        result, _attempts = _run_with_retries(
            lambda: self._post(url, payload, self.timeout_s),
            retries=self.retries,
            base_backoff=BASE_BACKOFF_S,
            sleep=self._sleep,
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        return LLMResult(
            text=str(result.get("response", "")),
            tokens_in=int(result.get("prompt_eval_count", 0)),
            tokens_out=int(result.get("eval_count", 0)),
            cost=0.0,  # local model
            latency_ms=latency_ms,
        )


# Providers with dedicated API clients can be added here; llm_name prefixes
# that are not Ollama-local models raise a clear error until then.
_KNOWN_NON_LOCAL_PREFIXES = ("gpt-", "o1", "claude", "gemini")


def get_llm(settings: Settings, base_url: str = "http://localhost:11434") -> Any:
    """Provider selection from Settings.llm_name."""
    name = settings.llm_name
    if any(name.startswith(p) for p in _KNOWN_NON_LOCAL_PREFIXES):
        raise ValueError(f"no API client registered for provider of {name!r}")
    return OllamaLLM(model=name, base_url=base_url)
