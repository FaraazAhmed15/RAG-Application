import pytest

from tracerag.config import Settings
from tracerag.generation.llm import (
    FakeLLM,
    LLMUnavailable,
    OllamaLLM,
    _run_with_retries,
    get_llm,
)


class TestRunWithRetries:
    def test_success_first_try(self) -> None:
        sleeps: list[float] = []
        res, n = _run_with_retries(lambda: "ok", retries=2, base_backoff=0.5, sleep=sleeps.append)
        assert res == "ok" and n == 1 and sleeps == []

    def test_transient_then_success(self) -> None:
        sleeps: list[float] = []
        state = {"n": 0}

        def flaky() -> str:
            state["n"] += 1
            if state["n"] == 1:
                raise TimeoutError("t")
            if state["n"] == 2:
                raise ConnectionError("c")
            return "ok"

        res, n = _run_with_retries(flaky, retries=2, base_backoff=0.5, sleep=sleeps.append)
        assert res == "ok" and n == 3 and sleeps == [0.5, 1.0]  # exponential backoff

    def test_persistent_failure_raises_unavailable(self) -> None:
        sleeps: list[float] = []

        def always_timeout() -> str:
            raise TimeoutError("t")

        with pytest.raises(LLMUnavailable) as exc:
            _run_with_retries(
                always_timeout,
                retries=2,
                base_backoff=0.5,
                sleep=sleeps.append,
            )
        assert sleeps == [0.5, 1.0]  # 3 attempts, backoff between retries, no real sleeping
        assert "timed out or unreachable" in str(exc.value)

    def test_no_secrets_in_error(self) -> None:
        def boom() -> str:
            raise ConnectionError("fail with prompt: sk-secret-key and more")

        with pytest.raises(LLMUnavailable) as exc:
            _run_with_retries(boom, retries=1, base_backoff=0.1, sleep=lambda s: None)
        assert "sk-secret-key" not in str(exc.value)


class TestFakeLLM:
    def test_scripted_output_and_accounting(self) -> None:
        llm = FakeLLM(outputs=["a four word reply"], tokens_in=10, tokens_out=4, cost_per_1k=0.5)
        res = llm.generate("hello")
        assert res.text == "a four word reply"
        assert (res.tokens_in, res.tokens_out) == (10, 4)
        assert res.cost == pytest.approx(14 / 1000 * 0.5)
        assert res.latency_ms >= 0
        assert llm.prompts == ["hello"]

    def test_scripted_rotation(self) -> None:
        llm = FakeLLM(outputs=["one", "two"])
        assert llm.generate("p").text == "one"
        assert llm.generate("p").text == "two"

    def test_simulated_error_raises(self) -> None:
        llm = FakeLLM(outputs=["ok"], errors=[TimeoutError("transient")])
        with pytest.raises(LLMUnavailable):
            llm.generate("q")
        assert llm.failed_calls == 1

    def test_persistent_error_raises(self) -> None:
        llm = FakeLLM(outputs=["ok"], errors=[TimeoutError("x"), ConnectionError("y")])
        with pytest.raises(LLMUnavailable):
            llm.generate("q")
        assert llm.failed_calls == 1  # one scripted error consumed per call


class TestOllamaLLM:
    def test_transport_and_accounting(self) -> None:
        calls: list[dict] = []

        def fake_post(url: str, payload: dict, timeout: float) -> dict:
            calls.append({"url": url, "payload": payload, "timeout": timeout})
            return {"response": "hi", "prompt_eval_count": 5, "eval_count": 2}

        llm = OllamaLLM(model="m", base_url="http://localhost:11434", post=fake_post)
        res = llm.generate("prompt text")
        assert res.text == "hi" and (res.tokens_in, res.tokens_out) == (5, 2)
        assert res.latency_ms >= 0
        assert calls[0]["url"].endswith("/api/generate")
        assert calls[0]["payload"]["model"] == "m"
        assert calls[0]["timeout"] == pytest.approx(30.0)

    def test_transient_retry_then_unavailable(self) -> None:
        n = {"c": 0}
        sleeps: list[float] = []

        def flaky(url: str, payload: dict, timeout: float) -> dict:
            n["c"] += 1
            raise TimeoutError("boom")

        llm = OllamaLLM(model="m", post=flaky, sleep=sleeps.append)
        with pytest.raises(LLMUnavailable):
            llm.generate("q")
        assert n["c"] == 3 and sleeps == [0.5, 1.0]


class TestProviderSelection:
    def test_settings_select_provider_and_model(self) -> None:
        s = Settings(llm_name="llama3.2")
        llm = get_llm(s, base_url="http://x")
        assert isinstance(llm, OllamaLLM) and llm.model == "llama3.2"

    def test_unknown_provider_raises(self) -> None:
        with pytest.raises(ValueError, match="provider"):
            get_llm(Settings(llm_name="gpt-4o-mini"))


def test_fake_llm_simulated_latency() -> None:
    slept: list[float] = []
    llm = FakeLLM(outputs=["ok"], latency_ms=250.0, sleep=slept.append)
    result = llm.generate("prompt")
    assert slept == [0.25]
    assert result.text == "ok"
