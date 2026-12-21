from tracerag.config import Settings, get_settings


def test_defaults_load() -> None:
    s = get_settings()
    assert s.chunk_size == 512
    assert s.retrieve_k == 50
    assert s.rrf_k == 60
    assert s.hnsw.m == 16
    assert s.bm25.b == 0.75


def test_env_override(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("TRACERAG_CHUNK_SIZE", "256")
    monkeypatch.setenv("TRACERAG_HNSW__EF_SEARCH", "128")
    s = get_settings()
    assert s.chunk_size == 256
    assert s.hnsw.ef_search == 128


def test_settings_instance_direct() -> None:
    s = Settings()
    assert s.rerank_k == 5


def test_load_test_settings_default_off() -> None:
    s = Settings()
    assert s.benchmark_mode is False
    assert s.fake_llm_latency_ms == 0.0
    assert s.use_fakes_for_llm_only is False


def test_make_llm_fake_only_wires_latency() -> None:
    from tracerag.api.jobs import _make_llm
    from tracerag.generation.llm import FakeLLM

    llm = _make_llm(Settings(use_fakes_for_llm_only=True, fake_llm_latency_ms=123.0))
    assert isinstance(llm, FakeLLM)
    assert llm.latency_ms == 123.0
