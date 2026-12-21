"""Phase 5B tests: background jobs, ingest/eval endpoints, safe index swap."""

import concurrent.futures
import hashlib
import json
import time

import pytest
from fastapi.testclient import TestClient

from tests.api.test_main import AUTH, CHUNKS, TEXTS, _make_store
from tracerag.api.jobs import JobStore
from tracerag.api.main import create_app
from tracerag.config import Settings
from tracerag.generation.llm import FakeLLM
from tracerag.index.bm25 import BM25Index
from tracerag.index.brute import BruteForceIndex
from tracerag.index.embedder import FakeEmbedder
from tracerag.index.persist import IndexBundle

DOC_TEXT = (
    "Paris is the capital of France.\nBerlin is the capital of Germany.\n"
    "The fox runs fast in the forest.\nDogs are loyal animals.\n"
    "Rome was the center of an empire.\nTokyo is a huge city in Japan."
)
NEW_DOC = "Quantum entanglement links particles across distance. Meow cats purr loudly."


def _vid(chunk_id: str) -> int:
    return int(hashlib.sha256(chunk_id.encode()).hexdigest()[:15], 16)


def _settings(tmp, **kw) -> Settings:
    base = dict(
        use_fakes=True,
        api_keys="key-one",
        api_rate_rpm=1000000.0,
        api_rate_burst=10000,
        db_path=str(tmp / "app.db"),
        index_dir=str(tmp / "index"),
        upload_dir=str(tmp / "uploads"),
        ingest_allow_dir=str(tmp / "uploads"),
        golden_path=str(tmp / "golden.jsonl"),
        eval_index_dir=str(tmp / "eval_indexes"),
        min_evidence_score=0.5,
    )
    base.update(kw)
    return Settings(**base)


def _bundle(settings: Settings) -> None:
    emb = FakeEmbedder(dim=8)
    vi = BruteForceIndex()
    vi.add([_vid(c.id) for c in CHUNKS], emb.embed(TEXTS))
    bm = BM25Index()
    bm.add([_vid(c.id) for c in CHUNKS], TEXTS)
    IndexBundle.save(
        settings.index_dir,
        vector_index=vi,
        keyword_index=bm,
        embedding_model=settings.embedding_model,
    )


def make_client(tmp, llm=None, ingest_stack=None, **kw):
    settings = _settings(tmp, **kw)
    _bundle(settings)
    _make_store(settings.db_path)
    overrides: dict = {}
    if llm:
        overrides["llm"] = llm
    if ingest_stack:
        overrides.update(ingest_stack)
    app = create_app(settings, overrides=overrides or None)
    return TestClient(app), settings


def wait_job(client, job_id: str, timeout_s: float = 20.0) -> dict:
    for _ in range(int(timeout_s * 10)):
        r = client.get(f"/ingest/{job_id}", headers=AUTH)
        assert r.status_code == 200
        d = r.json()
        if d["status"] in {"succeeded", "failed"}:
            return d
        time.sleep(0.1)
    pytest.fail("job did not finish in time")


def _upload(client, name: str, content: bytes | str):
    return client.post(
        "/ingest",
        files={"file": (name, content.encode() if isinstance(content, str) else content)},
        headers=AUTH,
    )


def _path_ingest(client, path: str):
    return client.post("/ingest", data={"path": path}, headers=AUTH)


class TestIngestJobLifecycle:
    def test_upload_ingest_succeeds_and_swaps_index(self, tmp_path) -> None:
        client, settings = make_client(tmp_path, llm=FakeLLM(outputs=["x [1]"]))
        with client:
            v1 = client.get("/health").json()["index_version"]
            r = _upload(client, "newdoc.md", NEW_DOC)
            assert r.status_code == 202
            assert r.json()["status"] == "queued"
            job = wait_job(client, r.json()["job_id"])
            assert job["status"] == "succeeded"
            rep = job["result"]
            assert rep["files_ok"] == 1 and rep["chunks_added"] > 0
            assert rep["index_version"] != v1
            assert client.get("/health").json()["index_version"] == rep["index_version"]

    def test_allowlisted_path_ingest(self, tmp_path) -> None:
        client, settings = make_client(tmp_path, llm=FakeLLM(outputs=["x [1]"]))
        p = tmp_path / "uploads" / "allow.md"
        p.parent.mkdir()
        p.write_text(NEW_DOC)
        with client:
            job = wait_job(client, _path_ingest(client, str(p)).json()["job_id"])
        assert job["status"] == "succeeded" and job["result"]["files_ok"] == 1

    def test_path_traversal_rejected(self, tmp_path) -> None:
        client, _s = make_client(tmp_path)
        with client:
            for target in ("../../etc/passwd", "/etc/passwd", str(tmp_path / "index") + "/x"):
                r = _path_ingest(client, target)
            assert r.status_code == 400
            assert r.json()["error"]["code"] == "invalid_input"
            r2 = _path_ingest(client, "../../etc/passwd")
        assert r2.status_code == 400
        assert (
            "allowlist" in r2.json()["error"]["message"].lower()
            or r2.json()["error"]["code"] == "invalid_input"
        )

    def test_wrong_type_rejected(self, tmp_path) -> None:
        client, _s = make_client(tmp_path)
        with client:
            r = _upload(client, "evil.exe", "MZ\x90\x00binary")
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "invalid_input"

    def test_oversized_upload_rejected(self, tmp_path) -> None:
        client, _s = make_client(tmp_path, max_upload_bytes=100)
        with client:
            r = _upload(client, "big.md", "x" * 500)
        assert r.status_code == 400

    def test_no_body_rejected(self, tmp_path) -> None:
        client, _s = make_client(tmp_path)
        with client:
            r = client.post("/ingest", headers=AUTH)
        assert r.status_code == 400

    def test_failed_ingest_leaves_index_untouched(self, tmp_path) -> None:
        client, settings = make_client(tmp_path, llm=FakeLLM(outputs=["x [1]"]))
        with client:
            v1 = client.get("/health").json()["index_version"]
            # unparseable .pdf -> files_failed, no swap
            job = wait_job(
                client, _upload(client, "broken.pdf", b"not a real pdf").json()["job_id"]
            )
            assert job["status"] == "failed"  # all files failed -> job failed, no swap
            assert job["error"]
            assert client.get("/health").json()["index_version"] == v1


class TestInterruptedRecovery:
    def test_running_job_marked_failed_on_restart(self, tmp_path) -> None:
        settings = _settings(tmp_path)
        _bundle(settings)
        _make_store(settings.db_path)
        js = JobStore(settings.db_path)
        js.create("stuck-job", "ingest")
        js.set_status("stuck-job", "running")
        app = create_app(settings)
        with TestClient(app) as client:
            r = client.get("/ingest/stuck-job", headers=AUTH)
        assert r.status_code == 200
        d = r.json()
        assert d["status"] == "failed"
        assert "interrupted" in (d["error"] or "")


class TestEvalEndpoints:
    def _golden(self, tmp_path, source: str) -> None:
        quote = "Paris is the capital of France."
        items = [
            {
                "id": "g1",
                "question": "What is the capital of France?",
                "answer": "Paris",
                "type": "factoid",
                "split": "dev",
                "evidence": [{"source": source, "start": 0, "end": len(quote), "text": quote}],
            },
            {
                "id": "g2",
                "question": "What is the largest planet?",
                "answer": "unknown",
                "type": "unanswerable",
                "split": "dev",
                "evidence": [],
            },
        ]
        (tmp_path / "golden.jsonl").write_text(
            "\n".join(json.dumps(i) for i in items), encoding="utf-8"
        )

    def test_eval_run_via_fakes(self, tmp_path) -> None:
        client, settings = make_client(
            tmp_path, llm=FakeLLM(outputs=["Paris is the capital of France [1]."])
        )
        src = tmp_path / "uploads" / "eval.md"
        src.parent.mkdir()
        src.write_text(DOC_TEXT)
        self._golden(tmp_path, str(src))
        with client:
            job = wait_job(client, _path_ingest(client, str(src)).json()["job_id"])
            assert job["status"] == "succeeded"
            r = client.post("/eval/run", json={"split": "dev"}, headers=AUTH)
            assert r.status_code == 202
            job = wait_job(client, r.json()["job_id"], timeout_s=30)
        assert job["status"] == "succeeded", job
        run_id = job["result"]["run_id"]
        r = client.get(f"/eval/{run_id}", headers=AUTH)
        assert r.status_code == 200
        d = r.json()
        assert d["run_id"] == run_id
        assert "recall@10" in d["aggregates"]
        assert "failure_breakdown" in d["aggregates"]
        assert d["per_type"] and d["config"]["mode"] == "hybrid"

    def test_test_split_requires_confirm(self, tmp_path) -> None:
        client, _s = make_client(tmp_path, llm=FakeLLM(outputs=["x [1]"]))
        with client:
            r = client.post("/eval/run", json={"split": "test"}, headers=AUTH)
        assert r.status_code == 400
        assert "confirm" in r.json()["error"]["message"].lower()

    def test_eval_unknown_run_404(self, tmp_path) -> None:
        client, _s = make_client(tmp_path)
        with client:
            r = client.get("/eval/nope", headers=AUTH)
        assert r.status_code == 404

    def test_failed_eval_job_records_error(self, tmp_path) -> None:
        client, _s = make_client(tmp_path, golden_path=str(tmp_path / "missing.jsonl"))
        with client:
            job = wait_job(
                client,
                client.post("/eval/run", json={"split": "dev"}, headers=AUTH).json()["job_id"],
            )
        assert job["status"] == "failed"
        assert "Golden" in (job["error"] or "") or job["error"]


class TestSafeSwap:
    def test_swap_during_concurrent_queries(self, tmp_path) -> None:
        client, _s = make_client(
            tmp_path, llm=FakeLLM(outputs=["Paris is the capital of France [1]."])
        )
        with client:
            r = _upload(client, "swapsrc.md", NEW_DOC)
            job_id = r.json()["job_id"]

            def hammer() -> list[int]:
                codes = []
                for _ in range(12):
                    resp = client.post(
                        "/query",
                        json={"question": "What is the capital of France?"},
                        headers=AUTH,
                    )
                    codes.append(resp.status_code)
                return codes

            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                futures = [ex.submit(hammer) for _ in range(6)]
                job = wait_job(client, job_id)
                codes = [c for f in futures for c in f.result()]
            assert job["status"] == "succeeded"
            assert all(c == 200 for c in codes), set(codes)
            assert job["result"]["index_version"]
            assert client.get("/health").json()["index_version"] == job["result"]["index_version"]

    def test_index_version_changes_and_cache_invalidated(self, tmp_path) -> None:
        client, settings = make_client(
            tmp_path, llm=FakeLLM(outputs=["Paris is the capital of France [1]."])
        )
        with client:
            q = {"question": "What is the capital of France?", "top_k": 3}
            client.post("/query", json=q, headers=AUTH)
            r2 = client.post("/query", json=q, headers=AUTH)
            row2 = client.get(f"/trace/{r2.json()['query_id']}", headers=AUTH).json()
            assert row2["cache_hit"] is True
            v1 = client.get("/health").json()["index_version"]
            job = wait_job(client, _upload(client, "cachekill.md", NEW_DOC).json()["job_id"])
            assert job["status"] == "succeeded"
            v2 = client.get("/health").json()["index_version"]
            r3 = client.post("/query", json=q, headers=AUTH)
            row3 = client.get(f"/trace/{r3.json()['query_id']}", headers=AUTH).json()
        assert v1 != v2
        assert row3["cache_hit"] is False  # fresh LRU after swap
