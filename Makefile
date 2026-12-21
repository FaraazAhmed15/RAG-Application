.PHONY: setup check eval bench serve dash docker-build up down logs smoke

setup:
	pip install -e ".[dev,bench]"

check:
	ruff check src tests benchmarks
	ruff format --check src tests benchmarks
	mypy
	pytest

eval:
	python -m tracerag.eval.ablation plan --questions 50
	@if [ -f reports/last_run.json ]; then python -m benchmarks.ci_gates check; \
	 else echo "no candidate run yet (reports/last_run.json); run the eval runner first"; fi

# Smoke index benchmark: n=10000, 1 run, few minutes. Full runs:
#   python -m benchmarks.run_index --dataset synthetic --n 100000 --dim 384 \
#       --indexes brute,hnsw,faiss_flat,faiss_hnsw --M 16 --efc 200 \
#       --ef 10,20,50,100,200 --k 10 --queries 1000 --runs 3
bench:
	python -m benchmarks.run_index --dataset synthetic --n 10000 --dim 384 \
		--indexes brute,hnsw --ef 10,50 --queries 200 --runs 1

serve:
	@echo "not implemented yet"

dash:
	TRACERAG_DB_PATH=$${TRACERAG_DB_PATH:-data/tracerag.db} \
	TRACERAG_INDEX_DIR=$${TRACERAG_INDEX_DIR:-data/index} \
	streamlit run src/tracerag/dashboards/app.py --server.headless true

docker-build:
	docker compose build

up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f --tail=100

# Start stack with fakes, wait for /health, send one /query, tear down.
smoke:
	docker compose down --remove-orphans || true
	cp -n .env.example .env || true
	TRACERAG_USE_FAKES=true docker compose up -d api
	@for i in $$(seq 1 30); do \
	  curl -sf http://127.0.0.1:8000/health >/dev/null && break || sleep 2; done
	@curl -sf -X POST http://127.0.0.1:8000/query \
	  -H "Content-Type: application/json" -H "X-API-Key: $$(grep -m1 '^TRACERAG_API_KEYS=' .env | cut -d= -f2 | cut -d, -f1)" \
	  -d '{"question":"what is retrieval augmented generation?"}' | head -c 400; echo
	@docker compose down
