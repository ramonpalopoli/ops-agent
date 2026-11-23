.PHONY: install test test-pg lint evals evals-ab evals-retrieval api mcp docker

install:
	pip install -e ".[dev]"

test:
	pytest -q

test-pg:
	OPS_AGENT_TEST_PG_DSN=postgresql://ops:ops@localhost:5432/ops pytest -m pgvector -v -rs

lint:
	ruff check src tests evals && ruff format --check src tests evals

evals:
	python evals/run_evals.py

evals-ab:
	python evals/run_ab_evals.py --variants evals/ab_variants.example.json --report data/ab_report.md

evals-retrieval:
	python evals/run_retrieval_evals.py --min-recall 0.85

api:
	uvicorn ops_agent.api:app --host 127.0.0.1 --port 8000

mcp:
	ops-agent-mcp

docker:
	docker compose up --build
