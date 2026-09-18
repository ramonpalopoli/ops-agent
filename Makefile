.PHONY: install test lint evals api mcp

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests evals && ruff format --check src tests evals

evals:
	python evals/run_evals.py

api:
	uvicorn ops_agent.api:app --host 127.0.0.1 --port 8000

mcp:
	ops-agent-mcp
