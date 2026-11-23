from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from ops_agent import api as api_module
from ops_agent import cli as cli_module
from ops_agent.agent import Agent
from ops_agent.db import init_db
from ops_agent.usage import (
    PricingTable,
    TokenUsage,
    normalise_model_id,
    percentile,
    summarize,
)
from tests.conftest import FakeMessages, text_block, tool_use_block

TOKEN = "x" * 40
PRICES = {
    "currency": "USD",
    "defaults": {"cache_read_multiplier": 0.1, "cache_write_multiplier": 1.25},
    "models": {"claude-test": {"input_per_mtok": 2.0, "output_per_mtok": 10.0}},
}


def usage_response(*blocks, inp: int, out: int, cache_read: int = 0, stop_reason="end_turn"):
    usage = SimpleNamespace(
        input_tokens=inp,
        output_tokens=out,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=0,
    )
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason, usage=usage)


@pytest.fixture()
def priced_settings(settings):
    return settings.model_copy(update={"model": "claude-test"})


def make_agent(settings, audit, scripted):
    init_db(settings.db_path)
    return Agent(
        FakeMessages(scripted),
        settings=settings,
        audit=audit,
        db_path=settings.db_path,
        pricing=PricingTable.from_dict(PRICES),
    )


# --- pricing ---------------------------------------------------------------
@pytest.mark.parametrize(
    "model",
    [
        "claude-sonnet-4-5",
        "claude-sonnet-4-5-20250929",
        "anthropic.claude-sonnet-4-5-20250929-v1:0",
        "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        "claude-sonnet-4-5@20250929",
    ],
)
def test_provider_model_ids_normalise_to_pricing_key(model):
    assert normalise_model_id(model) == "claude-sonnet-4-5"


def test_cost_uses_table_and_cache_multipliers():
    table = PricingTable.from_dict(PRICES)
    usage = TokenUsage(input_tokens=1_000_000, output_tokens=100_000, cache_read_input_tokens=0)
    assert table.cost("claude-test", usage) == pytest.approx(2.0 + 1.0)
    usage = TokenUsage(cache_read_input_tokens=1_000_000, cache_creation_input_tokens=1_000_000)
    assert table.cost("claude-test", usage) == pytest.approx(0.2 + 2.5)
    assert table.cost("unknown-model", usage) is None


def test_pricing_file_missing_or_invalid(tmp_path):
    assert PricingTable.from_file(tmp_path / "nope.json").price_for("claude-test") is None
    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps({"models": {"m": {"input_per_mtok": -1, "output_per_mtok": 1}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        PricingTable.from_file(bad)


def test_shipped_pricing_file_loads():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "config" / "pricing.json"
    table = PricingTable.from_file(path)
    assert table.price_for("claude-opus-5-5") is not None


def test_percentile_nearest_rank():
    assert percentile([], 50) is None
    assert percentile([10, 20, 30, 40], 50) == 20
    assert percentile(range(1, 101), 95) == 95
    assert percentile([7], 95) == 7


# --- agent integration -------------------------------------------------------
def test_run_records_tokens_iterations_latency_and_cost(priced_settings, audit):
    agent = make_agent(
        priced_settings,
        audit,
        [
            usage_response(
                tool_use_block("pipeline_summary", {}), inp=1200, out=80, stop_reason="tool_use"
            ),
            usage_response(text_block("R$ 443.500,00"), inp=1500, out=40, cache_read=1000),
        ],
    )
    result = agent.run("How big is the pipeline? mail me at ana@example.com")

    u = result.usage
    assert (u.input_tokens, u.output_tokens, u.cache_read_input_tokens) == (2700, 120, 1000)
    assert u.iterations == 2 and u.tool_calls == 1 and u.ok
    assert u.latency_ms >= u.llm_latency_ms >= 0
    expected = (2700 * 2.0 + 120 * 10.0 + 1000 * 0.2) / 1_000_000
    assert u.cost_usd == pytest.approx(expected)

    runs = audit.tail(kind="run")
    assert len(runs) == 1 and runs[0]["session_id"] == result.session_id
    # The run record holds counts only, never the user's text.
    assert "example.com" not in json.dumps(runs[0])
    # Tool-only view stays backward compatible.
    assert [e["tool"] for e in audit.tail()] == ["pipeline_summary"]


def test_response_without_usage_is_tolerated(settings, audit):
    agent = make_agent(settings, audit, [SimpleNamespace(content=[text_block("hi")])])
    result = agent.run("hello")
    assert result.usage.input_tokens == 0
    assert result.usage.cost_usd is None  # settings.model is not in the test price table


def test_failed_run_is_still_recorded(priced_settings, audit):
    class Boom:
        def create(self, **_):
            raise ConnectionError("network down for ana@example.com")

    init_db(priced_settings.db_path)
    agent = Agent(Boom(), settings=priced_settings, audit=audit, db_path=priced_settings.db_path)
    with pytest.raises(ConnectionError):
        agent.run("anything")
    (run,) = audit.tail(kind="run")
    assert run["ok"] is False and run["error"] == "ConnectionError"


def test_summarize_totals_and_percentiles():
    runs = [
        {
            "kind": "run",
            "model": "a",
            "input_tokens": 10,
            "output_tokens": 1,
            "iterations": 1,
            "latency_ms": ms,
            "cost_usd": 0.5,
            "ok": True,
        }
        for ms in (100, 200, 300, 400)
    ]
    runs.append({**runs[0], "model": "b", "cost_usd": None, "ok": False, "latency_ms": 1000})
    s = summarize(runs)
    assert s["runs"] == 5 and s["errors"] == 1 and s["unpriced_runs"] == 1
    assert s["cost_usd"] == pytest.approx(2.0) and s["avg_cost_usd"] == pytest.approx(0.5)
    assert s["latency_ms_p50"] == 300 and s["latency_ms_p95"] == 1000
    assert s["by_model"]["a"]["runs"] == 4
    assert summarize([])["latency_ms_p50"] is None


# --- surfaces ---------------------------------------------------------------
@pytest.fixture()
def client(priced_settings, audit, monkeypatch):
    monkeypatch.setattr(api_module, "get_settings", lambda: priced_settings)

    def provider() -> Agent:
        return make_agent(
            priced_settings,
            audit,
            [
                usage_response(
                    tool_use_block("pipeline_summary", {}), inp=100, out=10, stop_reason="tool_use"
                ),
                usage_response(text_block("ok"), inp=200, out=20),
            ],
        )

    return TestClient(api_module.create_app(provider), raise_server_exceptions=False)


def test_usage_endpoint_requires_token(client):
    assert client.get("/v1/usage").status_code == 401


def test_chat_returns_usage_and_usage_endpoint_aggregates(client):
    auth = {"Authorization": f"Bearer {TOKEN}"}
    for _ in range(2):
        body = client.post("/v1/chat", json={"message": "pipeline?"}, headers=auth).json()
        assert body["usage"]["input_tokens"] == 300 and body["usage"]["cost_usd"] > 0
    s = client.get("/v1/usage", headers=auth).json()
    assert s["runs"] == 2 and s["input_tokens"] == 600 and s["output_tokens"] == 60
    assert s["latency_ms_p95"] is not None
    # /v1/audit still lists tool calls only.
    events = client.get("/v1/audit", headers=auth).json()["events"]
    assert {e["tool"] for e in events} == {"pipeline_summary"}


def test_cli_usage_summary(priced_settings, audit, monkeypatch, capsys):
    agent = make_agent(priced_settings, audit, [usage_response(text_block("ok"), inp=50, out=5)])
    agent.run("hi")
    monkeypatch.setattr(cli_module, "get_settings", lambda: priced_settings)
    assert cli_module.main(["--usage", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["runs"] == 1 and out["input_tokens"] == 50
    assert cli_module.main(["--usage"]) == 0
    assert "latency p50/p95" in capsys.readouterr().out
