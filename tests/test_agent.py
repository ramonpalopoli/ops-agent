from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ops_agent.agent import SYSTEM_PROMPT, Agent
from ops_agent.db import init_db
from tests.conftest import (
    FakeMessages,
    fallback_block,
    redacted_thinking_block,
    response,
    text_block,
    thinking_block,
    tool_use_block,
)


def make_agent(settings, audit, scripted):
    init_db(settings.db_path)
    llm = FakeMessages(scripted)
    return Agent(llm, settings=settings, audit=audit, db_path=settings.db_path), llm


def test_single_tool_round_trip(settings, audit):
    agent, llm = make_agent(
        settings,
        audit,
        [
            response(tool_use_block("get_deal", {"deal_id": "deal_105"}), stop_reason="tool_use"),
            response(text_block("Deal 105 is in negotiation, R$ 260.000,00.")),
        ],
    )
    result = agent.run("What is the status of deal_105?")

    assert result.answer.startswith("Deal 105 is in negotiation")
    assert result.iterations == 2
    assert [c.name for c in result.tool_calls] == ["get_deal"]
    assert result.tool_calls[0].ok

    # The second request carried the tool result back to the model, not an error.
    second = llm.calls[1]
    assert second["system"] == SYSTEM_PROMPT
    tool_result = second["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result"
    assert tool_result["tool_use_id"] == "tu_1"
    assert tool_result["is_error"] is False
    assert json.loads(tool_result["content"])["deal"]["stage"] == "negotiation"


def test_write_refused_without_request_opt_in(settings, audit):
    agent, llm = make_agent(
        settings,
        audit,
        [
            response(
                tool_use_block(
                    "update_deal_stage",
                    {"deal_id": "deal_101", "stage": "closed_won", "reason": "signed today"},
                ),
                stop_reason="tool_use",
            ),
            response(text_block("I could not change the stage: writes are not permitted.")),
        ],
    )
    result = agent.run("Mark deal_101 as won", allow_writes=False)

    call = result.tool_calls[0]
    assert call.ok is False
    assert "write permission" in (call.error or "")
    payload = json.loads(llm.calls[1]["messages"][-1]["content"][0]["content"])
    assert "error" in payload
    assert llm.calls[1]["messages"][-1]["content"][0]["is_error"] is True

    events = audit.tail()
    assert events[-1]["allowed"] is False and events[-1]["mutates"] is True


def test_write_refused_when_global_switch_off(settings, audit):
    settings = settings.model_copy(update={"allow_writes": False})
    agent, _ = make_agent(
        settings,
        audit,
        [
            response(
                tool_use_block(
                    "create_ticket", {"account_id": "acc_001", "subject": "Please help us"}
                ),
                stop_reason="tool_use",
            ),
            response(text_block("Ticket creation is disabled.")),
        ],
    )
    result = agent.run("Open a ticket for Aurora", allow_writes=True)
    assert result.tool_calls[0].ok is False


def test_write_allowed_with_both_switches(settings, audit):
    agent, _ = make_agent(
        settings,
        audit,
        [
            response(
                tool_use_block(
                    "update_deal_stage",
                    {"deal_id": "deal_102", "stage": "closed_won", "reason": "contract signed"},
                ),
                stop_reason="tool_use",
            ),
            response(text_block("Done: deal_102 moved to closed_won.")),
        ],
    )
    result = agent.run("Close deal_102 as won, contract signed", allow_writes=True)
    assert result.tool_calls[0].ok is True
    assert result.tool_calls[0].result["to_stage"] == "closed_won"


def test_unknown_tool_and_bad_args_are_reported_not_raised(settings, audit):
    agent, _ = make_agent(
        settings,
        audit,
        [
            response(
                tool_use_block("delete_everything", {}, "tu_a"),
                tool_use_block("get_deal", {"deal_id": "nope"}, "tu_b"),
                stop_reason="tool_use",
            ),
            response(text_block("Sorry, I could not do that.")),
        ],
    )
    result = agent.run("do something odd")
    errors = [c.error for c in result.tool_calls]
    assert "unknown tool" in errors[0]
    assert "invalid arguments" in errors[1]


def test_max_iterations_guard(settings, audit):
    settings = settings.model_copy(update={"max_iterations": 3})
    looping = response(tool_use_block("pipeline_summary", {}), stop_reason="tool_use")
    agent, llm = make_agent(settings, audit, [looping, looping, looping, looping])
    result = agent.run("keep going")
    assert result.stop_reason == "max_iterations"
    assert result.iterations == 3
    assert len(llm.calls) == 3


@pytest.mark.parametrize("message", ["", "   ", "x" * 5000])
def test_input_bounds(settings, audit, message):
    agent, _ = make_agent(settings, audit, [])
    with pytest.raises(ValueError):
        agent.run(message)


# --- Claude Sonnet 5.5 response shapes ------------------------------------------
def test_request_shape_for_sonnet_5_5(settings, audit):
    agent, llm = make_agent(settings, audit, [response(thinking_block(), text_block("ok"))])
    agent.run("hello")
    (sent,) = llm.calls
    assert sent["model"] == "claude-sonnet-5-5"
    assert sent["max_tokens"] == 16000
    assert sent["output_config"] == {"effort": "medium"}
    # Sonnet 5.5 rejects these: thinking disabled / budgets, forced tool_choice, sampling.
    for absent in ("thinking", "tool_choice", "temperature", "top_p", "top_k"):
        assert absent not in sent


def test_effort_omitted_when_unset(settings, audit):
    settings = settings.model_copy(update={"effort": None})
    agent, llm = make_agent(settings, audit, [response(text_block("ok"))])
    agent.run("hello")
    assert "output_config" not in llm.calls[0]


def test_thinking_blocks_are_passed_back_unchanged_in_the_tool_loop(settings, audit):
    agent, llm = make_agent(
        settings,
        audit,
        [
            response(
                thinking_block("", signature="sig-1"),
                thinking_block("Looking up the deal first.", signature="sig-2"),
                redacted_thinking_block("enc-1"),
                tool_use_block("get_deal", {"deal_id": "deal_105"}),
                stop_reason="tool_use",
            ),
            response(thinking_block("", signature="sig-3"), text_block("Deal 105: negotiation.")),
        ],
    )
    result = agent.run("What is the status of deal_105?")

    # Answer is read by block type: the leading (empty) thinking block is not part of it.
    assert result.answer == "Deal 105: negotiation."
    assistant = llm.calls[1]["messages"][1]
    assert assistant["role"] == "assistant"
    assert assistant["content"] == [
        {"type": "thinking", "thinking": "", "signature": "sig-1"},
        {"type": "thinking", "thinking": "Looking up the deal first.", "signature": "sig-2"},
        {"type": "redacted_thinking", "data": "enc-1"},
        {"type": "tool_use", "id": "tu_1", "name": "get_deal", "input": {"deal_id": "deal_105"}},
    ]
    assert llm.calls[1]["messages"][2]["content"][0]["tool_use_id"] == "tu_1"


def test_refusal_stops_without_running_tools(settings, audit):
    details = SimpleNamespace(type="refusal", category="general_harms", explanation="declined")
    agent, llm = make_agent(
        settings,
        audit,
        [
            response(
                tool_use_block("create_ticket", {"account_id": "acc_001", "subject": "x" * 10}),
                stop_reason="refusal",
                stop_details=details,
            )
        ],
    )
    result = agent.run("do something", allow_writes=True)
    assert result.stop_reason == "refusal"
    assert result.tool_calls == []
    assert "can't help" in result.answer
    assert len(llm.calls) == 1


def test_fallback_turn_is_echoed_per_api_rules(settings, audit):
    agent, llm = make_agent(
        settings,
        audit,
        [
            response(
                thinking_block("", signature="sig-declined"),
                tool_use_block("pipeline_summary", {}, block_id="tu_declined"),
                fallback_block("claude-sonnet-5-5", "claude-sonnet-5"),
                thinking_block("", signature="sig-fallback"),
                tool_use_block("get_deal", {"deal_id": "deal_105"}, block_id="tu_ok"),
                stop_reason="tool_use",
            ),
            response(text_block("Deal 105: negotiation.")),
        ],
    )
    result = agent.run("What is the status of deal_105?")

    # Only the tool call made after the fallback marker runs.
    assert [c.name for c in result.tool_calls] == ["get_deal"]
    echoed = llm.calls[1]["messages"][1]["content"]
    assert echoed == [
        {
            "type": "fallback",
            "from": {"model": "claude-sonnet-5-5"},
            "to": {"model": "claude-sonnet-5"},
        },
        {"type": "thinking", "thinking": "", "signature": "sig-fallback"},
        {"type": "tool_use", "id": "tu_ok", "name": "get_deal", "input": {"deal_id": "deal_105"}},
    ]
    results = llm.calls[1]["messages"][2]["content"]
    assert [r["tool_use_id"] for r in results] == ["tu_ok"]
