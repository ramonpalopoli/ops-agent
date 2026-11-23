"""Provider selection is config-driven and fully offline: SDK client classes are replaced
with recorders, so these tests never reach AWS, Google Cloud or the Anthropic API."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import anthropic
import pytest
from pydantic import ValidationError

from ops_agent import agent as agent_module
from ops_agent.config import Settings
from ops_agent.llm import FALLBACK_BETA, FallbackMessages, build_llm_client
from tests.conftest import FakeMessages, response, text_block


class Recorder:
    """Stands in for an SDK client class: records constructor kwargs, exposes `.messages`."""

    instances: list[Recorder] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.messages = FakeMessages([response(text_block("hello from a fake cloud"))])
        self.beta = SimpleNamespace(
            messages=FakeMessages([response(text_block("hello from the beta endpoint"))])
        )
        Recorder.instances.append(self)


@pytest.fixture(autouse=True)
def fake_sdk(monkeypatch):
    Recorder.instances = []
    for name in ("Anthropic", "AnthropicBedrock", "AnthropicBedrockMantle", "AnthropicVertex"):
        monkeypatch.setattr(anthropic, name, type(name, (Recorder,), {}))


def make_settings(tmp_path, **kw) -> Settings:
    return Settings(
        audit_log_path=tmp_path / "audit.jsonl", db_path=tmp_path / "ops.db", _env_file=None, **kw
    )


def test_default_provider_is_anthropic_api_with_refusal_fallback(tmp_path):
    client = build_llm_client(make_settings(tmp_path, ANTHROPIC_API_KEY="k-test"))
    (inst,) = Recorder.instances
    assert type(inst).__name__ == "Anthropic"
    assert inst.kwargs == {"api_key": "k-test"}
    assert isinstance(client, FallbackMessages)
    client.create(model="claude-sonnet-5-5", max_tokens=16000, messages=[])
    (sent,) = inst.beta.messages.calls
    assert sent["betas"] == [FALLBACK_BETA]
    assert sent["fallbacks"] == "default"
    assert inst.messages.calls == []


def test_refusal_fallback_can_be_disabled(tmp_path):
    client = build_llm_client(
        make_settings(tmp_path, ANTHROPIC_API_KEY="k-test", refusal_fallback=False)
    )
    (inst,) = Recorder.instances
    assert client is inst.messages


def test_fallback_wrapper_keeps_caller_betas():
    inner = FakeMessages([response(text_block("ok"))])
    FallbackMessages(inner).create(model="m", betas=["other-beta"], fallbacks=[{"model": "x"}])
    (sent,) = inner.calls
    assert sent["betas"] == ["other-beta", FALLBACK_BETA]
    assert sent["fallbacks"] == [{"model": "x"}]


def test_defaults_target_sonnet_5_5(tmp_path):
    s = make_settings(tmp_path)
    assert s.model == "claude-sonnet-5-5"
    assert s.max_tokens >= 16000  # room for adaptive thinking plus the answer
    assert s.effort == "medium"


@pytest.mark.parametrize("blank", ["", "none", "None"])
def test_blank_effort_means_omit(tmp_path, blank):
    assert make_settings(tmp_path, effort=blank).effort is None


def test_max_tokens_floor_leaves_room_for_thinking(tmp_path):
    with pytest.raises(ValidationError):
        make_settings(tmp_path, max_tokens=512)  # too small once thinking is on


def test_anthropic_provider_requires_key(tmp_path):
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        build_llm_client(make_settings(tmp_path))


def test_bedrock_uses_mantle_client_with_region_and_profile(tmp_path):
    settings = make_settings(
        tmp_path, llm_provider="bedrock", aws_region="us-east-1", aws_profile="ops"
    )
    build_llm_client(settings)
    (inst,) = Recorder.instances
    assert type(inst).__name__ == "AnthropicBedrockMantle"
    assert inst.kwargs == {"aws_region": "us-east-1", "aws_profile": "ops"}


def test_bedrock_invoke_uses_legacy_client_and_defers_region_to_sdk(tmp_path):
    build_llm_client(make_settings(tmp_path, llm_provider="bedrock-invoke"))
    (inst,) = Recorder.instances
    assert type(inst).__name__ == "AnthropicBedrock"
    assert inst.kwargs == {}  # region/credentials resolved by the SDK (AWS_REGION, profile...)


def test_vertex_requires_project_and_passes_region(tmp_path):
    with pytest.raises(RuntimeError, match="VERTEX_PROJECT_ID"):
        build_llm_client(make_settings(tmp_path, llm_provider="vertex"))
    build_llm_client(make_settings(tmp_path, llm_provider="vertex", vertex_project_id="p-1"))
    (inst,) = Recorder.instances
    assert type(inst).__name__ == "AnthropicVertex"
    assert inst.kwargs == {"project_id": "p-1", "region": "global"}


def test_unknown_provider_rejected_at_config_time(tmp_path):
    with pytest.raises(ValidationError):
        make_settings(tmp_path, llm_provider="openai")


def test_missing_sdk_class_gives_upgrade_hint(tmp_path, monkeypatch):
    monkeypatch.delattr(anthropic, "AnthropicBedrockMantle")
    with pytest.raises(RuntimeError, match="upgrade"):
        build_llm_client(make_settings(tmp_path, llm_provider="bedrock"))


def test_missing_optional_dependency_gives_install_hint(tmp_path, monkeypatch):
    def needs_boto3(**_: Any) -> None:
        raise ImportError("No module named 'boto3'")

    monkeypatch.setattr(anthropic, "AnthropicBedrock", needs_boto3)
    with pytest.raises(RuntimeError, match=r"\[bedrock\]"):
        build_llm_client(make_settings(tmp_path, llm_provider="bedrock-invoke"))


@pytest.mark.parametrize("provider", ["bedrock", "vertex"])
def test_make_agent_runs_the_same_loop_on_any_provider(tmp_path, provider):
    settings = make_settings(
        tmp_path,
        llm_provider=provider,
        vertex_project_id="p-1",
        model="claude-opus-5-5",
    )
    agent = agent_module.make_agent(settings=settings)
    result = agent.run("hi")
    assert result.answer == "hello from a fake cloud"
    assert result.usage.provider == provider
    # The request the provider received is the same Messages API payload.
    (inst,) = Recorder.instances
    sent = inst.messages.calls[0]
    assert sent["model"] == "claude-opus-5-5" and sent["tools"]
