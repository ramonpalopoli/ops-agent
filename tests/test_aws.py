"""AWS integrations, fully offline: boto3 clients are replaced with recorders, so these tests
never reach Bedrock, S3 or SSM."""

from __future__ import annotations

import io
import json
from typing import Any

import pytest
from pydantic import ValidationError

from ops_agent import config as config_module
from ops_agent.audit import AuditEvent, AuditLog
from ops_agent.config import Settings
from ops_agent.rag.embeddings import BedrockEmbedder
from ops_agent.tools import knowledge


class FakeBedrockRuntime:
    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.calls: list[dict[str, Any]] = []

    def invoke_model(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        body = json.loads(kwargs["body"])
        vec = [0.0] * body["dimensions"]
        vec[len(body["inputText"]) % body["dimensions"]] = 1.0
        return {"body": io.BytesIO(json.dumps({"embedding": vec}).encode())}


class FakeS3:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.objects: dict[str, bytes] = {}

    def put_object(self, **kwargs: Any) -> None:
        if self.fail:
            raise RuntimeError("AccessDenied")
        self.objects[kwargs["Key"]] = kwargs["Body"]


# --- Bedrock embeddings ------------------------------------------------------------------


def test_bedrock_embedder_calls_titan_v2_with_normalised_dims():
    fake = FakeBedrockRuntime()
    emb = BedrockEmbedder(dim=256, client=fake)
    vectors = emb.embed(["refund policy", "sla"])
    assert len(vectors) == 2 and all(len(v) == 256 for v in vectors)
    assert len(fake.calls) == 2  # Titan V2: one input per request
    body = json.loads(fake.calls[0]["body"])
    assert fake.calls[0]["modelId"] == "amazon.titan-embed-text-v2:0"
    assert body == {"inputText": "refund policy", "dimensions": 256, "normalize": True}


def test_bedrock_embedder_truncates_oversized_input():
    fake = FakeBedrockRuntime()
    BedrockEmbedder(dim=256, client=fake, max_chars=10).embed(["x" * 5000])
    assert json.loads(fake.calls[0]["body"])["inputText"] == "x" * 10


def test_bedrock_embedder_rejects_unsupported_dim():
    with pytest.raises(ValueError):
        BedrockEmbedder(dim=300, client=FakeBedrockRuntime())


def test_bedrock_embedder_detects_dimension_mismatch():
    class WrongDim(FakeBedrockRuntime):
        def invoke_model(self, **kwargs: Any) -> dict[str, Any]:
            return {"body": io.BytesIO(json.dumps({"embedding": [0.1] * 8}).encode())}

    with pytest.raises(ValueError, match="dimension mismatch"):
        BedrockEmbedder(dim=256, client=WrongDim()).embed(["a"])


def test_settings_require_titan_compatible_dim():
    with pytest.raises(ValidationError):
        Settings(kb_embedder="bedrock", kb_embedding_dim=384)
    assert Settings(kb_embedder="bedrock", kb_embedding_dim=512).kb_embedder == "bedrock"


def test_knowledge_tool_uses_bedrock_embedder_in_its_own_store(tmp_path, monkeypatch):
    fake = FakeBedrockRuntime(dim=256)
    monkeypatch.setattr(
        knowledge, "BedrockEmbedder", lambda **kw: BedrockEmbedder(client=fake, **kw)
    )
    knowledge._retriever_for.cache_clear()
    retriever = knowledge._retriever_for(str(tmp_path / "ops.db"), None, 256, "bedrock")
    assert (tmp_path / "kb-bedrock.sqlite").exists()
    assert not (tmp_path / "kb.sqlite").exists()
    assert fake.calls, "ingestion should have embedded the knowledge base via Bedrock"
    assert retriever.retrieve("refund", k=2, mode="vector") is not None
    knowledge._retriever_for.cache_clear()


# --- S3 audit mirror ---------------------------------------------------------------------


def _event(**kw: Any) -> AuditEvent:
    base = dict(
        session_id="s1",
        tool="get_ticket",
        args={"email": "ana@example.com"},
        allowed=True,
        ok=True,
        mutates=False,
        duration_ms=3,
    )
    base.update(kw)
    return AuditEvent(**base)


def test_audit_lines_are_mirrored_to_s3_redacted_and_partitioned(tmp_path):
    s3 = FakeS3()
    log = AuditLog(tmp_path / "audit.jsonl", s3_bucket="b", s3_prefix="audit/", s3_client=s3)
    log.record(_event())
    log.record(_event(tool="update_ticket", mutates=True))
    assert len(s3.objects) == 2
    key, body = next(iter(s3.objects.items()))
    assert key.startswith("audit/") and key.endswith(".json") and "/tool-" in key
    payload = json.loads(body)
    assert payload["args"]["email"] == "[email]"  # same redaction as the local file
    assert len(log.tail()) == 2  # local trail still written


def test_audit_s3_failure_fails_loudly(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl", s3_bucket="b", s3_client=FakeS3(fail=True))
    with pytest.raises(RuntimeError):
        log.record(_event())


def test_audit_without_bucket_never_touches_s3(tmp_path):
    s3 = FakeS3()
    AuditLog(tmp_path / "audit.jsonl", s3_client=s3).record(_event())
    assert s3.objects == {}


# --- API token from SSM ------------------------------------------------------------------


class FakeSSM:
    def __init__(self, value: str | None) -> None:
        self.value = value
        self.calls = 0

    def get_parameter(self, **kwargs: Any) -> dict[str, Any]:
        self.calls += 1
        assert kwargs["WithDecryption"] is True
        if self.value is None:
            raise RuntimeError("ParameterNotFound arn:aws:ssm:secret-detail")
        return {"Parameter": {"Value": self.value}}


@pytest.fixture
def fake_ssm(monkeypatch):
    holder: dict[str, FakeSSM] = {}

    def factory(service: str, region: Any, profile: Any) -> FakeSSM:
        assert service == "ssm"
        return holder["client"]

    monkeypatch.setattr("ops_agent.rag.embeddings.bedrock_client", factory)
    config_module._ssm_secret.cache_clear()
    yield holder
    config_module._ssm_secret.cache_clear()


def test_api_token_is_read_from_ssm_once(fake_ssm):
    fake_ssm["client"] = FakeSSM("t" * 48)
    s = Settings(api_token_ssm_parameter="/ops-agent/api-token")
    assert s.require_api_token() == "t" * 48
    assert s.require_api_token() == "t" * 48
    assert fake_ssm["client"].calls == 1


def test_ssm_errors_are_generic_and_short_tokens_rejected(fake_ssm):
    fake_ssm["client"] = FakeSSM(None)
    with pytest.raises(RuntimeError) as exc:
        Settings(api_token_ssm_parameter="/missing").require_api_token()
    assert "arn:" not in str(exc.value)  # no internal detail in the message (CWE-209)

    config_module._ssm_secret.cache_clear()
    fake_ssm["client"] = FakeSSM("short")
    with pytest.raises(RuntimeError, match="at least"):
        Settings(api_token_ssm_parameter="/weak").require_api_token()


def test_env_token_wins_over_ssm(fake_ssm):
    fake_ssm["client"] = FakeSSM("s" * 48)
    s = Settings(api_token="e" * 48, api_token_ssm_parameter="/ops-agent/api-token")
    assert s.require_api_token() == "e" * 48
    assert fake_ssm["client"].calls == 0
