"""Runtime configuration.

All secrets come from environment variables (or a local .env file that is git-ignored).
Nothing sensitive is hardcoded — see CWE-798. Values are validated once at startup so a
misconfigured deployment fails fast instead of failing on the first request.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="OPS_AGENT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM -------------------------------------------------------------
    # Which cloud serves the model (see ops_agent.llm). Model ids are provider-specific,
    # e.g. "claude-sonnet-5-5" (anthropic, vertex), "anthropic.claude-sonnet-5-5" (bedrock).
    llm_provider: Literal["anthropic", "bedrock", "bedrock-invoke", "vertex"] = "anthropic"
    # Bedrock: region/profile only; credentials come from the standard AWS chain.
    aws_region: str | None = None
    aws_profile: str | None = None
    # Vertex AI: credentials come from Google Application Default Credentials.
    vertex_project_id: str | None = None
    vertex_region: str = "global"
    # Read from ANTHROPIC_API_KEY (no prefix) to match the SDK convention.
    anthropic_api_key: SecretStr | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    model: str = "claude-sonnet-5-5"
    # Thinking tokens count toward max_tokens (Sonnet 5.5 thinks adaptively by default), so
    # leave room for thinking plus the answer. The agent makes non-streaming calls; the cap
    # keeps them under the SDK's non-streaming timeout guard.
    max_tokens: int = Field(default=16000, ge=1024, le=20000)
    # output_config.effort. "medium" is the recommended start for multistep tool use on
    # Sonnet 5.5 (its default is "high"). Empty/"none" omits it, for models without effort.
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = "medium"
    # Server-side refusal fallback (beta, Anthropic API only): when the model declines for
    # policy reasons the API retries the same request on the model's default fallback.
    refusal_fallback: bool = True
    max_iterations: int = Field(default=8, ge=1, le=25, description="Tool-use loop hard stop")

    # --- Data ------------------------------------------------------------
    db_path: Path = Path("data/ops.db")
    audit_log_path: Path = Path("data/audit.jsonl")
    # Knowledge-base store. Empty -> SQLite next to the ops database (zero infra). Set to a
    # PostgreSQL DSN (postgresql://user:pass@host:5432/db) to use pgvector instead.
    kb_pg_dsn: SecretStr | None = None
    kb_embedding_dim: int = Field(default=512, ge=16, le=4096)

    # --- LLMOps ------------------------------------------------------------
    # USD-per-million-token prices, as data. Missing file -> costs recorded as null.
    pricing_path: Path = Path("config/pricing.json")

    # --- Safety ----------------------------------------------------------
    # Mutating tools (anything that writes) are disabled unless the caller opts in
    # per request AND this global switch is on. Fail-secure by default.
    allow_writes: bool = False

    # --- API -------------------------------------------------------------
    # Bearer token for the HTTP API. Required when serving; compared with a
    # timing-safe function (CWE-208). Minimum length enforced to avoid weak tokens.
    api_token: SecretStr | None = None
    api_token_min_length: int = 32
    max_message_chars: int = Field(default=4000, ge=1, le=20000)

    @field_validator("effort", mode="before")
    @classmethod
    def _blank_effort_is_none(cls, value: object) -> object:
        if isinstance(value, str) and value.strip().lower() in ("", "none"):
            return None
        return value

    def require_api_key(self) -> str:
        if self.anthropic_api_key is None or not self.anthropic_api_key.get_secret_value():
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Export it or add it to a local .env file."
            )
        return self.anthropic_api_key.get_secret_value()

    def require_api_token(self) -> str:
        token = self.api_token.get_secret_value() if self.api_token else ""
        if len(token) < self.api_token_min_length:
            raise RuntimeError(
                f"OPS_AGENT_API_TOKEN must be set and at least {self.api_token_min_length} "
                "characters (generate one with: python -c 'import secrets;"
                "print(secrets.token_urlsafe(48))')."
            )
        return token


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
