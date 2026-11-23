"""Pluggable model providers behind the agent's `LLMClient` protocol.

The agent only needs `.create(**kwargs)` with Messages API semantics, so every provider is
one of the official Anthropic SDK clients and the loop, tools, guardrails and audit stay
identical whichever cloud serves the model:

| `OPS_AGENT_LLM_PROVIDER` | SDK client                         | Auth                          |
|--------------------------|------------------------------------|-------------------------------|
| `anthropic` (default)    | `anthropic.Anthropic`              | `ANTHROPIC_API_KEY`           |
| `bedrock`                | `anthropic.AnthropicBedrockMantle` | AWS credential chain          |
| `bedrock-invoke`         | `anthropic.AnthropicBedrock`       | AWS credential chain          |
| `vertex`                 | `anthropic.AnthropicVertex`        | Google ADC                    |

`bedrock` uses the Messages-API Bedrock endpoint (Mantle), which the SDK recommends for new
code; `bedrock-invoke` is the older `bedrock-runtime` InvokeModel path, kept for accounts that
only have that enabled. No cloud credential is ever read or stored by this project: the SDK
resolves AWS credentials (env, profile, instance role) and Google ADC itself.

On `anthropic`, requests also opt into server-side refusal fallback (`fallbacks="default"`,
beta) unless `OPS_AGENT_REFUSAL_FALLBACK=false`; the other clouds do not accept it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ops_agent.agent import LLMClient
    from ops_agent.config import Settings

PROVIDERS = ("anthropic", "bedrock", "bedrock-invoke", "vertex")

_EXTRA_HINT = {
    "bedrock": 'pip install -e ".[bedrock]"',
    "bedrock-invoke": 'pip install -e ".[bedrock]"',
    "vertex": 'pip install -e ".[vertex]"',
}


def _sdk_class(name: str, provider: str) -> Any:
    import anthropic

    cls = getattr(anthropic, name, None)
    if cls is None:
        raise RuntimeError(
            f"provider {provider!r} needs anthropic.{name}, which this SDK version lacks; "
            "upgrade with: pip install -U anthropic"
        )
    return cls


# Server-side refusal fallback (beta). "default" lets the API pick the fallback model by
# refusal category; on a model without fallbacks the request just runs on the requested model.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class FallbackMessages:
    """`messages`-like wrapper that opts every request into server-side refusal fallback.

    Only on the Anthropic API: Bedrock, Vertex and Foundry do not accept the `fallbacks`
    parameter. Responses may then contain a `fallback` content block marking where the
    declining model handed over; the agent loop echoes it back in place.
    """

    def __init__(self, beta_messages: Any) -> None:
        self._messages = beta_messages

    def create(self, **kwargs: Any) -> Any:
        betas = list(kwargs.pop("betas", []) or [])
        if FALLBACK_BETA not in betas:
            betas.append(FALLBACK_BETA)
        kwargs.setdefault("fallbacks", "default")
        return self._messages.create(betas=betas, **kwargs)


def build_llm_client(settings: Settings) -> LLMClient:
    """Return the `.messages` resource of the configured provider's client."""
    provider = settings.llm_provider
    if provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic(api_key=settings.require_api_key())
        if settings.refusal_fallback:
            return FallbackMessages(client.beta.messages)
        return client.messages

    try:
        if provider in ("bedrock", "bedrock-invoke"):
            name = "AnthropicBedrockMantle" if provider == "bedrock" else "AnthropicBedrock"
            kwargs: dict[str, Any] = {}
            if settings.aws_region:
                kwargs["aws_region"] = settings.aws_region
            if settings.aws_profile:
                kwargs["aws_profile"] = settings.aws_profile
            return _sdk_class(name, provider)(**kwargs).messages

        if provider == "vertex":
            if not settings.vertex_project_id:
                raise RuntimeError("OPS_AGENT_VERTEX_PROJECT_ID is required for provider 'vertex'")
            client = _sdk_class("AnthropicVertex", provider)(
                project_id=settings.vertex_project_id, region=settings.vertex_region
            )
            return client.messages
    except ImportError as exc:  # boto3 / google-auth missing
        raise RuntimeError(
            f"provider {provider!r} needs optional dependencies: {_EXTRA_HINT[provider]}"
        ) from exc

    raise ValueError(f"unknown LLM provider {provider!r}; expected one of {PROVIDERS}")
