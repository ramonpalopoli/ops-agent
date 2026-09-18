"""Tool registry: the single source of truth for what the agent is allowed to do.

Design goals
- Allowlist, not blocklist: a tool the model names that is not registered is rejected.
- Every tool input is validated by a Pydantic model before the handler runs (server-side
  validation; the LLM is treated as an untrusted client).
- Tools declare whether they mutate state. Mutating tools are gated behind an explicit
  `allow_writes` flag so a prompt-injected instruction cannot change data by itself.
- The same registry feeds the Anthropic tool schema, the MCP server and the tests, so the
  three surfaces can never drift apart.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

Handler = Callable[[Path, BaseModel], dict[str, Any]]


class ToolError(Exception):
    """Raised for expected, user-facing tool failures (not found, not permitted, invalid)."""


class WriteNotPermitted(ToolError):
    """Raised when a mutating tool is invoked without write permission."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Handler
    mutates: bool = False

    def anthropic_schema(self) -> dict[str, Any]:
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        for prop in schema.get("properties", {}).values():
            prop.pop("title", None)
        return {"name": self.name, "description": self.description, "input_schema": schema}


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"tool already registered: {spec.name}")
        self._tools[spec.name] = spec

    def names(self) -> list[str]:
        return sorted(self._tools)

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError:
            # Same message for unknown and disallowed tools — do not leak the allowlist shape.
            raise ToolError(f"unknown tool: {name!r}") from None

    def specs(self) -> list[ToolSpec]:
        return [self._tools[n] for n in self.names()]

    def anthropic_tools(self) -> list[dict[str, Any]]:
        return [spec.anthropic_schema() for spec in self.specs()]

    def execute(
        self, name: str, raw_args: dict[str, Any], *, db_path: Path, allow_writes: bool
    ) -> dict[str, Any]:
        spec = self.get(name)
        if spec.mutates and not allow_writes:
            raise WriteNotPermitted(
                f"tool {name!r} modifies data and requires explicit write permission"
            )
        try:
            args = spec.input_model.model_validate(raw_args)
        except ValidationError as exc:
            # Return field-level errors so the model can self-correct, without a stack trace.
            details = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            raise ToolError(f"invalid arguments for {name!r}: {details}") from None
        return spec.handler(db_path, args)
