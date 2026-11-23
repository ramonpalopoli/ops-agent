"""Per-run token usage, latency and estimated cost (LLMOps).

Every `Agent.run()` produces one `RunRecord`: tokens in/out (from the `usage` object of each
Messages API response, summed over the tool-use loop), iterations, wall-clock and model
latency, and an estimated cost in USD. Prices are **data**, loaded from a JSON file
(`config/pricing.json` by default, `OPS_AGENT_PRICING_PATH` to override), never constants in
code: list prices change and differ per cloud provider. A model missing from the table is
recorded with `cost_usd = null` rather than a made-up number.

Records go to the same append-only audit log as tool calls (`kind = "run"`), carry no user
text, and `summarize()` turns them into totals and p50/p95 latency for the CLI and the API.
"""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_MTOK = 1_000_000

# Provider-specific decorations around the same model id:
#   Bedrock: "us.anthropic.claude-x-v1:0", "anthropic.claude-x"   Vertex: "claude-x@20250929"
_REGION_PREFIX = re.compile(r"^(?:us|eu|apac|jp|au|global)\.")
_VENDOR_PREFIX = re.compile(r"^anthropic\.")
_VERSION_SUFFIX = re.compile(r"(?:-v\d+(?::\d+)?|@\d{8}|-\d{8})$")


def normalise_model_id(model: str) -> str:
    """Map Bedrock/Vertex/dated ids to the first-party alias used as the pricing key."""
    m = model.strip().lower()
    m = _REGION_PREFIX.sub("", m)
    m = _VENDOR_PREFIX.sub("", m)
    while (stripped := _VERSION_SUFFIX.sub("", m)) != m:  # "-20250929-v1:0" has two
        m = stripped
    return m


@dataclass(frozen=True)
class ModelPrice:
    input_per_mtok: float
    output_per_mtok: float
    cache_read_per_mtok: float
    cache_write_per_mtok: float


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def add_response(self, response: Any) -> None:
        """Accumulate `response.usage`; tolerant of providers/fakes that omit fields."""
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        for name in (
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        ):
            value = getattr(usage, name, None)
            if isinstance(value, int) and value > 0:
                setattr(self, name, getattr(self, name) + value)


class PricingTable:
    def __init__(self, prices: Mapping[str, ModelPrice] | None = None, currency: str = "USD"):
        self._prices = {normalise_model_id(k): v for k, v in (prices or {}).items()}
        self.currency = currency

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PricingTable:
        defaults = data.get("defaults", {})
        read_mult = float(defaults.get("cache_read_multiplier", 0.0))
        write_mult = float(defaults.get("cache_write_multiplier", 0.0))
        prices: dict[str, ModelPrice] = {}
        for model, p in data.get("models", {}).items():
            inp, out = float(p["input_per_mtok"]), float(p["output_per_mtok"])
            if inp < 0 or out < 0:
                raise ValueError(f"negative price for {model}")
            prices[model] = ModelPrice(
                input_per_mtok=inp,
                output_per_mtok=out,
                cache_read_per_mtok=float(p.get("cache_read_per_mtok", inp * read_mult)),
                cache_write_per_mtok=float(p.get("cache_write_per_mtok", inp * write_mult)),
            )
        return cls(prices, currency=str(data.get("currency", "USD")))

    @classmethod
    def from_file(cls, path: Path) -> PricingTable:
        """Load prices; a missing file yields an empty table (costs recorded as null)."""
        if not path.exists():
            return cls()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def price_for(self, model: str) -> ModelPrice | None:
        return self._prices.get(normalise_model_id(model))

    def cost(self, model: str, usage: TokenUsage) -> float | None:
        price = self.price_for(model)
        if price is None:
            return None
        total = (
            usage.input_tokens * price.input_per_mtok
            + usage.output_tokens * price.output_per_mtok
            + usage.cache_read_input_tokens * price.cache_read_per_mtok
            + usage.cache_creation_input_tokens * price.cache_write_per_mtok
        ) / _MTOK
        return round(total, 8)


@dataclass
class RunRecord:
    session_id: str
    provider: str
    model: str
    iterations: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int
    latency_ms: int
    llm_latency_ms: int
    cost_usd: float | None
    stop_reason: str
    ok: bool
    error: str | None = None
    kind: str = "run"
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    ts: float = field(default_factory=time.time)


def percentile(values: Iterable[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..100); None for an empty series."""
    data = sorted(values)
    if not data:
        return None
    rank = max(1, math.ceil(q / 100 * len(data)))
    return float(data[rank - 1])


def summarize(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    runs = [r for r in records if r.get("kind") == "run"]
    latencies = [r["latency_ms"] for r in runs]
    priced = [r["cost_usd"] for r in runs if r.get("cost_usd") is not None]
    by_model: dict[str, dict[str, Any]] = {}
    for r in runs:
        m = by_model.setdefault(
            r["model"], {"runs": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
        )
        m["runs"] += 1
        m["input_tokens"] += r["input_tokens"]
        m["output_tokens"] += r["output_tokens"]
        m["cost_usd"] = round(m["cost_usd"] + (r.get("cost_usd") or 0.0), 8)
    total_cost = round(sum(priced), 8)
    return {
        "runs": len(runs),
        "errors": sum(1 for r in runs if not r.get("ok", True)),
        "input_tokens": sum(r["input_tokens"] for r in runs),
        "output_tokens": sum(r["output_tokens"] for r in runs),
        "cache_read_input_tokens": sum(r.get("cache_read_input_tokens", 0) for r in runs),
        "iterations": sum(r["iterations"] for r in runs),
        "cost_usd": total_cost,
        "avg_cost_usd": round(total_cost / len(priced), 8) if priced else None,
        "unpriced_runs": len(runs) - len(priced),
        "latency_ms_p50": percentile(latencies, 50),
        "latency_ms_p95": percentile(latencies, 95),
        "by_model": by_model,
    }
