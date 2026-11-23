"""Command-line entry point: `ops-agent "which deals are in negotiation?"`"""

from __future__ import annotations

import argparse
import json
import sys

from ops_agent.agent import make_agent
from ops_agent.audit import AuditLog
from ops_agent.config import get_settings
from ops_agent.db import init_db
from ops_agent.usage import summarize


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ops-agent", description="Ask the operations agent.")
    parser.add_argument("message", nargs="?", help="Natural-language request")
    parser.add_argument(
        "--allow-writes",
        action="store_true",
        help="Permit mutating tools for this request (also needs OPS_AGENT_ALLOW_WRITES=true)",
    )
    parser.add_argument("--json", action="store_true", help="Print the full result as JSON")
    parser.add_argument(
        "--usage",
        action="store_true",
        help="Print token/cost/latency totals from the audit log instead of asking",
    )
    parser.add_argument("--limit", type=int, default=1000, help="Runs to include in --usage")
    args = parser.parse_args(argv)

    settings = get_settings()
    if args.usage:
        summary = summarize(AuditLog(settings.audit_log_path).tail(max(1, args.limit), "run"))
        print(json.dumps(summary, indent=2) if args.json else _format_usage(summary))
        return 0
    if not args.message:
        parser.error("message is required (or use --usage)")
    init_db(settings.db_path)
    agent = make_agent(settings=settings)
    result = agent.run(args.message, allow_writes=args.allow_writes)

    if args.json:
        print(json.dumps(result, default=lambda o: o.__dict__, ensure_ascii=False, indent=2))
    else:
        for call in result.tool_calls:
            flag = "ok" if call.ok else f"error: {call.error}"
            print(
                f"  -> {call.name}({json.dumps(call.args, ensure_ascii=False)}) [{flag}]",
                file=sys.stderr,
            )
        print(result.answer)
    return 0


def _format_usage(s: dict) -> str:
    def ms(v: float | None) -> str:
        return "-" if v is None else f"{v:.0f} ms"

    lines = [
        f"runs            {s['runs']} ({s['errors']} errors)",
        f"tokens in/out   {s['input_tokens']} / {s['output_tokens']}",
        f"cost (USD)      {s['cost_usd']:.6f}"
        + (f"  ({s['unpriced_runs']} runs without a price)" if s["unpriced_runs"] else ""),
        f"latency p50/p95 {ms(s['latency_ms_p50'])} / {ms(s['latency_ms_p95'])}",
    ]
    for model, m in s["by_model"].items():
        lines.append(
            f"  {model}: {m['runs']} runs, {m['input_tokens']}/{m['output_tokens']} tokens, "
            f"${m['cost_usd']:.6f}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
