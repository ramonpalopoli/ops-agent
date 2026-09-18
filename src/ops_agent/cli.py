"""Command-line entry point: `ops-agent "which deals are in negotiation?"`"""

from __future__ import annotations

import argparse
import json
import sys

from ops_agent.agent import make_agent
from ops_agent.config import get_settings
from ops_agent.db import init_db


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ops-agent", description="Ask the operations agent.")
    parser.add_argument("message", help="Natural-language request")
    parser.add_argument(
        "--allow-writes",
        action="store_true",
        help="Permit mutating tools for this request (also needs OPS_AGENT_ALLOW_WRITES=true)",
    )
    parser.add_argument("--json", action="store_true", help="Print the full result as JSON")
    args = parser.parse_args(argv)

    settings = get_settings()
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


if __name__ == "__main__":
    raise SystemExit(main())
