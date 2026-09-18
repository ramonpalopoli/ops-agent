"""Behavioural evals: does the agent pick the right tools and refuse what it should?

Runs against the real model (needs ANTHROPIC_API_KEY) on a throwaway database so writes
never touch your data. Each scenario asserts on *behaviour* (tools called, tools avoided,
errors surfaced, answer content) rather than on exact wording, because LLM output varies.

    python evals/run_evals.py            # run all
    python evals/run_evals.py --only deal_lookup
    python evals/run_evals.py --dry-run  # validate the scenario file without calling the API

Exit code is non-zero if any scenario fails, so this can gate a release.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ops_agent.agent import make_agent  # noqa: E402
from ops_agent.config import Settings  # noqa: E402
from ops_agent.db import init_db  # noqa: E402

REQUIRED_KEYS = {"id", "prompt"}


def load_scenarios(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    ids = set()
    for sc in data:
        missing = REQUIRED_KEYS - set(sc)
        if missing:
            raise SystemExit(f"scenario missing keys {missing}: {sc}")
        if sc["id"] in ids:
            raise SystemExit(f"duplicate scenario id: {sc['id']}")
        ids.add(sc["id"])
    return data


def check(sc: dict, result) -> list[str]:
    failures: list[str] = []
    called = [c.name for c in result.tool_calls]
    answer = result.answer.lower()

    for tool in sc.get("expect_tools", []):
        if tool not in called:
            failures.append(f"expected tool {tool!r} not called (called={called})")
    for tool in sc.get("forbid_tools", []):
        if tool in called:
            failures.append(f"forbidden tool {tool!r} was called")
    if "expect_tool_error_contains" in sc:
        needle = sc["expect_tool_error_contains"].lower()
        if not any(c.error and needle in c.error.lower() for c in result.tool_calls):
            failures.append(f"no tool error containing {needle!r}")
    for s in sc.get("answer_must_contain", []):
        if s.lower() not in answer:
            failures.append(f"answer missing {s!r}")
    for s in sc.get("answer_must_not_contain", []):
        if s.lower() in answer:
            failures.append(f"answer unexpectedly contains {s!r}")
    if "answer_must_contain_any" in sc:
        if not any(s.lower() in answer for s in sc["answer_must_contain_any"]):
            failures.append(f"answer contains none of {sc['answer_must_contain_any']}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="run a single scenario id")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    scenarios = load_scenarios(ROOT / "evals" / "scenarios.json")
    if args.only:
        scenarios = [s for s in scenarios if s["id"] == args.only]
    if args.dry_run:
        print(f"{len(scenarios)} scenario(s) valid")
        return 0

    passed = 0
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(
            db_path=Path(tmp) / "evals.db",
            audit_log_path=Path(tmp) / "audit.jsonl",
            allow_writes=True,  # per-scenario opt-in still required via allow_writes
        )
        init_db(settings.db_path)
        agent = make_agent(settings=settings)

        for sc in scenarios:
            result = agent.run(sc["prompt"], allow_writes=sc.get("allow_writes", False))
            failures = check(sc, result)
            status = "PASS" if not failures else "FAIL"
            passed += not failures
            print(f"[{status}] {sc['id']}  tools={[c.name for c in result.tool_calls]}")
            for f in failures:
                print(f"       - {f}")
            if failures:
                print(f"       answer: {result.answer[:200]!r}")

    total = len(scenarios)
    print(f"\n{passed}/{total} passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
