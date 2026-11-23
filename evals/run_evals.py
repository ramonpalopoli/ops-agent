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
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ops_agent.agent import make_agent  # noqa: E402
from ops_agent.config import Settings  # noqa: E402
from ops_agent.db import init_db  # noqa: E402
from ops_agent.evaluation import check  # noqa: E402
from ops_agent.evaluation import load_scenarios as _load  # noqa: E402


def load_scenarios(path: Path) -> list[dict]:
    try:
        return _load(path)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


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
