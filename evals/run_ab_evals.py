"""A/B behavioural evals: compare two agent configurations on the same golden set.

A variant is a model and/or a system prompt. Both run every scenario in
`evals/scenarios.json` on their own throwaway database, and the script writes a Markdown
report with pass rate, tool-selection accuracy, correct refusals, tokens, cost, p50/p95
latency and (optionally) an LLM judge score per variant.

    python evals/run_ab_evals.py --variants evals/ab_variants.example.json
    python evals/run_ab_evals.py --model-a claude-sonnet-5-5 --model-b claude-haiku-5-5
    python evals/run_ab_evals.py --system-b evals/prompts/system_strict.md --judge llm
    python evals/run_ab_evals.py --variants evals/ab_variants.example.json --dry-run

Real runs call the configured provider (costs money). `--dry-run` validates the scenarios
and variant definitions without any API call; CI runs only that. The judge is off by
default; `--judge fake` is deterministic, `--judge llm` costs one extra call per scenario.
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
from ops_agent.config import get_settings  # noqa: E402
from ops_agent.db import init_db  # noqa: E402
from ops_agent.evaluation import (  # noqa: E402
    FakeJudge,
    LLMJudge,
    Variant,
    load_scenarios,
    render_markdown,
    run_variant,
)
from ops_agent.llm import build_llm_client  # noqa: E402


def _read_prompt(path: str | None) -> tuple[str | None, str]:
    if not path:
        return None, "default"
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit(f"system prompt file is empty: {path}")
    return text, f"`{path}`"


def load_variants(args: argparse.Namespace) -> tuple[Variant, Variant]:
    if args.variants:
        data = json.loads(Path(args.variants).read_text(encoding="utf-8"))
        specs = [data.get("A"), data.get("B")]
        if not all(isinstance(s, dict) for s in specs):
            raise SystemExit("variants file needs objects 'A' and 'B'")
    else:
        specs = [
            {"name": "A", "model": args.model_a, "system_prompt_file": args.system_a},
            {"name": "B", "model": args.model_b, "system_prompt_file": args.system_b},
        ]
    out = []
    for label, spec in zip("AB", specs, strict=True):
        prompt, source = _read_prompt(spec.get("system_prompt_file"))
        out.append(
            Variant(
                name=str(spec.get("name") or label),
                model=spec.get("model") or None,
                system_prompt=prompt,
                prompt_source=source,
            )
        )
    a, b = out
    if (a.model, a.system_prompt) == (b.model, b.system_prompt):
        print("warning: variants A and B are identical", file=sys.stderr)
    return a, b


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variants", help="JSON file with objects A and B")
    parser.add_argument("--model-a")
    parser.add_argument("--model-b")
    parser.add_argument("--system-a", help="file with variant A's system prompt")
    parser.add_argument("--system-b", help="file with variant B's system prompt")
    parser.add_argument("--only", help="comma-separated scenario ids")
    parser.add_argument("--judge", choices=["off", "fake", "llm"], default="off")
    parser.add_argument("--judge-model", help="model for --judge llm (default: settings model)")
    parser.add_argument("--report", default="data/ab_report.md", help="Markdown output path")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    scenarios = load_scenarios(ROOT / "evals" / "scenarios.json")
    if args.only:
        wanted = set(args.only.split(","))
        scenarios = [s for s in scenarios if s["id"] in wanted]
    a, b = load_variants(args)

    if args.dry_run:
        for v in (a, b):
            print(f"variant {v.name}: model={v.model or '(settings)'} prompt={v.prompt_source}")
        print(f"{len(scenarios)} scenario(s) valid; judge={args.judge}")
        return 0

    base = get_settings()
    with tempfile.TemporaryDirectory() as tmp:

        def factory(v: Variant):
            settings = base.model_copy(
                update={
                    "model": v.model or base.model,
                    "db_path": Path(tmp) / f"{v.name}.db",
                    "audit_log_path": Path(tmp) / f"{v.name}.jsonl",
                    "allow_writes": True,  # per-scenario opt-in still required
                }
            )
            init_db(settings.db_path)
            return make_agent(settings=settings, system_prompt=v.system_prompt)

        judge = None
        if args.judge == "fake":
            judge = FakeJudge()
        elif args.judge == "llm":
            judge = LLMJudge(build_llm_client(base), model=args.judge_model or base.model)

        reports = []
        for v in (a, b):
            rep = run_variant(v, scenarios, factory, judge)
            m = rep.metrics()
            print(f"[{v.name}] pass {m['pass_rate']:.0%}  tools {m['tool_accuracy']:.0%}")
            reports.append(rep)

    md = render_markdown(*reports, judge_name=args.judge)
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(f"report written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
