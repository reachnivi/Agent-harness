"""Run the context-engineering evals.

    uv run -m evals.cli                  # the default comparison
    uv run -m evals.cli --list           # what the tasks measure
    uv run -m evals.cli --task fact_recall
    uv run -m evals.cli --config baseline --config compact-aggressive

Costs nothing and needs no model: `evals/model.py` is deterministic and reads its own context.
"""

from __future__ import annotations

import argparse

from evals.harness import Config
from evals.scorecard import Scorecard
from evals.tasks import ALL_TASKS

CONFIGS = {
    # The control. Everything else is measured against this.
    "baseline": Config(name="baseline", note="no compaction, no pruning"),

    # Compaction at two thresholds, both with a LOSSY summary prompt.
    "compact-aggressive": Config(name="compact-aggressive", compact_at=250, keep_last_turns=1,
                                 summarizer="lossy", note="summarize early, generic summary"),
    "compact-gentle": Config(name="compact-gentle", compact_at=1200, keep_last_turns=2,
                             summarizer="lossy", note="summarize late, generic summary"),

    # The same aggressive threshold with a summary prompt told to keep identifiers and
    # constraints. Holding the threshold fixed and changing only this isolates how much of
    # compaction's damage is the PROMPT's fault rather than the technique's.
    "compact-faithful": Config(name="compact-faithful", compact_at=250, keep_last_turns=1,
                               summarizer="faithful",
                               note="summarize early, preserve IDs + constraints"),

    # Pruning: keep the identifier, drop the body of spent tool results.
    "prune": Config(name="prune", prune_tool_results_after=1,
                    note="elide spent tool results"),

    # Both levers together, which is what a real deployment would do.
    "prune+compact": Config(name="prune+compact", compact_at=1200, keep_last_turns=2,
                            prune_tool_results_after=1, note="both levers"),
}

DEFAULT = ["baseline", "compact-aggressive", "compact-faithful", "prune"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals", description=__doc__)
    parser.add_argument("--config", action="append", choices=sorted(CONFIGS),
                        help="repeatable; defaults to a useful comparison")
    parser.add_argument("--task", action="append",
                        choices=[t.name for t in ALL_TASKS])
    parser.add_argument("--baseline", default="baseline")
    parser.add_argument("--list", action="store_true", help="describe the tasks and exit")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if args.list:
        for task in ALL_TASKS:
            print(f"{task.name}\n    {task.description}\n    measures: {task.measures}\n")
        for name, config in sorted(CONFIGS.items()):
            print(f"[config] {name}: {config.note}")
        return 0

    configs = [CONFIGS[n] for n in (args.config or DEFAULT)]
    tasks = ([t for t in ALL_TASKS if t.name in args.task] if args.task else ALL_TASKS)

    if not args.quiet:
        print(f"running {len(tasks)} task(s) x {len(configs)} config(s)\n")

    card = Scorecard(configs=configs, tasks=tasks).run(verbose=not args.quiet)
    baseline = args.baseline if any(c.name == args.baseline for c in configs) else None
    print(card.report(baseline=baseline))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
