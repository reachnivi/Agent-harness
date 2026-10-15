"""Run the task set under several configurations and print a comparison.

THE ONE RULE THIS FILE ENFORCES

    `passed` and `peak_context` are always printed TOGETHER.

    Any context strategy can make the window smaller -- deleting history makes it very small
    indeed. The only interesting question is whether it stayed completable, and a report that
    shows a token reduction without the pass rate beside it is the shape of every misleading
    optimization result you will ever read.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from evals.harness import Config, RunRecord, Task, run_task


@dataclass
class Scorecard:
    configs: list[Config]
    tasks: list[Task]
    records: list[RunRecord] = field(default_factory=list)

    def run(self, verbose: bool = True) -> "Scorecard":
        for config in self.configs:
            for task in self.tasks:
                record = run_task(task, config)
                self.records.append(record)
                if verbose:
                    mark = "pass" if record.passed else "FAIL"
                    print(f"  [{mark}] {config.name:<18} {task.name}")
        return self

    def get(self, config: str, task: str) -> RunRecord | None:
        for record in self.records:
            if record.config == config and record.task == task:
                return record
        return None

    def pass_rate(self, config: str) -> tuple[int, int]:
        rows = [r for r in self.records if r.config == config]
        return sum(1 for r in rows if r.passed), len(rows)

    def mean_peak_context(self, config: str) -> int:
        rows = [r for r in self.records if r.config == config]
        return sum(r.peak_context for r in rows) // max(1, len(rows))

    def mean_final_context(self, config: str) -> int:
        """The window on the LAST call, averaged.

        Reported next to the peak because the two levers move different numbers, and reading
        only one of them makes a working strategy look useless. Compaction can lower the peak,
        because it fires mid-session. Pruning fires at a turn boundary, so it cannot shrink the
        peak of a single read-heavy turn at all -- it shrinks every turn AFTER that one. A
        report showing only the peak would score pruning as a no-op.
        """
        rows = [r for r in self.records if r.config == config]
        return sum(r.final_context for r in rows) // max(1, len(rows))

    def total_tokens(self, config: str) -> int:
        return sum(r.total_tokens for r in self.records if r.config == config)

    # --- reporting ---------------------------------------------------------------------------

    def summary_table(self) -> str:
        head = (f"{'configuration':<20} {'passed':>8} {'peak ctx':>10} "
                f"{'final ctx':>11} {'tokens':>9} {'compactions':>12}")
        lines = [head, "-" * len(head)]
        for config in self.configs:
            passed, total = self.pass_rate(config.name)
            compactions = sum(r.compactions for r in self.records
                              if r.config == config.name)
            lines.append(
                f"{config.name:<20} {f'{passed}/{total}':>8} "
                f"{self.mean_peak_context(config.name):>10,} "
                f"{self.mean_final_context(config.name):>11,} "
                f"{self.total_tokens(config.name):>9,} {compactions:>12}"
            )
        return "\n".join(lines)

    def detail_table(self) -> str:
        width = max((len(t.name) for t in self.tasks), default=10) + 2
        head = f"{'task':<{width}}" + "".join(f"{c.name:>20}" for c in self.configs)
        lines = [head, "-" * len(head)]
        for task in self.tasks:
            row = f"{task.name:<{width}}"
            for config in self.configs:
                record = self.get(config.name, task.name)
                if record is None:
                    cell = "-"
                else:
                    cell = ("pass" if record.passed else "FAIL") + f" {record.peak_context:,}c"
                row += f"{cell:>20}"
            lines.append(row)
        return "\n".join(lines)

    def regressions(self, baseline: str) -> list[RunRecord]:
        """Tasks that the baseline passed and another configuration broke.

        This is the output that matters. A strategy that reduces context and shows up here has
        not made a trade -- it has made a mistake, and the specific task tells you which fact
        it threw away.
        """
        out = []
        for record in self.records:
            if record.config == baseline or record.passed:
                continue
            base = self.get(baseline, record.task)
            if base and base.passed:
                out.append(record)
        return out

    def report(self, baseline: str | None = None) -> str:
        parts = ["", "=== summary ===", self.summary_table(),
                 "", "=== per task (pass/FAIL + peak context) ===", self.detail_table()]

        if baseline:
            broken = self.regressions(baseline)
            parts += ["", f"=== regressions against '{baseline}' ==="]
            if not broken:
                parts.append("none — every configuration kept the tasks the baseline passed")
            for record in broken:
                base = self.get(baseline, record.task)
                saved = base.peak_context - record.peak_context if base else 0
                parts.append(
                    f"  {record.config} broke {record.task} "
                    f"(saved {saved:,} chars of context and lost the task)"
                )
                for failure in record.failures:
                    parts.append(f"      {failure}")
        return "\n".join(parts)
