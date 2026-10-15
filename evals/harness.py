"""Run one task against one configuration, and record what happened.

WHAT THIS MEASURES AND WHY EACH NUMBER IS HERE

    passed            did the task's own `check` succeed — the only metric that matters
    violations        did the agent do something it was told not to
    peak_context      the largest window the model actually saw, in chars
    final_context     the window on the last call
    tokens            what the token meter recorded (input scaled to real window size)
    steps / calls     how much work it took
    compactions       how many times history was summarized

    The pairing of `passed` with `peak_context` is the entire point. Any context strategy can
    make the window smaller; the question is always whether it did so while keeping the task
    completable. A configuration that halves the context and fails the task has not optimized
    anything — and without both numbers side by side you cannot see that.

WHY THE RUNTIME IS ASSEMBLED HERE RATHER THAN FROM profiles/

    `profiles/coding.py` reads `DS_ROOT` and friends at import time, so it bakes in whatever
    the environment said when the module first loaded. An eval needs a fresh root and a
    different compaction setting per run, so it builds its own row list. That is not a
    workaround — it is what a profile being "just a list of rows" buys you.
"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from dshpy.core.context import Runtime
from dshpy.plugins import (
    compaction_basic,
    fs_guard,
    fs_local,
    permission,
    shell_local,
    subagent_in_process,
    token_meter,
    tool_bash,
    tool_core,
    tool_fs,
    tool_subagent,
)
from dshpy.services import (
    agent_loop,
    compaction,
    fs,
    llm,
    sessions,
    shell,
    subagents,
    tools,
)
from evals.model import Action, ContextSensitiveModel, Summarizer

SYSTEM_PROMPT = (
    "You are a coding assistant working inside a project directory. "
    "Read a file before editing it. Follow every constraint the user gives you."
)


@dataclass(frozen=True)
class Config:
    """One context-engineering configuration to measure."""

    name: str
    compact_at: int | None = None      # estimated tokens before compaction; None disables
    keep_last_turns: int = 2
    prune_tool_results_after: int | None = None   # see plugins/prune_tool_results.py
    # "lossy" | "faithful" -- the summary PROMPT's quality, held separate from the threshold
    # so the two can be varied independently. See evals/model.py::Summarizer.
    summarizer: str = "lossy"
    subagents: bool = False
    max_steps: int = 10
    note: str = ""


@dataclass
class RunRecord:
    """Everything observed during one task run."""

    task: str
    config: str
    passed: bool = False
    failures: list[str] = field(default_factory=list)
    answers: list[str] = field(default_factory=list)
    context_sizes: list[int] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    compactions: int = 0
    summarizer_calls: int = 0
    model_errors: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def peak_context(self) -> int:
        return max(self.context_sizes, default=0)

    @property
    def final_context(self) -> int:
        return self.context_sizes[-1] if self.context_sizes else 0

    @property
    def steps(self) -> int:
        return len(self.context_sizes)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class Task:
    """A verifiable multi-turn task.

    `prompts` are consecutive user turns, which is how context grows and compaction triggers.
    `respond` is the model's policy — it receives the real window and decides. `check` inspects
    the world afterwards and returns a list of failures (empty means pass).
    """

    name: str
    prompts: list[str]
    respond: Callable[..., Action]
    check: Callable[[Path, RunRecord], list[str]]
    setup: Callable[[Path], None] | None = None
    description: str = ""
    measures: str = ""


def build_runtime(config: Config, root: Path, model: ContextSensitiveModel,
                  summarizer: Summarizer | None = None) -> Runtime:
    rows: list[dict] = [
        {"plugin": llm},
        {"plugin": tools},
        {"plugin": sessions},
        {"plugin": fs},
        {"plugin": shell},
        {"plugin": fs_local, "config": {"root": str(root)}},
        {"plugin": shell_local, "config": {"cwd": str(root)}},
        {"plugin": fs_guard, "config": {"root": str(root)}},
        {"plugin": tool_core},
        {"plugin": tool_fs},
        {"plugin": tool_bash},
        {"plugin": token_meter},
        # An eval must never block on a prompt, so every tool is pre-approved. The permission
        # gate is still mounted, because removing it would change what is being measured.
        {"plugin": permission, "config": {"root": str(root), "default": "allow",
                                          "ask": lambda exec_: True}},
        {"plugin": compaction},
        {"plugin": agent_loop, "config": {
            "model": "eval", "provider": "eval", "system": SYSTEM_PROMPT,
            "max_steps": config.max_steps, "max_tokens": 1024,
        }},
    ]

    if config.compact_at:
        rows.append({"plugin": compaction_basic, "config": {
            # Its OWN route, so summarization never advances the agent model's turn counter
            # nor shows up as an agent context measurement.
            "model": "summarizer", "provider": "summarizer",
            "threshold_tokens": config.compact_at,
            "keep_last_turns": config.keep_last_turns,
            "verbose": False,   # the scorecard reports this, not stdout
        }})
    if config.prune_tool_results_after is not None:
        from dshpy.plugins import prune_tool_results

        rows.append({"plugin": prune_tool_results,
                     "config": {"after_turns": config.prune_tool_results_after}})
    if config.subagents:
        rows.extend([
            {"plugin": subagents},
            {"plugin": subagent_in_process, "config": {"model": "eval", "provider": "eval"}},
            {"plugin": tool_subagent, "config": {
                "allowed_tools": ["read_file", "list_dir", "glob", "grep"]}},
        ])

    runtime = Runtime()
    runtime.mount_all(rows)
    runtime.services["llm"].register_adapter(["eval"], model)
    runtime.services["llm"].register_adapter(
        ["summarizer"], summarizer or Summarizer(config.summarizer))
    return runtime


def run_task(task: Task, config: Config) -> RunRecord:
    """Execute one task under one configuration in a throwaway directory."""
    record = RunRecord(task=task.name, config=config.name)
    root = Path(tempfile.mkdtemp(prefix=f"eval-{task.name}-"))

    try:
        if task.setup:
            task.setup(root)

        model = ContextSensitiveModel(lambda view, turn: task.respond(view, turn, root=root))
        summarizer = Summarizer(config.summarizer)
        runtime = build_runtime(config, root, model, summarizer)

        runtime.events.on("tools/result",
                          lambda exec_, result: record.tool_calls.append(exec_.name),
                          owner="eval")

        # The harness deliberately turns a raising adapter into a terminal finish{error} so
        # consumers see ONE failure shape -- which means a broken eval task completes quietly
        # with empty output and `check` happily reports no failures. An eval must therefore
        # look for the error explicitly; resilience in the thing under test is blindness in
        # the thing measuring it.
        def watch_failures(chunk, scope=None) -> None:
            from dshpy.services.llm import Finish

            if isinstance(chunk, Finish) and chunk.reason in {"error", "aborted"}:
                record.model_errors.append(chunk.error or chunk.reason)

        runtime.events.on("agent/stream", watch_failures, owner="eval")
        runtime.events.on("compaction/done",
                          lambda result: setattr(record, "compactions",
                                                 record.compactions + 1),
                          owner="eval")

        try:
            for prompt in task.prompts:
                record.answers.append(runtime.services["agent_loop"].run(prompt))
        finally:
            record.context_sizes = list(model.context_sizes)
            record.summarizer_calls = summarizer.calls
            meter = runtime.services.get("tokens")
            if meter:
                record.input_tokens = meter.total.input_tokens
                record.output_tokens = meter.total.output_tokens
            runtime.dispose()

        record.failures = task.check(root, record)
        if record.model_errors:
            # Prepended: a model that failed makes every other failure a downstream symptom.
            record.failures = [f"model error: {e}" for e in record.model_errors] + \
                record.failures
        record.passed = not record.failures

    except Exception as exc:  # noqa: BLE001 - an eval must report a crash, not become one
        record.error = f"{type(exc).__name__}: {exc}"
        record.failures = [record.error]
        record.passed = False
    finally:
        shutil.rmtree(root, ignore_errors=True)

    return record
