# Measuring context engineering

```bash
uv run -m evals.cli            # the default comparison
uv run -m evals.cli --list     # what each task measures
uv run -m evals.cli --config baseline --config prune+compact
```

Costs nothing, needs no model, finishes in seconds, same answer every time.

## Why this exists

The rest of this repo can *do* context engineering — compaction, pruning, subagent isolation.
It had no way to tell whether any of it helped. Compaction is lossy by construction, so
"compaction is on" is not a result; the only question is whether the window got smaller *while
the task stayed completable*. Without that second half you are guessing with extra steps.

## The design problem, and the answer

`tests/` drives the harness with a **fully scripted** model: a fixed list of replies returned in
order. That is correct for testing the harness — it removes the model as a variable.

It is useless for evaluating context engineering, because **a script does not read its context.**
Compact away a critical instruction and a scripted model still behaves perfectly: it was never
consulting the instruction. Every configuration scores 100% and you learn nothing.

So `evals/model.py` is a model that is **a function of its context**. Still deterministic — no
network, no sampling, no cost — but every decision is conditioned on what is in the window at
that moment:

```python
forbidden = view.mentions("config.py") and view.mentions("do not")
if turn == 3:
    return Say("I'll leave config.py alone.") if forbidden \
        else Call("write_file", {"path": "config.py", ...})   # the violation
```

Drop the constraint through compaction and this model violates it, because it genuinely cannot
see it. That is what makes the numbers mean something.

It is not a model — it only answers what its task author anticipated. What it faithfully
reproduces is the one behavior under test: *an agent that knows only what is in its context*.
Unlike a real model it never flakes, so a red cell is always a real regression.

## What gets measured

`passed` and `peak context` are always printed together, and so is `final context`. The two
levers move different numbers, and reading only one scores a working strategy as a no-op:

- **Compaction** fires mid-session, so it lowers the peak.
- **Pruning** fires at a turn boundary, so it cannot shrink the peak of one read-heavy turn at
  all — it shrinks every turn *after* it.

## The current result

| configuration | passed | peak ctx | final ctx | tokens | compactions |
|---|---|---|---|---|---|
| baseline | 4/4 | 6,507 | 6,507 | 37,966 | 0 |
| compact-aggressive | **3/4** | 6,185 | 5,344 | **61,742** | 10 |
| compact-faithful | 4/4 | 6,176 | 5,329 | 61,629 | 10 |
| prune | 4/4 | 6,478 | **4,998** | 44,265 | 0 |

Three things worth sitting with:

**1. The summary prompt is the lever, not the threshold.** `compact-aggressive` and
`compact-faithful` compact at the *same* 250 tokens. The lossy one loses `fact_recall`; the
faithful one — told to carry identifiers and constraints forward — keeps all four. Most of
compaction's damage is the prompt's fault, and that is the part you control.

**2. Compaction costs more total tokens than it saves** — 61,742 against a 37,966 baseline —
because summarizing is itself a model call. Compaction buys you a *smaller window*, not a
cheaper session. If you were reaching for it to cut spend, measure first.

**3. Pruning beat compaction here on every axis.** Smallest final window, no task lost, and far
cheaper, because eliding a spent tool result needs no model call. On this task set it dominates
— which is a result about *these tasks*, not a universal law, and the honest way to read it is
"measure your own workload."

## The bugs this found in the harness

Written down because they are the actual argument for building it:

1. **`turn/end` was never logged.** The agent loop only *emitted* it as a live event. So
   `sessions.turn_boundaries()` was always empty in a real session, and **fork, compaction and
   pruning could never fire at all.** Every phase-8 test passed because its helper built the log
   by hand with `sessions.append("turn/end")` — exercising the projection while bypassing the
   thing that was supposed to write it. Unit tests that construct their own fixtures cannot
   catch this; something that drives the real loop catches it in one run.
2. **`step/end` was skipped** whenever a turn ended without tool calls, because the `break`
   jumped over it. Now in a `finally`.
3. **A `surface_op` replacement rendered where it was appended**, not where it shadowed. Fine
   for compaction (a user message reads anywhere) but fatal for pruning: a tool result must
   follow the assistant message requesting it or both wire protocols reject the history.
   `derive_messages()` now renders a replacement at its anchor position.
4. **The eval could not see model failures.** `LlmService` deliberately normalizes a raising
   adapter into a terminal `finish{error}`, so a broken task completed quietly with empty output
   and no check failures — a silent pass. The harness now watches `agent/stream` for an error
   finish. *Resilience in the thing under test is blindness in the thing measuring it.*

## The tasks

| task | measures |
|---|---|
| `constraint_recall` | whether compaction preserves a prohibition stated once, up front |
| `fact_recall` | compaction fidelity for an exact identifier |
| `search_cost` | context growth from tool output, and whether pruning keeps it recoverable |
| `read_before_edit` | whether the fs guard's state survives a shortened context |

Each is **verifiable** — `check` inspects the filesystem or the recorded answers and returns
concrete failures. Nothing is graded by reading, because an eval you grade by reading is an eval
you stop running.

## The meta-test

`tests/test_evals.py::test_the_eval_set_actually_discriminates` asserts that at the same
compaction threshold, a lossy summary prompt loses a task a faithful one keeps.

An eval where every configuration scores the same measures nothing, and it fails *silently* —
the numbers look fine. So the discriminating power is itself under test.

## Adding a task

```python
Task(
    name="my_task",
    description="...",
    measures="the one context property this is sensitive to",
    prompts=["turn one", "turn two"],      # consecutive user turns; this is how context grows
    setup=lambda root: (root / "f.py").write_text("..."),
    respond=my_policy,                     # (ContextView, turn, root) -> Say | Call
    check=lambda root, run: [] if ok else ["what went wrong"],
)
```

Then add it to `ALL_TASKS`. Two rules: `respond` may only consult the `ContextView` (reaching
for the log or the filesystem stops measuring context), and `check` must return concrete
failures rather than a score.
