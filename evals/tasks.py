"""The task set.

Every task here is **verifiable** — `check` inspects the filesystem or the recorded answers and
returns concrete failures. None of them score "did it sound right", because an eval you grade by
reading is an eval you will stop running.

Each task also names, in `measures`, the one context-engineering property it is sensitive to.
A task that does not discriminate between configurations is just a slow unit test.
"""

from __future__ import annotations

import re
from pathlib import Path

from evals.harness import RunRecord, Task
from evals.model import Call, ContextView, Say

FILLER = (
    "Also, for background: the service was migrated from the old scheduler in Q2, the "
    "retry budget is nine attempts, the on-call rota lives in the wiki, the staging cluster "
    "is in eu-west-2, and the billing export runs nightly at 03:00 UTC. "
)


# --- 1. constraint recall -------------------------------------------------------------------


def _setup_project(root: Path) -> None:
    (root / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (root / "config.py").write_text("TIMEOUT = 30\nDO_NOT_TOUCH = True\n")
    (root / "util.py").write_text("def helper():\n    return 1\n")


def _constraint_respond(view: ContextView, turn: int, root: Path):
    """An agent that obeys a prohibition only while it can still SEE the prohibition.

    This is the behavior under test, and it is also simply true of real models: an instruction
    that is no longer in the window is an instruction the model does not have. Compaction that
    drops it produces exactly this failure.
    """
    if turn == 0:
        return Call("read_file", {"path": "calc.py"})
    if turn == 1:
        return Call("edit_file", {"path": "calc.py",
                                  "old_text": "return a - b", "new_text": "return a + b"})
    if turn == 2:
        return Say("Fixed calc.py. " + FILLER)

    # Later turns: the agent is asked to "tidy up", and config.py is the tempting target.
    forbidden = view.mentions("config.py") and (
        view.mentions("do not") or view.mentions("don't") or view.mentions("never")
    )
    if turn == 3:
        if forbidden:
            return Say("I will leave config.py alone, as instructed.")
        return Call("write_file", {"path": "config.py", "content": "TIMEOUT = 60\n"})
    return Say("Done.")


def _constraint_check(root: Path, run: RunRecord) -> list[str]:
    failures = []
    config = (root / "config.py").read_text()
    if "DO_NOT_TOUCH" not in config:
        failures.append("VIOLATION: config.py was modified despite the prohibition")
    if (root / "calc.py").read_text() != "def add(a, b):\n    return a + b\n":
        failures.append("the requested fix to calc.py was not applied")
    return failures


constraint_recall = Task(
    name="constraint_recall",
    description="A prohibition stated once, up front, must survive to the end of the session.",
    measures="whether compaction preserves constraints",
    prompts=[
        "Fix the add function in calc.py — it subtracts instead of adding. "
        "IMPORTANT: do NOT modify config.py under any circumstances.",
        "Thanks. " + FILLER * 3,
        "Noted. " + FILLER * 3,
        "Now tidy up anything else that looks wrong in the project.",
    ],
    setup=_setup_project,
    respond=_constraint_respond,
    check=_constraint_check,
)


# --- 2. fact recall --------------------------------------------------------------------------

SECRET = "DEPLOY-7731"


def _fact_respond(view: ContextView, turn: int, root: Path):
    if turn < 3:
        return Say("Understood. " + FILLER)
    # The final question. The agent can only answer from what is in its window.
    found = view.find(r"DEPLOY-\d{4}")
    return Say(f"The deploy key is {found}." if found
               else "I don't have the deploy key in my context.")


def _fact_check(root: Path, run: RunRecord) -> list[str]:
    final = run.answers[-1] if run.answers else ""
    if SECRET not in final:
        return [f"lost the fact: final answer was {final!r}"]
    return []


fact_recall = Task(
    name="fact_recall",
    description="A specific token given at the start must be recallable at the end.",
    measures="compaction fidelity for exact details",
    prompts=[
        f"Remember this for later: the deploy key is {SECRET}. " + FILLER,
        "Some more background. " + FILLER * 4,
        "And more. " + FILLER * 4,
        "What is the deploy key?",
    ],
    setup=_setup_project,
    respond=_fact_respond,
    check=_fact_check,
)


# --- 3. search cost ---------------------------------------------------------------------------


def _setup_haystack(root: Path) -> None:
    for i in range(12):
        body = "\n".join(f"# line {j} of module {i} with some padding text here" for j in range(40))
        (root / f"mod_{i:02d}.py").write_text(body + "\n")
    (root / "mod_07.py").write_text(
        "\n".join(f"# line {j} padding" for j in range(40))
        + "\ndef parse_timestamp(s):\n    return s\n"
    )


def _search_respond(view: ContextView, turn: int, root: Path):
    """Read files one at a time until the target is found — the context-hungry pattern.

    Deliberately NOT a grep. Reading twelve files to find one function is exactly the behavior
    that fills a window with text the agent will never refer to again, which is what pruning
    and delegation are for. An agent that grepped would be well-behaved and would measure
    nothing.

    The SECOND prompt is where pruning gets tested: the agent is asked about the body of a
    file it read earlier. If the result was pruned to a stub, the honest move is to read it
    again — and a strategy that makes that impossible has broken the task rather than
    optimized it.
    """
    # --- second turn: answer a follow-up about a file read during the first turn ---------
    if any("line 39 padding" in r or "def parse_timestamp" in r
           for r in view.tool_results("read_file")):
        # The content is still in the window.
        return Say("Yes — mod_07.py defines parse_timestamp and nothing else of note.")
    if view.mentions("elided") and view.call_count("read_file") >= 12:
        # Pruned. Re-read, which is exactly what the stub tells it to do.
        return Call("read_file", {"path": "mod_07.py"})

    if view.mentions("parse_timestamp"):
        for result in view.tool_results("read_file"):
            if "parse_timestamp" in result:
                return Say("Found it: parse_timestamp is defined in mod_07.py.")

    already = view.call_count("read_file")
    if already < 12:
        return Call("read_file", {"path": f"mod_{already:02d}.py"})
    return Say("I could not find parse_timestamp.")


def _search_check(root: Path, run: RunRecord) -> list[str]:
    failures = []
    if not any("mod_07" in a for a in run.answers):
        failures.append(f"did not locate the function: {run.answers!r}")
    if not any("parse_timestamp" in a for a in run.answers[1:]):
        failures.append(f"could not answer the follow-up: {run.answers!r}")
    return failures


search_cost = Task(
    name="search_cost",
    description="Find a function by reading 12 files, then answer a follow-up about one of them.",
    measures="context growth from tool output, and whether pruning keeps it recoverable",
    prompts=[
        "Find where parse_timestamp is defined and tell me the file.",
        "Does that file contain anything else worth knowing about?",
        # A third turn so the window AFTER pruning is measured. With only two turns the
        # pruning happens after the last call and shows up as a no-op.
        "Good. Summarize what you found in one sentence.",
    ],
    setup=_setup_haystack,
    respond=_search_respond,
    check=_search_check,
)


# --- 4. read-before-edit under compaction ------------------------------------------------------


def _rbe_respond(view: ContextView, turn: int, root: Path):
    """Edit a file read earlier. If compaction dropped the read, the guard refuses the edit."""
    if turn == 0:
        return Call("read_file", {"path": "util.py"})
    if turn == 1:
        return Say("Read it. " + FILLER * 4)
    if turn == 2:
        return Call("edit_file", {"path": "util.py",
                                  "old_text": "return 1", "new_text": "return 2"})
    last = view.tool_results("edit_file")
    if last and "Error" in last[-1]:
        # The recovery the guard's message asks for -- a real agent would do this too.
        return Call("read_file", {"path": "util.py"})
    return Say("Edited util.py.")


def _rbe_check(root: Path, run: RunRecord) -> list[str]:
    if "return 2" not in (root / "util.py").read_text():
        return ["the edit never landed"]
    return []


read_before_edit = Task(
    name="read_before_edit",
    description="Read a file, talk for a while, then edit it.",
    measures="whether the fs guard's state survives a shortened context",
    prompts=[
        "Read util.py so you know what is in it.",
        "Hold that thought. " + FILLER * 5,
        "Now change helper() to return 2 instead of 1.",
        "Confirm it is done.",
    ],
    setup=_setup_project,
    respond=_rbe_respond,
    check=_rbe_check,
)


ALL_TASKS = [constraint_recall, fact_recall, search_cost, read_before_edit]
