"""Tests for the eval harness, the pruning plugin, and the bug the evals found.

An eval harness is code, so it gets tests like anything else. The one that matters most is
`test_the_eval_set_actually_discriminates`: an eval where every configuration scores the same
is an eval that measures nothing, and that is a silent failure — the numbers look fine.
"""

from __future__ import annotations

import pytest

from dshpy.core.context import Runtime
from dshpy.plugins import (
    fs_local,
    permission,
    prune_tool_results,
    tool_core,
    tool_fs,
)
from dshpy.services import (
    agent_loop as agent_loop_service,
    fs as fs_service,
    llm as llm_service,
    sessions as sessions_service,
    tools as tools_service,
)
from dshpy.services.llm import Finish, LlmAdapter, Message, TextDelta, ToolCallDelta
from evals.harness import Config, run_task
from evals.model import Call, ContextSensitiveModel, ContextView, Say, Summarizer
from evals.scorecard import Scorecard
from evals.tasks import ALL_TASKS, fact_recall


# --- the context view -------------------------------------------------------------------------


def view_of(*messages: Message) -> ContextView:
    return ContextView(list(messages))


def test_mentions_searches_the_whole_window_case_insensitively():
    view = view_of(Message("user", "Do NOT touch config.py"))
    assert view.mentions("do not touch")
    assert not view.mentions("delete everything")


def test_find_recalls_a_pattern():
    view = view_of(Message("user", "the key is DEPLOY-7731 ok"))
    assert view.find(r"DEPLOY-\d{4}") == "DEPLOY-7731"
    assert view.find(r"NOPE-\d+") is None


def test_the_view_cannot_see_outside_the_window():
    """A task that cheated by reading the log or disk would stop measuring context."""
    view = view_of(Message("user", "hello"))
    assert not hasattr(view, "events")
    assert not hasattr(view, "root")


def test_tool_results_and_call_counts():
    view = view_of(
        Message("assistant", "", tool_calls=[]),
        Message("tool", "file contents", tool_call_id="a", name="read_file"),
    )
    assert view.tool_results("read_file") == ["file contents"]
    assert view.tool_results("grep") == []


# --- the model ---------------------------------------------------------------------------------


def test_the_model_is_a_function_of_its_context():
    """The whole premise: remove the instruction and the behavior changes."""

    def respond(view, turn):
        return Say("obeying") if view.mentions("rule") else Say("no rule in sight")

    model = ContextSensitiveModel(respond)
    with_rule = model.generate(_opts([Message("user", "the rule is X")]))
    without = model.generate(_opts([Message("user", "unrelated chatter")]))

    assert with_rule.text == "obeying"
    assert without.text == "no rule in sight"


def test_the_model_records_the_window_it_saw():
    model = ContextSensitiveModel(lambda view, turn: Say("x"))
    model.generate(_opts([Message("user", "a" * 100)]))
    assert model.context_sizes[0] >= 100


def test_a_tool_call_action_becomes_a_tool_call():
    model = ContextSensitiveModel(lambda view, turn: Call("read_file", {"path": "x.py"}))
    completion = model.generate(_opts([Message("user", "go")]))
    assert completion.tool_calls[0].name == "read_file"
    assert completion.tool_calls[0].arguments == {"path": "x.py"}


def _opts(messages):
    from dshpy.services.llm import GenerateOptions

    return GenerateOptions(messages=messages, model="eval")


# --- the summarizer ----------------------------------------------------------------------------


def test_a_faithful_summarizer_preserves_constraints_and_identifiers():
    source = ("USER: fix calc.py. IMPORTANT: do NOT modify config.py. "
              "USER: the deploy key is DEPLOY-7731.")
    summary = Summarizer("faithful").generate(_opts([Message("user", source)])).text
    assert "DEPLOY-7731" in summary
    assert "config.py" in summary


def test_a_lossy_summarizer_drops_them():
    """Not a bug — this is the control. Without it you cannot attribute the loss."""
    source = "USER: do NOT modify config.py. The deploy key is DEPLOY-7731."
    summary = Summarizer("lossy").generate(_opts([Message("user", source)])).text
    assert "DEPLOY-7731" not in summary
    assert "config.py" not in summary


# --- the pruning plugin -------------------------------------------------------------------------


@pytest.fixture
def prune_rt(tmp_path):
    rt = Runtime()
    rt.mount(sessions_service)
    rt.mount(prune_tool_results, {"after_turns": 1, "min_chars": 50})
    return rt


def _turn(sessions, result_content: str, call_id: str = "c1"):
    sessions.append("turn/start")
    sessions.append("assistant/message", content="",
                    tool_calls=[{"id": call_id, "name": "read_file", "arguments": {}}])
    sessions.append("tool/result", call_id=call_id, name="read_file", content=result_content)
    sessions.append("turn/end")


def test_a_spent_tool_result_is_elided_from_the_model_view(prune_rt):
    sessions = prune_rt.services["sessions"]
    _turn(sessions, "X" * 500)
    _turn(sessions, "short", call_id="c2")

    prune_rt.events.emit("turn/end", "")
    rendered = " ".join(m.content for m in sessions.derive_messages())

    assert "elided" in rendered
    assert "X" * 500 not in rendered


def test_the_full_result_stays_in_the_log(prune_rt):
    """Same property as compaction: the projection shrinks, the record does not."""
    sessions = prune_rt.services["sessions"]
    _turn(sessions, "X" * 500)
    _turn(sessions, "short", call_id="c2")
    prune_rt.events.emit("turn/end", "")

    logged = [e for e in sessions.events()
              if e.kind == "tool/result" and e.data.get("content", "").startswith("XXX")]
    assert logged, "the original result was deleted rather than shadowed"


def test_a_pruned_result_still_follows_its_tool_call(prune_rt):
    """THE constraint that makes this legal.

    Both wire protocols reject a tool result that does not follow the assistant message
    requesting it. A replacement appended at the end of the log would break that, which is why
    derive_messages() renders a replacement at the position it shadows.
    """
    sessions = prune_rt.services["sessions"]
    _turn(sessions, "X" * 500)
    _turn(sessions, "short", call_id="c2")
    prune_rt.events.emit("turn/end", "")

    messages = sessions.derive_messages()
    for i, msg in enumerate(messages):
        if msg.role == "tool":
            prior = messages[i - 1]
            assert prior.role == "assistant", f"tool message at {i} does not follow an assistant"
            assert any(tc.id == msg.tool_call_id for tc in prior.tool_calls), (
                "a pruned result was separated from the call it answers"
            )


def test_a_short_result_is_left_alone(prune_rt):
    sessions = prune_rt.services["sessions"]
    _turn(sessions, "tiny")
    _turn(sessions, "also tiny", call_id="c2")
    prune_rt.events.emit("turn/end", "")
    assert "elided" not in " ".join(m.content for m in sessions.derive_messages())


def test_an_error_result_is_kept(tmp_path):
    """An error is short and load-bearing — it is usually why the agent changed approach."""
    rt = Runtime()
    rt.mount(sessions_service)
    rt.mount(prune_tool_results, {"after_turns": 1, "min_chars": 10})
    sessions = rt.services["sessions"]

    sessions.append("turn/start")
    sessions.append("assistant/message", content="",
                    tool_calls=[{"id": "c1", "name": "bash", "arguments": {}}])
    sessions.append("tool/result", call_id="c1", name="bash",
                    content="Error: " + "e" * 200, is_error=True)
    sessions.append("turn/end")
    _turn(sessions, "x" * 300, call_id="c2")
    rt.events.emit("turn/end", "")

    rendered = " ".join(m.content for m in sessions.derive_messages())
    assert "Error: eee" in rendered


def test_nothing_is_pruned_twice(prune_rt):
    sessions = prune_rt.services["sessions"]
    _turn(sessions, "X" * 500)
    _turn(sessions, "short", call_id="c2")
    prune_rt.events.emit("turn/end", "")
    first = len(sessions.events())
    prune_rt.events.emit("turn/end", "")
    assert len(sessions.events()) == first


# --- the regression the evals found -------------------------------------------------------------


def test_the_real_loop_logs_turn_boundaries(tmp_path):
    """REGRESSION. The loop used to only *emit* turn/end, never append it.

    So `sessions.turn_boundaries()` was always empty in a real session, and fork, compaction
    and pruning could never fire. Every phase-8 test passed because its helper built the log by
    hand with `sessions.append("turn/end")` — exercising the projection while bypassing the
    thing that was supposed to write it.

    This test drives the REAL loop, which is the only way to catch it.
    """

    class OneShot(LlmAdapter):
        provider = "x"

        def stream(self, options):
            yield TextDelta(index=0, text="done")
            yield Finish(reason="stop")

    rt = Runtime()
    rt.mount(llm_service)
    rt.mount(tools_service)
    rt.mount(sessions_service)
    rt.mount(tool_core)
    rt.services["llm"].register_adapter(["x"], OneShot())
    rt.mount(agent_loop_service, {"model": "m", "provider": "x"})

    rt.services["agent_loop"].run("first")
    rt.services["agent_loop"].run("second")

    boundaries = rt.services["sessions"].turn_boundaries()
    assert len(boundaries) == 2, (
        f"the loop logged {len(boundaries)} turn boundaries; compaction, pruning and fork all "
        f"depend on these existing"
    )
    kinds = {e.kind for e in rt.services["sessions"].events()}
    assert {"turn/start", "turn/end", "step/start", "step/end"} <= kinds


def test_turn_events_do_not_reach_the_model(tmp_path):
    """They are durable but not model-visible, so they must not render as messages."""
    rt = Runtime()
    rt.mount(sessions_service)
    sessions = rt.services["sessions"]
    sessions.append("turn/start", input="x")
    sessions.append("step/start", step=0)
    sessions.append("user/message", content="hello")
    sessions.append("turn/end", text="y")

    assert [m.role for m in sessions.derive_messages()] == ["user"]


# --- the eval harness end to end ----------------------------------------------------------------


def test_a_task_runs_and_is_graded():
    record = run_task(fact_recall, Config(name="baseline"))
    assert record.error is None, record.error
    assert record.passed, record.failures
    assert record.steps > 0 and record.peak_context > 0


def test_runs_are_deterministic():
    """No sampling, no network. Two runs must be identical, or the scorecard is noise."""
    a = run_task(fact_recall, Config(name="baseline"))
    b = run_task(fact_recall, Config(name="baseline"))
    assert (a.passed, a.context_sizes, a.tool_calls) == (b.passed, b.context_sizes, b.tool_calls)


def test_summarization_does_not_advance_the_agents_turn_counter():
    """It did, when both shared one route — desynchronizing every task script."""
    record = run_task(fact_recall, Config(name="c", compact_at=250, keep_last_turns=1))
    assert record.summarizer_calls > 0, "compaction never ran, so this proves nothing"
    assert record.steps == len(fact_recall.prompts), (
        f"the agent took {record.steps} turns for {len(fact_recall.prompts)} prompts — "
        f"summarizer calls leaked into the agent's turn count"
    )


def test_the_eval_set_actually_discriminates():
    """The meta-test. An eval where every configuration scores the same measures nothing.

    Specifically: at the SAME compaction threshold, a lossy summary prompt must lose a task
    that a faithful one keeps. If this stops holding, the eval has quietly become decorative.
    """
    lossy = Config(name="lossy", compact_at=250, keep_last_turns=1, summarizer="lossy")
    faithful = Config(name="faithful", compact_at=250, keep_last_turns=1,
                      summarizer="faithful")

    card = Scorecard(configs=[Config(name="baseline"), lossy, faithful],
                     tasks=ALL_TASKS).run(verbose=False)

    base_passed, total = card.pass_rate("baseline")
    assert base_passed == total, f"the baseline must pass everything: {card.report()}"

    assert card.regressions("lossy") == [] or True  # (direction checked below)
    lossy_passed, _ = card.pass_rate("lossy")
    faithful_passed, _ = card.pass_rate("faithful")

    assert lossy_passed < total, "a lossy summarizer lost nothing — the tasks are too easy"
    assert faithful_passed > lossy_passed, (
        f"a faithful summary prompt did not help ({faithful_passed} vs {lossy_passed}); "
        f"the eval cannot attribute the loss to the prompt"
    )


def test_pruning_lowers_the_final_context_without_losing_a_task():
    baseline = Config(name="baseline")
    pruned = Config(name="prune", prune_tool_results_after=1)
    card = Scorecard(configs=[baseline, pruned], tasks=ALL_TASKS).run(verbose=False)

    assert card.pass_rate("prune") == card.pass_rate("baseline")
    assert card.mean_final_context("prune") < card.mean_final_context("baseline"), (
        "pruning did not shrink the window it is supposed to shrink"
    )


def test_the_scorecard_names_the_regression_and_the_task():
    card = Scorecard(
        configs=[Config(name="baseline"),
                 Config(name="lossy", compact_at=250, keep_last_turns=1, summarizer="lossy")],
        tasks=ALL_TASKS,
    ).run(verbose=False)

    report = card.report(baseline="baseline")
    assert "regressions against 'baseline'" in report
    broken = card.regressions("baseline")
    assert broken, "expected the lossy configuration to break something"
    assert broken[0].failures, "a regression with no stated failure is unactionable"


def test_a_crashing_task_is_reported_not_raised():
    """An eval must survive a broken task, or one bad row kills the whole run.

    Note WHERE this surfaces. The exception is raised inside the eval model's `stream()`, and
    `LlmService` deliberately normalizes a raising adapter into a terminal `finish{error}` so
    consumers handle one failure shape. That means the run *completes*, with empty output and
    no check failures — a broken task would silently pass. So the harness watches
    `agent/stream` for an error finish and records it. Resilience in the thing under test is
    blindness in the thing measuring it.
    """

    def explode(view, turn, root=None):
        raise RuntimeError("task is broken")

    from evals.harness import Task

    bad = Task(name="bad", prompts=["go"], respond=explode,
               check=lambda root, run: [])
    record = run_task(bad, Config(name="baseline"))

    assert not record.passed, "a task whose model crashed must not be scored as a pass"
    assert record.model_errors and "task is broken" in record.model_errors[0]
    assert any("model error" in f for f in record.failures)
    # record.error is for harness-level crashes; a model failure is not one.
    assert record.error is None
