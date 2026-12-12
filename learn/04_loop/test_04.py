import pytest

from conftest import FakeModel, text_reply, tool_reply


@pytest.fixture
def agent(step):
    return step("04_loop")


def test_parallel_calls_each_get_their_own_tool_message(agent, monkeypatch):
    """Rule 1 + rule 2, in the OpenAI dialect."""
    model = FakeModel(
        tool_reply(("a", "calculate", '{"expression": "17 * 23"}'), ("b", "get_time", "{}")),
        text_reply("391, and it is noon."))
    monkeypatch.setattr(agent, "post", model)

    answer, history = agent.run_agent("go")
    assert answer == "391, and it is noon."
    tool_msgs = [m for m in model.requests[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["a", "b"]
    assert tool_msgs[0]["content"] == "391"


def test_a_failing_tool_becomes_an_error_result_and_the_loop_continues(agent, monkeypatch):
    """Rule 3."""
    model = FakeModel(tool_reply(("a", "calculate", '{"expression": "1/0"}')),
                      text_reply("That is undefined."))
    monkeypatch.setattr(agent, "post", model)
    answer, history = agent.run_agent("divide by zero")
    assert answer == "That is undefined."
    assert history[2]["content"].startswith("Error:")


def test_malformed_arguments_are_a_result_not_a_crash(agent, monkeypatch):
    model = FakeModel(tool_reply(("a", "calculate", '{"expression": "17 *')),
                      text_reply("Let me retry."))
    monkeypatch.setattr(agent, "post", model)
    answer, history = agent.run_agent("go")
    assert history[2]["content"].startswith("Error:")


def test_an_unknown_tool_is_reported_to_the_model(agent, monkeypatch):
    model = FakeModel(tool_reply(("a", "hallucinated", "{}")), text_reply("ok"))
    monkeypatch.setattr(agent, "post", model)
    _, history = agent.run_agent("go")
    assert "unknown tool" in history[2]["content"]


def test_the_loop_is_bounded(agent, monkeypatch):
    """Rule 4."""
    model = FakeModel(*[tool_reply((f"c{i}", "get_time", "{}")) for i in range(50)])
    monkeypatch.setattr(agent, "post", model)
    answer, _ = agent.run_agent("loop forever", max_steps=3)
    assert len(model.requests) == 3 and "max_steps" in answer


@pytest.mark.parametrize("bad", ["__import__('os').system('id')", "open('/etc/passwd')",
                                 "x + 1", "2 ** 100000"])
def test_calculate_is_an_allowlist_not_eval(agent, bad):
    with pytest.raises(ValueError):
        agent.calculate(bad)
