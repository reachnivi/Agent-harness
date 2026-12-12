from conftest import FakeModel, text_reply, tool_reply


def test_the_tool_runs_and_its_result_goes_back_with_the_matching_id(step, monkeypatch):
    agent = step("03_one_tool")
    model = FakeModel(tool_reply(("call_1", "get_time", "{}")), text_reply("It is noon."))
    monkeypatch.setattr(agent, "post", model)
    monkeypatch.setattr(agent, "get_time", lambda: "2026-01-01T12:00:00")

    assert agent.ask("what time is it?") == "It is noon."

    history = model.requests[1]["messages"]
    assert [m["role"] for m in history] == ["user", "assistant", "tool"]
    assert history[2] == {"role": "tool", "tool_call_id": "call_1",
                          "content": "2026-01-01T12:00:00"}


def test_tools_are_offered_on_every_request(step, monkeypatch):
    agent = step("03_one_tool")
    model = FakeModel(tool_reply(("c", "get_time", "{}")), text_reply("x"))
    monkeypatch.setattr(agent, "post", model)
    agent.ask("time?")
    assert all(r["tools"] == agent.TOOLS for r in model.requests)


def test_a_direct_answer_skips_the_tool_entirely(step, monkeypatch):
    agent = step("03_one_tool")
    model = FakeModel(text_reply("I can just answer that."))
    monkeypatch.setattr(agent, "post", model)
    assert agent.ask("hi") == "I can just answer that."
    assert len(model.requests) == 1
