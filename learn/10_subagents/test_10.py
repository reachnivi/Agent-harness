import json

import pytest

from conftest import load_step


def sse(*frames):
    return b"".join(f"data: {json.dumps(f)}\n\n".encode() for f in frames) + b"data: [DONE]\n\n"


def say(text):
    return sse({"choices": [{"delta": {"content": text}}]})


def call(name, args, cid="c1"):
    return sse({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}}]})


@pytest.fixture
def agent(monkeypatch, tmp_path):
    a = load_step("10_subagents")
    monkeypatch.setattr(a, "ROOT", tmp_path)
    return a


def script(agent, monkeypatch, bodies):
    """Requests happen in a fixed order (parent, child..., parent), so a queue is enough."""
    sent = []

    def fake(url, payload, key):
        sent.append(json.loads(json.dumps(payload)))
        return [bodies.pop(0)]

    monkeypatch.setattr(agent, "post_stream", fake)
    return sent


def tools_offered(request):
    return sorted(t["function"]["name"] for t in request["tools"])


def test_the_child_starts_with_an_empty_context(agent, monkeypatch):
    sent = script(agent, monkeypatch, [
        call("task", {"instruction": "count the files"}),   # parent delegates
        say("there are 3 files"),                            # child answers
        say("The subagent found 3 files."),                  # parent finishes
    ])
    answer, session = agent.run_agent("a long parent question with private details", guards=[])

    child_request = sent[1]
    assert [m["content"] for m in child_request["messages"]] == ["count the files"], \
        "the child must not see the parent's history"
    assert answer == "The subagent found 3 files."


def test_the_parent_gets_one_result_not_the_childs_transcript(agent, monkeypatch):
    sent = script(agent, monkeypatch, [
        call("task", {"instruction": "go read things"}),
        call("read_file", {"path": "nope.txt"}, cid="k1"),   # the child does some work...
        say("summary from child"),                            # ...and answers
        say("done"),
    ])
    agent.run_agent("delegate it", guards=[])
    parent_followup = sent[3]["messages"]
    assert [m["role"] for m in parent_followup] == ["user", "assistant", "tool"]
    assert parent_followup[-1]["content"] == "summary from child"


def test_the_child_cannot_write(agent, monkeypatch):
    """Enforced by the tools it is handed, not by asking nicely."""
    sent = script(agent, monkeypatch, [
        call("task", {"instruction": "x"}), say("ok"), say("done")])
    agent.run_agent("go", guards=[])
    assert "write_file" in tools_offered(sent[0])
    assert "write_file" not in tools_offered(sent[1])


def test_the_depth_limit_stops_infinite_delegation(agent, monkeypatch):
    """MAX_DEPTH=2: parent (0) -> child (1) -> grandchild (2). The child may delegate once
    more; the grandchild is not offered `task` at all, so the chain cannot go deeper."""
    sent = script(agent, monkeypatch, [
        call("task", {"instruction": "level 1"}),            # parent delegates
        call("task", {"instruction": "level 2"}, cid="c2"),  # child delegates again
        say("grandchild done"),                              # grandchild answers
        say("child done"),
        say("parent done"),
    ])
    answer, _ = agent.run_agent("go", guards=[])
    assert "task" in tools_offered(sent[0]), "the parent may delegate"
    assert "task" in tools_offered(sent[1]), "the child may delegate once more"
    assert "task" not in tools_offered(sent[2]), "the grandchild may not"
    assert answer == "parent done"
    assert agent._depth == 0, "the depth counter must unwind even through nested calls"


def test_a_refused_delegation_is_a_result(agent, monkeypatch):
    monkeypatch.setattr(agent, "_depth", agent.MAX_DEPTH)
    script(agent, monkeypatch, [call("task", {"instruction": "x"}), say("I'll do it myself")])
    _, session = agent.run_agent("go", guards=[])
    tool_result = [m for m in session.messages() if m["role"] == "tool"][0]
    assert "depth limit" in tool_result["content"]
