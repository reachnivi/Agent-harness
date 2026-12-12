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
def agent():
    return load_step("09_context")


@pytest.fixture
def Session():
    return load_step("09_context", "session").Session


def run(agent, monkeypatch, bodies, prompt, **kw):
    sent = []

    def fake(url, payload, key):
        sent.append(json.loads(json.dumps(payload)))
        return [bodies.pop(0)]

    monkeypatch.setattr(agent, "post_stream", fake)
    answer, session = agent.run_agent(prompt, guards=[], **kw)
    return answer, session, sent


def test_a_session_survives_a_restart(agent, Session, monkeypatch, tmp_path):
    """Write in one process-lifetime, read in the next. Resume is just reading lines back."""
    path = tmp_path / "chat.jsonl"
    run(agent, monkeypatch, [say("Hi Ada.")], "my name is Ada", session=Session(path))

    _, _, sent = run(agent, monkeypatch, [say("Ada.")], "what is my name?", session=Session(path))
    assert [m["content"] for m in sent[0]["messages"]] == \
        ["my name is Ada", "Hi Ada.", "what is my name?"]


def test_turn_boundaries_are_logged(agent, monkeypatch):
    """The dshpy bug: compaction needs these IN THE LOG, not just noticed."""
    _, session, _ = run(agent, monkeypatch, [say("ok")], "hi")
    kinds = [e["kind"] for e in session.events]
    assert kinds[0] == "turn/start" and kinds[-1] == "turn/end"


def test_compaction_shortens_the_view_and_deletes_nothing(Session):
    s = Session()
    for i in range(3):
        s.append("turn/start")
        s.append("user", message={"role": "user", "content": f"question {i}" + " pad" * 50})
        s.append("assistant", message={"role": "assistant", "content": f"answer {i}"})
        s.append("turn/end")
    before_events, before_view = len(s.events), len(s.messages())

    assert s.compact(lambda msgs: "the user asked three questions", keep_last_turns=1)
    assert len(s.messages()) < before_view, "the view did not shrink"
    assert len(s.events) == before_events + 1, "events were deleted rather than shadowed"
    assert s.messages()[0]["content"].startswith("[Earlier conversation, summarized]")
    assert s.messages()[-1]["content"] == "answer 2", "the kept turn must survive intact"


def test_a_summary_renders_where_it_stands_not_at_the_end(Session):
    """The other dshpy bug: a replacement appended late must appear at its anchor."""
    s = Session()
    for i in range(2):
        s.append("turn/start")
        s.append("user", message={"role": "user", "content": f"q{i}"})
        s.append("turn/end")
    s.compact(lambda msgs: "S", keep_last_turns=1)
    assert [m["content"] for m in s.messages()] == ["[Earlier conversation, summarized]\nS", "q1"]


def test_compaction_waits_for_enough_turns(Session):
    s = Session()
    s.append("turn/start")
    s.append("user", message={"role": "user", "content": "only one turn"})
    s.append("turn/end")
    assert not s.compact(lambda m: "x", keep_last_turns=1)


def test_a_torn_last_line_costs_one_event_not_the_session(Session, tmp_path):
    path = tmp_path / "s.jsonl"
    s = Session(path)
    s.append("user", message={"role": "user", "content": "kept"})
    with path.open("a") as f:
        f.write('{"seq": 1, "kind": "assist')     # a crash mid-write
    assert [m["content"] for m in Session(path).messages()] == ["kept"]


def test_the_loop_compacts_at_a_turn_boundary(agent, Session, monkeypatch):
    session = Session()
    for i in range(3):
        run(agent, monkeypatch, [say("answer " * 40)], f"question {i}", session=session,
            summarize=lambda m: "SUMMARY", compact_at=10**9)
    run(agent, monkeypatch, [say("ok")], "last", session=session,
        summarize=lambda m: "SUMMARY", compact_at=1)
    assert any(e["kind"] == "summary" for e in session.events)
    assert "SUMMARY" in session.messages()[0]["content"]
