import json

import pytest

from conftest import load_step


def sse(*frames, done=True) -> bytes:
    body = b"".join(f"data: {json.dumps(f)}\n\n".encode() for f in frames)
    return body + (b"data: [DONE]\n\n" if done else b"")


def chunked(body: bytes, size: int):
    return [body[i:i + size] for i in range(0, len(body), size)]


@pytest.fixture
def stream():
    return load_step("06_streaming", "stream")


def test_a_frame_split_across_reads(stream):
    body = sse({"choices": [{"delta": {"content": "hello"}}]})
    assert list(stream.parse_sse(chunked(body, 3))) == list(stream.parse_sse([body]))


def test_a_multibyte_character_split_across_reads(stream):
    """chunk.decode() raises on this, and the input is valid."""
    body = sse({"choices": [{"delta": {"content": "café 😀"}}]})
    frames = list(stream.parse_sse(chunked(body, 1)))     # every possible split point
    assert frames[0]["choices"][0]["delta"]["content"] == "café 😀"


def test_tool_arguments_are_concatenated_then_parsed_once(stream):
    fold = stream.Fold()
    fold.push({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "c1", "function": {"name": "calculate", "arguments": '{"expr'}}]}}]})
    fold.push({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "function": {"arguments": 'ession": "2+2"}'}}]}}]})
    call = fold.message()["tool_calls"][0]
    assert call["function"]["name"] == "calculate"
    assert json.loads(call["function"]["arguments"]) == {"expression": "2+2"}


def test_two_interleaved_calls_are_kept_apart_by_index(stream):
    fold = stream.Fold()
    fold.push({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "a", "function": {"name": "t", "arguments": '{"x":'}},
        {"index": 1, "id": "b", "function": {"name": "t", "arguments": '{"y":'}}]}}]})
    fold.push({"choices": [{"delta": {"tool_calls": [
        {"index": 1, "function": {"arguments": "2}"}},
        {"index": 0, "function": {"arguments": "1}"}}]}}]})
    args = {c["id"]: json.loads(c["function"]["arguments"]) for c in fold.message()["tool_calls"]}
    assert args == {"a": {"x": 1}, "b": {"y": 2}}


def test_the_loop_streams_text_live_and_still_runs_tools(monkeypatch):
    agent = load_step("06_streaming")
    bodies = [
        sse({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "c1", "function": {"name": "calculate",
                                                  "arguments": '{"expression": "6*7"}'}}]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
        sse(*[{"choices": [{"delta": {"content": w}}]} for w in ["It ", "is ", "42."]]),
    ]
    monkeypatch.setattr(agent, "post_stream", lambda url, payload, key: chunked(bodies.pop(0), 5))

    shown = []
    answer, history = agent.run_agent("6*7?", on_text=shown.append)
    assert answer == "It is 42."
    assert shown == ["It ", "is ", "42."], "text must reach the UI fragment by fragment"
    assert history[2] == {"role": "tool", "tool_call_id": "c1", "content": "42"}
