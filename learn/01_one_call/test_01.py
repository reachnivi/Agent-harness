from conftest import FakeModel, text_reply


def test_ask_sends_one_user_message_and_returns_the_text(step, monkeypatch):
    agent = step("01_one_call")
    model = FakeModel(text_reply("hello there friend how are"))
    monkeypatch.setattr(agent, "post", model)

    assert agent.ask("hi") == "hello there friend how are"
    assert model.requests[0]["messages"] == [{"role": "user", "content": "hi"}]
    assert model.requests[0]["model"] == agent.MODEL
