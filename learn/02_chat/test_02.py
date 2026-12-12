from conftest import FakeModel, text_reply


def test_the_whole_history_is_resent_every_turn(step, monkeypatch):
    agent = step("02_chat")
    model = FakeModel(text_reply("Hi Nived."), text_reply("Your name is Nived."))
    monkeypatch.setattr(agent, "post", model)

    messages = []
    agent.turn(messages, "my name is Nived")
    agent.turn(messages, "what is my name?")

    second = model.requests[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    assert second[0]["content"] == "my name is Nived", "the API only 'remembers' what you resend"


def test_the_reply_is_stored_as_the_message_dict_not_just_text(step, monkeypatch):
    agent = step("02_chat")
    monkeypatch.setattr(agent, "post", FakeModel(text_reply("ok")))
    messages = []
    agent.turn(messages, "hi")
    assert messages[-1] == {"role": "assistant", "content": "ok"}
