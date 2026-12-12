import pytest

from conftest import FakeModel, load_step, text_reply, tool_reply


@pytest.fixture
def agent():
    return load_step("05_tool_registry")


def test_schema_is_derived_from_the_signature(agent):
    schema = next(s for s in agent.tools.schemas() if s["function"]["name"] == "calculate")
    fn = schema["function"]
    assert fn["description"].startswith("Evaluate an arithmetic expression")
    assert fn["parameters"]["required"] == ["expression"]
    assert fn["parameters"]["properties"]["expression"]["description"].startswith("an arithmetic")


def test_a_default_makes_an_argument_optional_and_types_map(agent):
    fn = next(s["function"] for s in agent.tools.schemas() if s["function"]["name"] == "roll_dice")
    assert fn["parameters"]["required"] == []
    assert fn["parameters"]["properties"]["sides"]["type"] == "integer"


def test_a_new_tool_needs_no_loop_change(agent, monkeypatch):
    """The whole point: register on a fresh registry, run the SAME loop function."""
    from registry import Registry

    reg = Registry()

    @reg.tool
    def shout(text: str) -> str:
        """Uppercase some text."""
        return text.upper()

    model = FakeModel(tool_reply(("a", "shout", '{"text": "hi"}')), text_reply("done"))
    monkeypatch.setattr(agent, "post", model)
    agent.run_agent("go", registry=reg)
    assert model.requests[1]["messages"][-1]["content"] == "HI"
    assert [t["function"]["name"] for t in model.requests[0]["tools"]] == ["shout"]


def test_unknown_tools_and_bad_arguments_are_results(agent, monkeypatch):
    model = FakeModel(tool_reply(("a", "nope", "{}"), ("b", "calculate", '{"wrong_arg": 1}')),
                      text_reply("ok"))
    monkeypatch.setattr(agent, "post", model)
    _, history = agent.run_agent("go")
    assert "unknown tool" in history[2]["content"]
    assert history[3]["content"].startswith("Error:")
