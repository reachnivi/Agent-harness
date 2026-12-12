"""Step 11 tests: the behaviors of steps 07-10, now delivered by plugins the loop never names.

Note how the model is faked: not by monkeypatching, but by MOUNTING A DIFFERENT `llm` PLUGIN.
That is the seam working as designed -- a test is just another configuration.
"""

import inspect
import json
import sys
import types

import pytest

from conftest import load_step


def say(text):
    return [{"choices": [{"delta": {"content": text}}]}]


def call(name, args, cid="c1"):
    return [{"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}}]}]


def fake_llm(*replies):
    """A scripted model, as a plugin. Records what each request offered and sent."""
    script, seen = list(replies), []

    def apply(ctx):
        class Llm:
            def stream(self, messages, tools):
                seen.append({"messages": json.loads(json.dumps(messages)),
                             "tools": sorted(t["function"]["name"] for t in tools)})
                return iter(script.pop(0))
        ctx.provide("llm", Llm())

    return types.SimpleNamespace(name="fake-llm", inject=[], apply=apply), seen


@pytest.fixture
def mods():
    return (load_step("11_plugins", "kernel"), load_step("11_plugins", "plugins"),
            load_step("11_plugins", "loop"))


def app_with(mods, llm_plugin, *extra):
    kernel, plugins, loop = mods
    app = kernel.App()
    app.mount(loop)
    app.mount(llm_plugin)
    app.mount(plugins.tool_registry)
    app.mount(plugins.core_tools, root=".")
    for plugin, config in extra:
        app.mount(plugin, **config)
    return app


def test_the_loop_never_mentions_any_capability(mods):
    """The structural claim of this step, checked rather than asserted in prose.

    Checks the CODE -- names, attributes, imports and string literals -- not the docstrings
    and comments, which deliberately name what the loop does not know about. (The first
    version of this test grepped the whole file and failed on the docstring explaining it.)
    """
    import ast

    tree = ast.parse(inspect.getsource(mods[2]))
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef))
                  and node.body and isinstance(node.body[0], ast.Expr)
                  and isinstance(node.body[0].value, ast.Constant)}
    words = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            words.add(node.id)
        elif isinstance(node, ast.Attribute):
            words.add(node.attr)
        elif isinstance(node, ast.alias):
            words.add(node.name)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) \
                and id(node) not in docstrings:
            words.add(node.value)
    code = " ".join(words).lower()
    for word in ("permission", "policy", "compact", "mcp", "subagent", "delegat", "print"):
        assert word not in code, f"loop.py's code mentions {word!r}: a capability leaked in"


def test_inject_activates_the_loop_after_its_dependencies(mods):
    kernel, plugins, loop = mods
    app = kernel.App()
    app.mount(loop)
    assert "loop" not in app.services and app.waiting() == {"loop": ["llm", "tools"]}
    llm, _ = fake_llm()
    app.mount(llm)
    app.mount(plugins.tool_registry)
    assert "loop" in app.services, "the loop should activate once llm and tools exist"


def test_an_agent_with_no_extra_plugins_still_works(mods):
    llm, _ = fake_llm(call("calculate", {"expression": "6*7"}), say("42"))
    app = app_with(mods, llm)
    answer, session = app.loop.run("6*7?")
    assert answer == "42"
    assert [m for m in session.messages() if m["role"] == "tool"][0]["content"] == "42"


def test_permissions_is_just_a_plugin(mods):
    _, plugins, _ = mods
    llm, _ = fake_llm(call("write_file", {"path": "x.txt", "content": "hi"}), say("ok"))
    app = app_with(mods, llm, (plugins.permissions,
                               {"rules": {"write_file": "ask"}, "ask": lambda n, a: False}))
    _, session = app.loop.run("write it")
    tool = [m for m in session.messages() if m["role"] == "tool"][0]
    assert tool["content"] == "Error: the user declined to run this tool"


def test_unmounting_removes_the_capability(mods):
    """Effects: dispose() undoes every registration."""
    llm, _ = fake_llm()
    app = app_with(mods, llm)
    assert "calculate" in app.tools.names()
    tools = app.tools
    app.dispose()
    assert tools.names() == [] and app.services == {}


def test_compaction_is_just_a_plugin(mods):
    _, plugins, _ = mods
    llm, _ = fake_llm(say("a " * 50), say("b " * 50), say("c"))
    app = app_with(mods, llm, (plugins.compaction,
                               {"at_chars": 1, "summarize": lambda m: "SUMMARY"}))
    session = None
    for prompt in ("one", "two", "three"):
        _, session = app.loop.run(prompt, session=session)
    assert any(e["kind"] == "summary" for e in session.events)


def test_subagents_is_just_a_plugin_and_the_child_starts_empty(mods):
    _, plugins, _ = mods
    llm, seen = fake_llm(call("task", {"instruction": "look around"}),
                         say("child found it"), say("parent done"))
    app = app_with(mods, llm, (plugins.subagents, {}))
    answer, _ = app.loop.run("a parent question with private context")
    assert answer == "parent done"
    assert [m["content"] for m in seen[1]["messages"]] == ["look around"]
    assert "write_file" in seen[0]["tools"] and "write_file" not in seen[1]["tools"]


def test_the_ui_shows_the_parent_and_hides_the_child(mods):
    _, plugins, _ = mods
    shown = []
    llm, _ = fake_llm(call("task", {"instruction": "x"}), say("CHILD TEXT"), say("PARENT TEXT"))
    app = app_with(mods, llm, (plugins.subagents, {}), (plugins.stream_ui, {"write": shown.append}))
    app.loop.run("go")
    assert shown == ["PARENT TEXT"]


def test_mcp_is_just_a_plugin_and_unmounting_stops_the_server(mods):
    _, plugins, _ = mods
    server = str(load_step.__globals__["LEARN"] / "11_plugins" / "example_server.py")
    llm, _ = fake_llm(call("mcp__text__reverse", {"text": "abc"}), say("done"))
    app = app_with(mods, llm, (plugins.mcp, {"servers": {"text": [sys.executable, "-I", server]}}))
    _, session = app.loop.run("reverse abc")
    assert [m for m in session.messages() if m["role"] == "tool"][0]["content"] == "cba"
    tools = app.tools
    app.dispose()
    assert not any(n.startswith("mcp__") for n in tools.names())
