"""Step 08 tests. The interop tests at the bottom are the important ones: they check this
hand-written client and server against the OFFICIAL MCP SDK, in both directions and both
protocol eras -- the only tests in this repo that check against an implementation we didn't
write. They skip if the dev dependency `mcp` isn't installed."""

import asyncio
import json
import sys
import textwrap
from pathlib import Path

import pytest

from conftest import load_step

HERE = Path(__file__).parent
SERVER = str(HERE / "example_server.py")
PY = sys.executable


@pytest.fixture
def client_mod():
    return load_step("08_mcp", "mcp_client")


def write_server(tmp_path, body: str) -> list[str]:
    """A throwaway server for edge cases the example server doesn't model."""
    path = tmp_path / "edge_server.py"
    path.write_text(textwrap.dedent(body))
    return [PY, "-I", str(path)]


# --- negotiation --------------------------------------------------------------------------


def test_a_modern_server_is_spoken_to_without_a_handshake(client_mod):
    with client_mod.McpClient([PY, "-I", SERVER]) as c:
        assert (c.era, c.version) == ("modern", "2026-07-28")


def test_a_legacy_server_triggers_the_initialize_handshake(client_mod):
    with client_mod.McpClient([PY, "-I", SERVER, "--legacy"]) as c:
        assert (c.era, c.version) == ("legacy", "2025-11-25")
        assert [t["name"] for t in c.list_tools()] == ["word_count", "reverse", "explode"]


def test_discover_answered_with_no_modern_version_falls_back(client_mod, tmp_path):
    """The denylist: answering discover is not enough -- it must PROVE a modern version."""
    cmd = write_server(tmp_path, '''
        import json, sys
        for line in sys.stdin:
            m = json.loads(line)
            if "id" not in m: continue
            if m["method"] == "server/discover":
                r = {"supportedVersions": ["2025-11-25"], "capabilities": {}}
            elif m["method"] == "initialize":
                r = {"protocolVersion": "2025-11-25", "capabilities": {}}
            else:
                r = {"tools": []}
            print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": r}), flush=True)
    ''')
    with client_mod.McpClient(cmd) as c:
        assert c.era == "legacy"


def test_a_silent_server_times_out_instead_of_hanging(client_mod, tmp_path):
    cmd = write_server(tmp_path, "import sys, time\nfor _ in sys.stdin: time.sleep(60)\n")
    client = client_mod.McpClient(cmd, timeout=0.5)
    with pytest.raises(TimeoutError):
        client.connect()            # an outage is NOT an era verdict: it propagates
    client.close()


def test_a_server_that_dies_is_a_connection_error(client_mod, tmp_path):
    cmd = write_server(tmp_path, "import sys\nsys.exit(0)\n")
    client = client_mod.McpClient(cmd, timeout=5)
    with pytest.raises(ConnectionError):
        client.connect()
    client.close()


# --- tools ------------------------------------------------------------------------------------


def test_a_tool_failure_is_a_result_not_an_exception(client_mod):
    with client_mod.McpClient([PY, "-I", SERVER]) as c:
        assert c.call_tool("word_count", {"text": "a b c"}) == ("3", False)
        text, is_error = c.call_tool("explode", {})
        assert is_error and "division by zero" in text
        assert c.call_tool("nope", {})[1] is True       # matches the official server


# --- mounting MCP tools into the agent ---------------------------------------------------------


@pytest.fixture
def agent():
    return load_step("08_mcp")


def test_mcp_tools_are_namespaced_and_labelled(agent):
    registry_mod = load_step("08_mcp", "registry")
    reg = registry_mod.Registry()
    with load_step("08_mcp", "mcp_client").McpClient([PY, "-I", SERVER]) as c:
        names = agent.mount_mcp(reg, "text", c)
        assert names == ["mcp__text__word_count", "mcp__text__reverse", "mcp__text__explode"]
        description = reg.schemas()[0]["function"]["description"]
        assert description.startswith("[MCP server 'text']")
        assert reg.call("mcp__text__reverse", '{"text": "abc"}') == "cba"
        with pytest.raises(RuntimeError, match="division by zero"):
            reg.call("mcp__text__explode", "{}")


def test_an_mcp_tool_goes_through_the_gate_and_defaults_to_ask(agent, monkeypatch):
    """Third-party code: it must not run without the gate's say-so."""
    registry_mod = load_step("08_mcp", "registry")
    policy = load_step("08_mcp", "policy")
    reg = registry_mod.Registry()

    def sse(*frames):
        return b"".join(f"data: {json.dumps(f)}\n\n".encode() for f in frames) + b"data: [DONE]\n\n"

    bodies = [
        sse({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {
            "name": "mcp__text__word_count", "arguments": '{"text": "one two"}'}}]}}]}),
        sse({"choices": [{"delta": {"content": "done"}}]}),
    ]
    monkeypatch.setattr(agent, "post_stream", lambda u, p, k: [bodies.pop(0)])

    asked = []
    gate = policy.Gate({}, ask=lambda name, args: asked.append(name) or True)
    with load_step("08_mcp", "mcp_client").McpClient([PY, "-I", SERVER]) as c:
        agent.mount_mcp(reg, "text", c)
        _, history = agent.run_agent("count", registry=reg, gate=gate, guards=[])
    assert asked == ["mcp__text__word_count"]
    assert history[2]["content"] == "2"


# --- interop with the OFFICIAL MCP SDK -----------------------------------------------------------

REF_SERVER = '''
from mcp.server.mcpserver.server import MCPServer
server = MCPServer(name="ref", instructions="reference server")

@server.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

@server.tool()
def fail() -> str:
    """Always raises."""
    raise ValueError("deliberate")

server.run("stdio")
'''


def test_interop_our_client_against_the_official_server(client_mod, tmp_path):
    pytest.importorskip("mcp")
    ref = tmp_path / "ref_server.py"
    ref.write_text(REF_SERVER)
    with client_mod.McpClient([PY, "-I", str(ref)], timeout=30) as c:
        assert (c.era, c.version) == ("modern", "2026-07-28")
        assert c.instructions == "reference server"
        assert sorted(t["name"] for t in c.list_tools()) == ["add", "fail"]
        assert c.call_tool("add", {"a": 2, "b": 3}) == ("5", False)
        assert c.call_tool("fail", {})[1] is True


@pytest.mark.parametrize("flags,mode,expected_era", [
    ([], "auto", "modern"),              # their client negotiates modern with our server
    (["--legacy"], "auto", "legacy"),    # ...and falls back when our server is legacy-only
    ([], "legacy", "legacy"),            # ...and our server still speaks the old handshake
])
def test_interop_the_official_client_against_our_server(flags, mode, expected_era):
    pytest.importorskip("mcp")
    from mcp.client.client import Client
    from mcp.client.stdio import StdioServerParameters

    async def drive():
        params = StdioServerParameters(command=PY, args=["-I", SERVER, *flags])
        async with Client(params, mode=mode) as c:
            listed = await c.list_tools()
            ok = await c.call_tool("word_count", {"text": "one two three"})
            bad = await c.call_tool("explode", {})
            era = "modern" if c.session.discover_result is not None else "legacy"
            return [t.name for t in listed.tools], ok, bad, era

    names, ok, bad, era = asyncio.run(drive())
    assert names == ["word_count", "reverse", "explode"]
    assert ok.content[0].text == "3" and not ok.is_error
    assert bad.is_error
    assert era == expected_era
