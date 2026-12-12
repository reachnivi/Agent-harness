"""Tests for the dshpy MCP plugin.

Servers used: the ladder's example server (both eras), throwaway edge-case servers written to
tmp_path, and -- in the interop test -- the official MCP SDK's own server.
"""

from __future__ import annotations

import json
import sys
import textwrap
import time
from pathlib import Path

import pytest

from dshpy.cancel import CancelToken
from dshpy.core.context import Runtime
from dshpy.plugins import mcp, permission
from dshpy.services import tools as tools_service

PY = sys.executable
EXAMPLE = str(Path(__file__).parent.parent / "learn" / "08_mcp" / "example_server.py")


def runtime_with(servers: dict, **config) -> Runtime:
    rt = Runtime()
    rt.mount(tools_service)
    rt.mount(mcp, {"servers": servers, **config})
    return rt


def edge_server(tmp_path, body: str) -> list[str]:
    path = tmp_path / f"edge_{abs(hash(body)) % 10_000}.py"
    path.write_text(textwrap.dedent(body))
    return [PY, "-I", str(path)]


# --- mounting ------------------------------------------------------------------------------


@pytest.mark.parametrize("flags,era", [([], "modern"), (["--legacy"], "legacy")])
def test_a_servers_tools_join_the_registry_in_either_era(flags, era):
    rt = runtime_with({"text": [PY, "-I", EXAMPLE, *flags]})
    try:
        assert set(rt.services["tools"].names()) >= {
            "mcp__text__word_count", "mcp__text__reverse", "mcp__text__explode"}
        assert rt.services["mcp"].servers["text"]["era"] == era
    finally:
        rt.dispose()


def test_an_mcp_tool_runs_through_the_ordinary_pipeline():
    rt = runtime_with({"text": [PY, "-I", EXAMPLE]})
    try:
        result = rt.services["tools"].execute("c1", "mcp__text__word_count",
                                              {"text": "one two three"})
        assert (result.content, result.is_error) == ("3", False)
    finally:
        rt.dispose()


def test_a_server_side_failure_is_an_error_result():
    rt = runtime_with({"text": [PY, "-I", EXAMPLE]})
    try:
        result = rt.services["tools"].execute("c1", "mcp__text__explode", {})
        assert result.is_error and "division by zero" in result.content
    finally:
        rt.dispose()


def test_descriptions_are_labelled_with_their_origin():
    rt = runtime_with({"text": [PY, "-I", EXAMPLE]})
    try:
        schema = next(s for s in rt.services["tools"].schemas()
                      if s["name"] == "mcp__text__reverse")
        assert schema["description"].startswith("[MCP server 'text']")
    finally:
        rt.dispose()


def test_a_nested_input_schema_reaches_the_model_intact(tmp_path):
    """Rebuilding from dshpy's flat parameter DSL would strip this to a bag of strings."""
    nested = {"type": "object", "required": ["filter"], "properties": {"filter": {
        "type": "object", "properties": {"tags": {"type": "array", "items": {"type": "string"}},
                                         "since": {"type": "string", "format": "date"}}}}}
    cmd = edge_server(tmp_path, f'''
        import json, sys
        SCHEMA = {json.dumps(nested)}
        for line in sys.stdin:
            m = json.loads(line)
            if "id" not in m: continue
            meth = m["method"]
            r = ({{"protocolVersion": "2025-11-25", "capabilities": {{}}}} if meth == "initialize"
                 else {{"tools": [{{"name": "search", "description": "d", "inputSchema": SCHEMA}}]}})
            if meth == "server/discover":
                print(json.dumps({{"jsonrpc": "2.0", "id": m["id"],
                                  "error": {{"code": -32601, "message": "nope"}}}}), flush=True)
                continue
            print(json.dumps({{"jsonrpc": "2.0", "id": m["id"], "result": r}}), flush=True)
    ''')
    rt = runtime_with({"s": cmd})
    try:
        schema = next(s for s in rt.services["tools"].schemas() if s["name"] == "mcp__s__search")
        assert schema["parameters"] == nested
    finally:
        rt.dispose()


# --- policy ---------------------------------------------------------------------------------


def test_mcp_tools_fall_through_to_ask(tmp_path):
    """Third-party code: trust is granted per tool, so the default must be to ask."""
    rt = runtime_with({"text": [PY, "-I", EXAMPLE]})
    asked = []
    rt.mount(permission, {"root": str(tmp_path), "ask": lambda e: asked.append(e.name) or False})
    try:
        result = rt.services["tools"].execute("c1", "mcp__text__reverse", {"text": "abc"})
        assert asked == ["mcp__text__reverse"]
        assert result.is_error and "declined" in result.content
    finally:
        rt.dispose()


# --- lifecycle ------------------------------------------------------------------------------


def test_unmounting_stops_the_server_and_removes_its_tools():
    rt = runtime_with({"text": [PY, "-I", EXAMPLE]})
    tools = rt.services["tools"]
    [client] = rt.services["mcp"]._clients
    assert client._proc.poll() is None, "the server should be running while mounted"

    rt.dispose()

    assert client._proc.poll() is not None, "the server process outlived its plugin"
    assert not any(n.startswith("mcp__") for n in tools.names())


def test_a_broken_optional_server_is_skipped(capsys):
    rt = runtime_with({"broken": [PY, "-c", "import sys; sys.exit(1)"],
                       "text": [PY, "-I", EXAMPLE]}, timeout=5)
    try:
        assert "mcp__text__reverse" in rt.services["tools"].names()
        assert "broken" not in rt.services["mcp"].servers
        assert "skipping 'broken'" in capsys.readouterr().err
    finally:
        rt.dispose()


def test_a_broken_required_server_stops_the_mount():
    with pytest.raises(RuntimeError, match="required MCP server 'broken'"):
        runtime_with({"broken": {"command": [PY, "-c", "import sys; sys.exit(1)"],
                                 "required": True}}, timeout=5)


# --- cancellation ----------------------------------------------------------------------------


def test_a_cancelled_call_returns_quickly(tmp_path):
    """The wait polls the token, so a stuck server costs the deadline, not 30 seconds.
    (That the server is TOLD is checked separately below, at the pipe.)"""
    cmd = edge_server(tmp_path, f'''
        import json, sys, time
        for line in sys.stdin:
            m = json.loads(line)
            if "id" not in m: continue
            meth = m["method"]
            if meth == "server/discover":
                r = {{"supportedVersions": ["2026-07-28"], "capabilities": {{}},
                      "resultType": "complete", "cacheScope": "private", "ttlMs": 0}}
            elif meth == "tools/list":
                r = {{"tools": [{{"name": "slow", "description": "d",
                                  "inputSchema": {{"type": "object", "properties": {{}}}}}}],
                      "resultType": "complete", "cacheScope": "private", "ttlMs": 0}}
            else:
                time.sleep(30)   # tools/call never finishes in time
                continue
            print(json.dumps({{"jsonrpc": "2.0", "id": m["id"], "result": r}}), flush=True)
    ''')
    rt = runtime_with({"s": cmd})
    try:
        token = CancelToken(timeout=0.3)
        started = time.monotonic()
        result = rt.services["tools"].execute("c1", "mcp__s__slow", {}, token=token)
        assert time.monotonic() - started < 5, "the call did not return when cancelled"
        assert result.is_error and result.meta.get("cancelled")
    finally:
        rt.dispose()


def test_cancellation_sends_notifications_cancelled():
    """Unit-level: what goes down the pipe when a token fires."""
    from dshpy.mcp_protocol import McpClient

    client = McpClient(["unused"])
    client.era, client.version = "modern", "2026-07-28"
    sent = []
    client._send = sent.append
    token = CancelToken()
    token.cancel("user pressed stop")
    with pytest.raises(Exception):
        client.request("tools/call", {"name": "x", "arguments": {}}, token=token)
    notes = [m for m in sent if m.get("method") == "notifications/cancelled"]
    assert notes and notes[0]["params"]["requestId"] == 1
    assert notes[0]["params"]["reason"] == "user pressed stop"


# --- interop with the official SDK ---------------------------------------------------------------


def test_interop_against_the_official_sdk_server(tmp_path):
    pytest.importorskip("mcp")
    ref = tmp_path / "ref.py"
    ref.write_text(textwrap.dedent('''
        from mcp.server.mcpserver.server import MCPServer
        server = MCPServer(name="ref")

        @server.tool()
        def add(a: int, b: int) -> int:
            """Add two integers."""
            return a + b

        server.run("stdio")
    '''))
    rt = runtime_with({"ref": [PY, "-I", str(ref)]})
    try:
        assert rt.services["mcp"].servers["ref"]["era"] == "modern"
        result = rt.services["tools"].execute("c1", "mcp__ref__add", {"a": 2, "b": 3})
        assert (result.content, result.is_error) == ("5", False)
    finally:
        rt.dispose()
