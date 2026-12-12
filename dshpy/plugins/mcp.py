"""MCP servers as a plugin: each server's tools join `ctx.tools` like any other tool.

    {"plugin": mcp, "config": {"servers": {
        "text": ["python", "learn/08_mcp/example_server.py"],
        "git":  {"command": ["uvx", "mcp-server-git"], "required": True},
    }}}

An MCP tool then goes through the whole pipeline -- permission gate, guards, timeout,
telemetry -- with no special case anywhere, because to the registry it is just a tool. That
is the point of putting it behind `ctx.tools` rather than giving the loop an MCP branch.

DECISIONS THIS MAKES, AND WHY

  Namespacing    `mcp__<server>__<tool>`: two servers may both have `search`, and the name
                 should tell a reader of the transcript where a tool came from.
  Descriptions   capped and labelled with their origin. They are third-party text going
                 straight into the model's context -- the "tool poisoning" vector.
  Permissions    no entry in the default policy, so MCP tools fall through to "ask".
                 Trust in third-party code is granted per tool, on purpose.
  Startup        a server that fails to start is skipped with a warning, unless the config
                 marks it `required`. One broken optional server should not stop the agent.
  Teardown       effect-based: unmounting stops every server process and removes its tools.
  Cancellation   a tool call honors `exec.token`; on cancel the server is told via
                 `notifications/cancelled` rather than left finishing work nobody will read.
"""

from __future__ import annotations

import sys

from dshpy.mcp_protocol import McpClient
from dshpy.services.tools import define_tool

name = "mcp"
inject = ["tools"]

MAX_DESCRIPTION = 1000


class McpService:
    """`ctx.mcp`: which servers are connected, in which era, with which tools."""

    def __init__(self) -> None:
        self.servers: dict[str, dict] = {}
        self._clients: list[McpClient] = []   # for teardown checks; not part of the API

    def describe(self) -> str:
        return "\n".join(f"{n}: {s['era']} {s['version']}, {len(s['tools'])} tools"
                         for n, s in self.servers.items()) or "(no MCP servers)"


def apply(ctx, config=None) -> None:
    config = config or {}
    service = McpService()
    ctx.provide("mcp", service)

    for server_name, spec in (config.get("servers") or {}).items():
        spec = {"command": spec} if isinstance(spec, list) else dict(spec)
        try:
            client = McpClient(spec["command"], timeout=spec.get("timeout",
                                                                  config.get("timeout", 30.0)),
                               env=spec.get("env"))
            client.connect()
        except Exception as exc:                       # noqa: BLE001 - startup policy, below
            if spec.get("required"):
                raise RuntimeError(f"required MCP server {server_name!r} failed: {exc}") from exc
            print(f"[mcp] skipping {server_name!r}: {exc}", file=sys.stderr)
            continue
        ctx.effect(client.close)
        service._clients.append(client)

        registered = []
        for tool in client.list_tools():
            safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in tool["name"])
            tool_name = f"mcp__{server_name}__{safe}"[:64]
            description = (tool.get("description") or "")[:MAX_DESCRIPTION]

            def execute(args, exec_, _client=client, _remote=tool["name"]):
                return _client.call_tool(_remote, args, token=exec_.token) if exec_.token \
                    else _client.call_tool(_remote, args)

            ctx.effect(ctx.tools.register(define_tool(
                name=tool_name,
                description=f"[MCP server '{server_name}'] {description}",
                parameters={},
                input_schema=tool.get("inputSchema") or {"type": "object", "properties": {}},
                execute=execute,
            )))
            registered.append(tool_name)

        service.servers[server_name] = {"era": client.era, "version": client.version,
                                        "tools": registered, "instructions": client.instructions,
                                        "server_info": client.server_info}
