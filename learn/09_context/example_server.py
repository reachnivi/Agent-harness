"""A tiny MCP server, from scratch, so you can see the other side of the wire.

Run it on its own and type JSON at it -- it is just a program that reads one JSON-RPC message
per line on stdin and writes one per line on stdout:

    uv run learn/08_mcp/example_server.py
    {"jsonrpc":"2.0","id":1,"method":"tools/list"}

`--legacy` makes it behave like a pre-2026 server: it does not know `server/discover` and
insists on the `initialize` handshake. The client has to cope with both, and the tests run it
both ways.
"""

import json
import sys

LEGACY = "--legacy" in sys.argv
MODERN_VERSION, LEGACY_VERSION = "2026-07-28", "2025-11-25"

TOOLS = {
    "word_count": {
        "description": "Count the words in a piece of text.",
        "inputSchema": {"type": "object", "required": ["text"],
                        "properties": {"text": {"type": "string"}}},
        "run": lambda args: str(len(args["text"].split())),
    },
    "reverse": {
        "description": "Reverse a string.",
        "inputSchema": {"type": "object", "required": ["text"],
                        "properties": {"text": {"type": "string"}}},
        "run": lambda args: args["text"][::-1],
    },
    "explode": {
        "description": "Always fails. Exists to show what a tool error looks like.",
        "inputSchema": {"type": "object", "properties": {}},
        "run": lambda args: 1 / 0,
    },
}


def is_modern(params: dict) -> bool:
    """Which era is THIS request from? In 2026-07-28 every request says so in its own _meta;
    a legacy request has no such key. A dual-era server must decide per request -- there is no
    connection-wide state to consult any more, which is the whole point of going stateless."""
    meta = params.get("_meta") or {}
    return not LEGACY and "io.modelcontextprotocol/protocolVersion" in meta


def stamp(result: dict, params: dict, cacheable: bool = False) -> dict:
    """Add the fields 2026-07-28 REQUIRES, only when answering a modern request.

    This function exists because of an interop failure. The first version of this server
    omitted them; our own client is lenient and accepted the replies, so every test of our
    client against our server passed. The OFFICIAL client validates strictly and rejected them.
    A lenient client hides a sloppy server -- you only find out against a strict one.
    """
    if is_modern(params):
        result["resultType"] = "complete"
        if cacheable:                       # discover and list results may be cached
            result.update(cacheScope="private", ttlMs=0)
    return result


def handle(method: str, params: dict) -> dict:
    if method == "server/discover" and not LEGACY:
        return stamp({"supportedVersions": [MODERN_VERSION], "capabilities": {"tools": {}},
                      "instructions": "Text utilities."}, params, cacheable=True)
    if method == "initialize":
        return {"protocolVersion": LEGACY_VERSION, "capabilities": {"tools": {}},
                "serverInfo": {"name": "example", "version": "1.0"},
                "instructions": "Text utilities."}
    if method == "tools/list":
        return stamp({"tools": [{"name": n, "description": t["description"],
                                 "inputSchema": t["inputSchema"]} for n, t in TOOLS.items()]},
                     params, cacheable=True)
    if method == "tools/call":
        if "name" not in params:
            # A malformed REQUEST is a protocol error: the call never got as far as a tool.
            raise LookupError("tools/call requires a 'name'")           # -> a JSON-RPC error
        tool = TOOLS.get(params["name"])
        if tool is None:
            # An unknown tool is reported as a tool RESULT with isError, matching the official
            # SDK server. (This server first returned a JSON-RPC error here; the interop test
            # against the reference implementation is what showed the convention differs.)
            return stamp({"content": [{"type": "text", "text": f"Unknown tool: {params['name']}"}],
                          "isError": True}, params)
        try:
            text, is_error = tool["run"](params.get("arguments") or {}), False
        except Exception as exc:                                        # -> a tool RESULT
            text, is_error = f"tool failed: {exc}", True
        return stamp({"content": [{"type": "text", "text": text}], "isError": is_error}, params)
    raise NotImplementedError(method)


def main() -> None:
    for line in sys.stdin:
        if not line.strip():
            continue
        message = json.loads(line)
        if "id" not in message:
            continue                       # a notification (e.g. notifications/initialized)
        reply = {"jsonrpc": "2.0", "id": message["id"]}
        try:
            reply["result"] = handle(message["method"], message.get("params") or {})
        except NotImplementedError as exc:
            reply["error"] = {"code": -32601, "message": f"method not found: {exc}"}
        except LookupError as exc:
            reply["error"] = {"code": -32602, "message": str(exc)}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
