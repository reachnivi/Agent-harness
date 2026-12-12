"""A Model Context Protocol client over stdio, written from scratch. No SDK.

MCP lets an agent use tools that live in ANOTHER PROCESS, written by someone else, discovered
at runtime. You start a server as a subprocess, ask it what tools it has, and call them -- all
as JSON-RPC 2.0 messages, one per line, over its stdin and stdout.

THE WIRE (captured from the official SDK's client talking to its own server):

    -> {"jsonrpc":"2.0","id":2,"method":"tools/list","params":{"_meta":{...}}}
    <- {"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"add","description":"...",
                                                    "inputSchema":{...}}]}}
    -> {"jsonrpc":"2.0","id":3,"method":"tools/call",
        "params":{"name":"add","arguments":{"a":2,"b":3},"_meta":{...}}}
    <- {"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"5"}],
                                          "isError":false}}

TWO PROTOCOL ERAS, AND HOW TO TALK TO BOTH

    2025-11-25 and earlier ("legacy") open with a HANDSHAKE: `initialize`, then the client
    sends the notification `notifications/initialized`, and only then may it use tools.

    2026-07-28 ("modern") removed the handshake. Every request is self-contained and carries
    its protocol version, client info and capabilities in `params._meta`. An optional
    `server/discover` call tells you what the server supports.

    Real servers speak both, so a client has to find out which. The official SDK's rule, copied
    here: send `server/discover` at the newest version; if the answer names a modern version,
    go modern. ANYTHING ELSE -- "method not found", an unparseable result, a list with no modern
    version -- falls back to the legacy handshake. It is a DENYLIST: only positive evidence of
    a modern server counts. A network failure is never treated as evidence either way.
"""

import json
import queue
import subprocess
import threading
from typing import Any

MODERN_VERSIONS = ("2026-07-28",)
LEGACY_VERSION = "2025-11-25"
UNSUPPORTED_PROTOCOL_VERSION = -32022     # error code: "I don't speak that version"
CLIENT_INFO = {"name": "learn-agent", "version": "0.8"}


class McpError(RuntimeError):
    """A JSON-RPC error from the server -- the request itself failed."""

    def __init__(self, error: dict) -> None:
        super().__init__(f"MCP error {error.get('code')}: {error.get('message')}")
        self.code = error.get("code")
        self.data = error.get("data")


class McpClient:
    def __init__(self, command: list[str], timeout: float = 30.0) -> None:
        self.command = command
        self.timeout = timeout
        self.era: str | None = None          # "modern" or "legacy", decided by connect()
        self.version: str | None = None
        self.instructions: str | None = None
        self._next_id = 0
        self._proc: subprocess.Popen | None = None
        self._inbox: queue.Queue = queue.Queue()

    # --- transport: newline-delimited JSON over the subprocess's pipes -----------------------

    def _start(self) -> None:
        # stderr is NOT the protocol channel: servers log there. Leave it to the terminal.
        self._proc = subprocess.Popen(self.command, stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, text=True, bufsize=1)
        # A reader THREAD, so a hung or silent server cannot hang the agent: recv() waits on
        # a queue with a timeout instead of blocking forever on readline().
        threading.Thread(target=self._read_forever, daemon=True).start()

    def _read_forever(self) -> None:
        for line in self._proc.stdout:
            line = line.strip()
            if line:
                try:
                    self._inbox.put(json.loads(line))
                except json.JSONDecodeError:
                    pass                     # a stray non-JSON line: not a protocol message
        self._inbox.put(None)                # EOF: the server exited

    def _send(self, message: dict) -> None:
        self._proc.stdin.write(json.dumps(message) + "\n")
        self._proc.stdin.flush()

    def _request(self, method: str, params: dict | None = None) -> dict:
        """Send one request and wait for the response with the same id."""
        self._next_id += 1
        request_id = self._next_id
        params = dict(params or {})
        if self.era != "legacy":
            # Modern: every request is self-contained. (During negotiation the era is still
            # undecided, and server/discover must carry these too.)
            params["_meta"] = {
                "io.modelcontextprotocol/protocolVersion": self.version or MODERN_VERSIONS[-1],
                "io.modelcontextprotocol/clientInfo": CLIENT_INFO,
                "io.modelcontextprotocol/clientCapabilities": {},
            }
        message = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params:
            message["params"] = params
        self._send(message)

        while True:
            try:
                reply = self._inbox.get(timeout=self.timeout)
            except queue.Empty:
                raise TimeoutError(f"MCP server did not answer {method!r} "
                                   f"within {self.timeout}s") from None
            if reply is None:
                raise ConnectionError(f"MCP server exited while waiting for {method!r}")
            if reply.get("id") != request_id:
                continue                     # a notification or a stale reply; not ours
            if "error" in reply:
                raise McpError(reply["error"])
            return reply.get("result") or {}

    # --- connecting: work out which era the server speaks ------------------------------------

    def connect(self) -> "McpClient":
        self._start()
        try:
            result = self._request("server/discover")
        except McpError as exc:
            supported = (exc.data or {}).get("supported", []) if isinstance(exc.data, dict) else []
            mutual = [v for v in MODERN_VERSIONS if v in supported]
            if exc.code == UNSUPPORTED_PROTOCOL_VERSION and mutual:
                self.version = mutual[-1]    # modern, just not our newest: retry once
                result = self._request("server/discover")
            else:
                return self._legacy_handshake()     # every other error: the denylist
        # TimeoutError / ConnectionError propagate on purpose: an outage is not an era verdict.

        versions = result.get("supportedVersions") or []
        mutual = [v for v in MODERN_VERSIONS if v in versions]
        if not mutual:
            return self._legacy_handshake()  # answers discover, but advertises no modern version
        self.era, self.version = "modern", mutual[-1]
        self.instructions = result.get("instructions")
        return self

    def _legacy_handshake(self) -> "McpClient":
        self.era, self.version = "legacy", LEGACY_VERSION
        result = self._request("initialize", {"protocolVersion": LEGACY_VERSION,
                                              "capabilities": {}, "clientInfo": CLIENT_INFO})
        self.version = result.get("protocolVersion", LEGACY_VERSION)
        self.instructions = result.get("instructions")
        # A notification: no id, no reply. Required before the server will serve tools.
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return self

    # --- tools ------------------------------------------------------------------------------

    def list_tools(self) -> list[dict]:
        tools, cursor = [], None
        while True:                          # results can be paginated
            result = self._request("tools/list", {"cursor": cursor} if cursor else None)
            tools += result.get("tools") or []
            cursor = result.get("nextCursor")
            if not cursor:
                return tools

    def call_tool(self, name: str, arguments: dict) -> tuple[str, bool]:
        """Returns (text, is_error).

        Note the two different failure shapes. A JSON-RPC error means the REQUEST failed
        (unknown tool, bad params) and raises McpError. A tool that ran and failed returns a
        normal result with `isError: true` -- the same "failures are results" rule as step 04,
        built into the protocol.
        """
        result = self._request("tools/call", {"name": name, "arguments": arguments})
        if result.get("resultType", "complete") != "complete":
            # 2026-07-28 lets a server ask the client for input mid-call ("input_required").
            # Out of scope for this step -- say so plainly rather than pretend it succeeded.
            return f"server wanted {result['resultType']!r}, which this client doesn't support", True
        parts = []
        for block in result.get("content") or []:
            if block.get("type") == "text":
                parts.append(block["text"])
            else:
                parts.append(f"[{block.get('type')} content omitted]")
        return "\n".join(parts), bool(result.get("isError"))

    def close(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.stdin.close()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()

    def __enter__(self):
        return self.connect()

    def __exit__(self, *exc):
        self.close()
