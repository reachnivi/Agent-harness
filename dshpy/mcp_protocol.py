"""The MCP wire protocol over stdio, for the plugin harness. No SDK.

`learn/08_mcp/mcp_client.py` is the readable version of this, and the place to learn the
protocol. This file is the same protocol with what a harness needs on top:

  - cancellation: a waiting call polls the harness's CancelToken, and on cancel tells the
    server with `notifications/cancelled` instead of just walking away from the request
  - a per-request timeout, so a hung server costs one call rather than the whole agent
  - server identity and instructions captured for introspection

The protocol facts were taken from recordings of the official MCP SDK (v2.3.0) client talking
to its own server, and both eras are covered by interop tests against that SDK.

ERAS

    2025-11-25 and earlier open with `initialize` -> `notifications/initialized`.
    2026-07-28 is stateless: every request carries version, client info and capabilities in
    `params._meta`, and `server/discover` is optional. The client probes discover and goes
    modern only on positive evidence; anything else falls back to the handshake (the official
    SDK's denylist rule). A transport failure propagates -- an outage is not an era verdict.
"""

from __future__ import annotations

import json
import queue
import subprocess
import threading
import time
from typing import Any

from dshpy.cancel import NEVER, Cancelled, CancelToken

MODERN_VERSIONS = ("2026-07-28",)
LEGACY_VERSION = "2025-11-25"
UNSUPPORTED_PROTOCOL_VERSION = -32022
CLIENT_INFO = {"name": "dshpy", "version": "0.1"}
_POLL = 0.05  # how often a waiting call checks its cancel token


class McpError(RuntimeError):
    """The server returned a JSON-RPC error: the request itself failed."""

    def __init__(self, error: dict) -> None:
        super().__init__(f"MCP error {error.get('code')}: {error.get('message')}")
        self.code = error.get("code")
        self.data = error.get("data")


class McpToolError(RuntimeError):
    """The tool ran on the server and reported failure (`isError: true`)."""


class McpClient:
    def __init__(self, command: list[str], *, timeout: float = 30.0,
                 env: dict[str, str] | None = None) -> None:
        self.command = command
        self.timeout = timeout
        self.env = env
        self.era: str | None = None
        self.version: str | None = None
        self.instructions: str | None = None
        self.server_info: dict = {}
        self._next_id = 0
        self._proc: subprocess.Popen | None = None
        self._inbox: queue.Queue = queue.Queue()
        self._write_lock = threading.Lock()

    # --- transport ------------------------------------------------------------------------

    def _start(self) -> None:
        # stderr is the server's log channel, not the protocol: leave it to the terminal.
        self._proc = subprocess.Popen(self.command, stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, text=True, bufsize=1,
                                      env=self.env)
        threading.Thread(target=self._read_forever, daemon=True,
                         name=f"mcp-reader-{self.command[0]}").start()

    def _read_forever(self) -> None:
        assert self._proc and self._proc.stdout
        for line in self._proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                self._inbox.put(json.loads(line))
            except json.JSONDecodeError:
                continue
        self._inbox.put(None)  # EOF

    def _send(self, message: dict) -> None:
        assert self._proc and self._proc.stdin
        with self._write_lock:
            self._proc.stdin.write(json.dumps(message) + "\n")
            self._proc.stdin.flush()

    def _meta(self) -> dict:
        return {
            "io.modelcontextprotocol/protocolVersion": self.version or MODERN_VERSIONS[-1],
            "io.modelcontextprotocol/clientInfo": CLIENT_INFO,
            "io.modelcontextprotocol/clientCapabilities": {},
        }

    def request(self, method: str, params: dict | None = None,
                token: CancelToken = NEVER) -> dict:
        self._next_id += 1
        request_id = self._next_id
        params = dict(params or {})
        if self.era != "legacy":
            params["_meta"] = self._meta()
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params:
            message["params"] = params
        self._send(message)

        deadline = time.monotonic() + self.timeout
        while True:
            if token.is_set():
                # Tell the server, so it can stop the work -- walking away from a request
                # leaves the server finishing something nobody will read.
                self._notify("notifications/cancelled",
                             {"requestId": request_id, "reason": token.reason})
                raise Cancelled(token.reason)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._notify("notifications/cancelled",
                             {"requestId": request_id, "reason": "client timeout"})
                raise TimeoutError(f"MCP server did not answer {method!r} in {self.timeout}s")
            try:
                reply = self._inbox.get(timeout=min(_POLL, remaining))
            except queue.Empty:
                continue
            if reply is None:
                raise ConnectionError(f"MCP server exited while waiting for {method!r}")
            if reply.get("id") != request_id:
                continue  # a notification, or a late reply to a cancelled request
            if "error" in reply:
                raise McpError(reply["error"])
            return reply.get("result") or {}

    def _notify(self, method: str, params: dict) -> None:
        if self.era != "legacy":
            params = {**params, "_meta": self._meta()}
        try:
            self._send({"jsonrpc": "2.0", "method": method, "params": params})
        except (BrokenPipeError, ValueError, OSError):
            pass  # the server is already gone; nothing to tell

    # --- connecting -------------------------------------------------------------------------

    def connect(self) -> "McpClient":
        self._start()
        try:
            result = self.request("server/discover")
        except McpError as exc:
            supported = exc.data.get("supported", []) if isinstance(exc.data, dict) else []
            mutual = [v for v in MODERN_VERSIONS if v in supported]
            if exc.code == UNSUPPORTED_PROTOCOL_VERSION and mutual:
                self.version = mutual[-1]
                result = self.request("server/discover")
            else:
                return self._legacy_handshake()

        mutual = [v for v in MODERN_VERSIONS if v in (result.get("supportedVersions") or [])]
        if not mutual:
            return self._legacy_handshake()
        self.era, self.version = "modern", mutual[-1]
        self.instructions = result.get("instructions")
        self.server_info = (result.get("_meta") or {}).get("io.modelcontextprotocol/serverInfo") or {}
        return self

    def _legacy_handshake(self) -> "McpClient":
        self.era, self.version = "legacy", LEGACY_VERSION
        result = self.request("initialize", {"protocolVersion": LEGACY_VERSION,
                                             "capabilities": {}, "clientInfo": CLIENT_INFO})
        self.version = result.get("protocolVersion", LEGACY_VERSION)
        self.instructions = result.get("instructions")
        self.server_info = result.get("serverInfo") or {}
        self._notify("notifications/initialized", {})
        return self

    # --- tools ----------------------------------------------------------------------------

    def list_tools(self) -> list[dict]:
        tools, cursor = [], None
        while True:
            result = self.request("tools/list", {"cursor": cursor} if cursor else None)
            tools.extend(result.get("tools") or [])
            cursor = result.get("nextCursor")
            if not cursor:
                return tools

    def call_tool(self, name: str, arguments: dict, token: CancelToken = NEVER) -> str:
        """Return the tool's text. Raise McpToolError if it ran and failed, McpError if the
        request was rejected -- the pipeline turns both into an error result for the model."""
        result = self.request("tools/call", {"name": name, "arguments": arguments}, token=token)
        if result.get("resultType", "complete") != "complete":
            raise McpToolError(f"server returned resultType {result['resultType']!r}, "
                               f"which this client does not support")
        parts = []
        for block in result.get("content") or []:
            if block.get("type") == "text":
                parts.append(block.get("text", ""))
            else:
                parts.append(f"[{block.get('type')} content not shown]")
        text = "\n".join(parts)
        if result.get("isError"):
            raise McpToolError(text or "the tool reported an error")
        return text

    def close(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                assert self._proc.stdin
                self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except (subprocess.TimeoutExpired, OSError):
                self._proc.kill()
