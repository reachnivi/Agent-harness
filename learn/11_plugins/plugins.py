"""Every capability from steps 05-10, re-expressed as a plugin.

Each one is a `name`, an `inject` list, and an `apply()`. None of them is mentioned by
loop.py. Comment one out of the profile in agent.py and that capability is simply gone --
no code anywhere else changes.
"""

import ast
import json
import operator
import types
from datetime import datetime
from pathlib import Path

import policy as policy_lib
from mcp_client import McpClient
from registry import Registry
from session import Session
from stream import Fold, parse_sse, post_stream


def plugin(name: str, inject: list[str] | None = None):
    """Decorator: turn an apply() function into a plugin object."""
    def wrap(apply):
        return types.SimpleNamespace(name=name, inject=inject or [], apply=apply)
    return wrap


# --- the model: a SERVICE, so tests (or a different provider) mount a different one ---------

@plugin("llm")
def llm(ctx, base_url: str, model: str, api_key: str) -> None:
    class Llm:
        def stream(self, messages, tools):
            return parse_sse(post_stream(f"{base_url}/chat/completions",
                                         {"model": model, "messages": messages, "tools": tools},
                                         api_key))
    ctx.provide("llm", Llm())


@plugin("tools")
def tool_registry(ctx) -> None:
    ctx.provide("tools", Registry())


# --- step 05: tools ---------------------------------------------------------------------------

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.USub: operator.neg}


@plugin("core-tools", inject=["tools"])
def core_tools(ctx, root: str = ".") -> None:
    root_path = Path(root).resolve()
    reg = ctx.tools

    def get_time() -> str:
        """Get the current date and time."""
        return datetime.now().astimezone().isoformat(timespec="seconds")

    def calculate(expression: str) -> str:
        """Evaluate an arithmetic expression. Use this instead of mental math.

        Args:
            expression: an arithmetic expression, e.g. '17 * 23'
        """
        def walk(node):
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                return node.value
            if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
                right = walk(node.right)
                if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                    raise ValueError("exponent too large")
                return _OPS[type(node.op)](walk(node.left), right)
            if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
                return _OPS[type(node.op)](walk(node.operand))
            raise ValueError(f"not allowed: {type(node).__name__}")
        return str(walk(ast.parse(expression, mode="eval").body))

    def read_file(path: str) -> str:
        """Read a text file in the project.

        Args:
            path: file path, relative to the project root
        """
        return (root_path / path).read_text()[:20_000]

    def write_file(path: str, content: str) -> str:
        """Write a text file in the project, replacing its contents.

        Args:
            path: file path, relative to the project root
            content: the full new contents
        """
        (root_path / path).write_text(content)
        return f"wrote {len(content)} chars to {path}"

    for fn in (get_time, calculate, read_file, write_file):
        reg.tool(fn)
        ctx.effect(lambda n=fn.__name__: reg.remove(n))


# --- step 07: permissions -- a listener on the loop's tool waterfall ----------------------------

@plugin("permissions")
def permissions(ctx, root: str = ".", rules: dict | None = None,
                default: str = policy_lib.ASK, ask=policy_lib.ask_human) -> None:
    gate = policy_lib.Gate(rules or {}, default=default, ask=ask)
    guards = [policy_lib.PathGuard(Path(root))]

    def check(call, session, next):
        args = json.loads(call["function"]["arguments"] or "{}")
        refusal = policy_lib.check(call["function"]["name"], args, gate, guards)
        return f"Error: {refusal}" if refusal else next()   # refuse = don't call next()

    ctx.on("tool/execute", check)


# --- step 08: MCP -- tools from other processes ---------------------------------------------------

@plugin("mcp", inject=["tools"])
def mcp(ctx, servers: dict[str, list[str]]) -> None:
    for server_name, command in servers.items():
        client = McpClient(command).connect()
        ctx.effect(client.close)                 # unmounting stops the server process
        for tool in client.list_tools():
            safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in tool["name"])

            def call(arguments, _client=client, _name=tool["name"]):
                text, is_error = _client.call_tool(_name, arguments)
                if is_error:
                    raise RuntimeError(text)
                return text

            undo = ctx.tools.register_raw(
                f"mcp__{server_name}__{safe}"[:64],
                f"[MCP server '{server_name}'] {(tool.get('description') or '')[:500]}",
                tool.get("inputSchema") or {}, call)
            ctx.effect(undo)


# --- step 09: compaction -- a listener on turn/end -------------------------------------------------

@plugin("compaction", inject=["llm"])
def compaction(ctx, at_chars: int = 24_000, keep_last_turns: int = 1, summarize=None) -> None:
    prompt = ("Summarize this conversation so another assistant can continue it. This summary "
              "REPLACES it. Keep verbatim every identifier, file name, number and constraint "
              "the user gave. Drop pleasantries.\n\n")

    def summarize_with_model(messages):
        transcript = "\n".join(f"{m['role']}: {m.get('content') or m.get('tool_calls')}"
                               for m in messages)
        fold = Fold()
        for frame in ctx.llm.stream([{"role": "user", "content": prompt + transcript}], []):
            fold.push(frame)
        return fold.message().get("content") or ""

    def maybe_compact(session):
        if session.size() > at_chars:
            session.compact(summarize or summarize_with_model, keep_last_turns)

    ctx.on("turn/end", maybe_compact)


# --- step 10: subagents -- a tool that calls the loop recursively --------------------------------

@plugin("subagents", inject=["loop", "tools"])
def subagents(ctx, child_tools: list[str] | None = None, max_depth: int = 2) -> None:
    child_tools = child_tools or ["get_time", "calculate", "read_file"]
    depth = [0]          # owned by THIS plugin now -- the loop no longer carries a counter

    def task(arguments):
        if depth[0] >= max_depth:
            raise RuntimeError(f"delegation depth limit ({max_depth}) reached; do this directly")
        allowed = child_tools + (["task"] if depth[0] + 1 < max_depth else [])
        child = Session()
        child.child = True                # so a UI can tell a child's output from the parent's
        depth[0] += 1
        try:
            answer, _ = ctx.loop.run(arguments["instruction"], session=child,
                                     registry=ctx.tools.subset(allowed))
        finally:
            depth[0] -= 1
        return answer

    ctx.effect(ctx.tools.register_raw(
        "task",
        "Delegate a self-contained piece of work to a sub-agent and get back a short answer. "
        "Worth it when the work needs to read a lot to produce a little.",
        {"type": "object", "required": ["instruction"],
         "properties": {"instruction": {"type": "string"}}},
        task))


# --- the terminal -- a listener on "text" --------------------------------------------------------

@plugin("stream-ui")
def stream_ui(ctx, write=None) -> None:
    import sys

    write = write or (lambda t: (sys.stdout.write(t), sys.stdout.flush()))

    def show(text, session):
        if not getattr(session, "child", False):    # a subagent's text is not the user's answer
            write(text)

    ctx.on("text", show)
