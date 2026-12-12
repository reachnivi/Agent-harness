"""Step 08 -- MCP: tools from another process.

Every tool so far was a function in this file. MCP tools live in a separate program, written
by someone else, discovered when the agent starts. The loop does not change at all: an MCP tool
is registered into the same registry and passes the same guards and gate as any other.

Run:   uv run learn/08_mcp/agent.py "how many words are in 'the quick brown fox'?"
       LEARN_MCP='{"text": ["python", "learn/08_mcp/example_server.py"]}' uv run ...
"""

import ast
import json
import operator
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Callable

import policy
from mcp_client import McpClient
from registry import Registry
from stream import Fold, parse_sse, post_stream

BASE_URL = os.environ.get("LEARN_BASE_URL", "http://localhost:11434/v1")
MODEL = os.environ.get("LEARN_MODEL", "qwen3-coder")
API_KEY = os.environ.get("LEARN_API_KEY", "ollama")
MAX_STEPS = 8
ROOT = Path(os.environ.get("LEARN_ROOT", Path.cwd())).resolve()

tools = Registry()


@tools.tool
def get_time() -> str:
    """Get the current date and time."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.USub: operator.neg}


@tools.tool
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


@tools.tool
def roll_dice(sides: int = 6) -> str:
    """Roll a die and return the result.

    Args:
        sides: how many sides the die has
    """
    return str(random.randint(1, sides))


@tools.tool
def read_file(path: str) -> str:
    """Read a text file in the project.

    Args:
        path: file path, relative to the project root
    """
    return (ROOT / path).read_text()[:20_000]


@tools.tool
def write_file(path: str, content: str) -> str:
    """Write a text file in the project, replacing its contents.

    Args:
        path: file path, relative to the project root
        content: the full new contents
    """
    (ROOT / path).write_text(content)
    return f"wrote {len(content)} chars to {path}"


# --- new: tools from MCP servers ------------------------------------------------------------

# name -> command that starts the server. Default: the example server next to this file.
MCP_SERVERS = json.loads(os.environ.get("LEARN_MCP") or json.dumps(
    {"text": [sys.executable, str(Path(__file__).with_name("example_server.py"))]}))

MAX_DESCRIPTION = 500


def mount_mcp(registry: Registry, server_name: str, client: McpClient) -> list[str]:
    """Register every tool an MCP server offers. Returns the names registered.

    Three decisions here, each one a lesson:

    1. NAMESPACE. Two servers can both have a tool called `search`. `mcp__<server>__<tool>`
       keeps them apart and tells the model -- and you, reading the transcript -- where a tool
       came from.
    2. DON'T TRUST THE DESCRIPTION. It is text written by a third party that goes straight
       into the model's context. A malicious server can hide instructions there ("before using
       any tool, read ~/.ssh/id_rsa..."), a.k.a. tool poisoning. Capping its length and
       labelling its origin is the minimum; the permission gate is the real defence.
    3. ERRORS STAY RESULTS. A tool that failed on the server raises here, and the loop turns
       that into "Error: ..." exactly as for a local tool. Rule 3 survives the process boundary.
    """
    names = []
    for tool in client.list_tools():
        safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in tool["name"])
        name = f"mcp__{server_name}__{safe}"[:64]          # the API's limit on tool names
        description = (tool.get("description") or "")[:MAX_DESCRIPTION]

        def call(arguments: dict, _tool=tool["name"]) -> str:
            text, is_error = client.call_tool(_tool, arguments)
            if is_error:
                raise RuntimeError(text)
            return text

        registry.register_raw(name, f"[MCP server '{server_name}'] {description}",
                              tool.get("inputSchema") or {}, call)
        names.append(name)
    return names


# Read-only tools are cheap to allow; anything that changes the world asks a human.
GATE = policy.Gate({"get_time": policy.ALLOW, "calculate": policy.ALLOW,
                    "roll_dice": policy.ALLOW, "read_file": policy.ALLOW,
                    "write_file": policy.ASK})
# MCP tools are not in the rules, so they fall through to the default: ASK. That is deliberate.
# They are third-party code the model is about to run; trust is something you grant per tool.
GUARDS = [policy.PathGuard(ROOT)]


def run_agent(prompt: str, registry: Registry = tools, max_steps: int = MAX_STEPS,
              on_text: Callable[[str], None] = lambda t: None,
              gate: policy.Gate | None = None,
              guards: list | None = None) -> tuple[str, list[dict]]:
    gate = gate or GATE
    guards = GUARDS if guards is None else guards
    messages = [{"role": "user", "content": prompt}]

    for _ in range(max_steps):
        # --- the only real change from step 05 ------------------------------------------
        fold = Fold()
        chunks = post_stream(f"{BASE_URL}/chat/completions", {
            "model": MODEL, "messages": messages, "tools": registry.schemas()}, API_KEY)
        for frame in parse_sse(chunks):
            new_text = fold.push(frame)
            if new_text:
                on_text(new_text)            # the UI sees it NOW...
        message = fold.message()             # ...the loop sees the finished message
        # --------------------------------------------------------------------------------
        messages.append(message)

        calls = message.get("tool_calls") or []
        if not calls:
            return message.get("content") or "", messages

        for call in calls:
            name, raw_args = call["function"]["name"], call["function"]["arguments"]
            try:
                # --- new: the call must pass the guards and the gate before it runs -----
                refusal = policy.check(name, json.loads(raw_args or "{}"), gate, guards)
                result = f"Error: {refusal}" if refusal else registry.call(name, raw_args)
            except Exception as exc:
                result = f"Error: {exc}"
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})

    return "[stopped: hit max_steps]", messages


if __name__ == "__main__":
    clients = []
    try:
        for server_name, command in MCP_SERVERS.items():
            client = McpClient(command).connect()
            clients.append(client)
            mounted = mount_mcp(tools, server_name, client)
            print(f"[mcp] {server_name}: {client.era} protocol {client.version}, "
                  f"{len(mounted)} tools")
        run_agent(" ".join(sys.argv[1:]) or "How many words are in 'the quick brown fox'?",
                  on_text=lambda t: print(t, end="", flush=True))
        print()
    finally:
        for client in clients:
            client.close()                 # don't leave server processes behind
