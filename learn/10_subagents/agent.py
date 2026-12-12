"""Step 10 -- subagents: a fresh context window per subtask.

The `task` tool runs ANOTHER agent loop -- the same run_agent() -- with its own empty session
and a smaller tool set, and hands back only its final answer. The parent asked a question and
got a paragraph; the child's twenty tool calls never touched the parent's context.

That is the whole point of delegation. It is not about parallelism or cleverness: it is that
reading thirty files to find one function fills a context window with text you will never
mention again, and a child can do that reading and throw its window away.

Run:   uv run learn/10_subagents/agent.py "use a subagent to find which .py files mention 'def '"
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
from session import Session
from stream import Fold, parse_sse, post_stream

BASE_URL = os.environ.get("LEARN_BASE_URL", "http://localhost:11434/v1")
MODEL = os.environ.get("LEARN_MODEL", "qwen3-coder")
API_KEY = os.environ.get("LEARN_API_KEY", "ollama")
MAX_STEPS = 8
MAX_DEPTH = 2           # a child may delegate once more; its child may not
COMPACT_AT = int(os.environ.get("LEARN_COMPACT_AT", "24000"))   # characters in the view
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


# --- new: delegation -------------------------------------------------------------------------

# What a child gets by default: tools that can LOOK but not CHANGE anything. A researcher
# should not be able to write -- and that is enforced by the tools it is handed, not by asking
# it nicely in a prompt.
CHILD_TOOLS = ["get_time", "calculate", "read_file"]
_depth = 0     # how deep the CURRENT call is. A module global is enough for a synchronous loop.


@tools.tool
def task(instruction: str) -> str:
    """Delegate a self-contained piece of work to a sub-agent and get back a short answer.
    Worth it when the work needs to read a lot to produce a little. The sub-agent has its own
    context and cannot ask you questions, so state the task completely.

    Args:
        instruction: the complete, self-contained task for the sub-agent
    """
    global _depth
    if _depth >= MAX_DEPTH:
        # A refusal the model can read and act on -- do the work itself instead. A depth limit
        # is what stops an agent from delegating to itself forever.
        raise RuntimeError(f"delegation depth limit ({MAX_DEPTH}) reached; do this directly")
    allowed = CHILD_TOOLS + (["task"] if _depth + 1 < MAX_DEPTH else [])
    _depth += 1
    try:
        answer, _child_session = run_agent(
            instruction,
            registry=tools.subset(allowed),   # a smaller toolbox...
            session=Session(),                # ...and a FRESH, EMPTY context
            on_text=lambda t: None,           # the user sees the parent, not the child
        )
    finally:
        _depth -= 1
    return answer


# --- tools from MCP servers ------------------------------------------------------------------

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
                    "task": policy.ALLOW,
                    "write_file": policy.ASK})
# MCP tools are not in the rules, so they fall through to the default: ASK. That is deliberate.
# They are third-party code the model is about to run; trust is something you grant per tool.
GUARDS = [policy.PathGuard(ROOT)]


SUMMARY_PROMPT = (
    "Summarize this conversation so another assistant can continue it. This summary REPLACES "
    "it: anything you leave out is lost. Keep, verbatim, every identifier, file name, number "
    "and constraint the user gave (especially anything they said NOT to do). Drop pleasantries "
    "and tool output that no longer matters.\n\n")


def summarize_with_model(messages: list[dict]) -> str:
    """The summary prompt is the lever. A generic 'summarize this' loses exact details; this one
    names what must survive. (docs/EVALS.md measured the difference.)"""
    transcript = "\n".join(f"{m['role'].upper()}: {m.get('content') or m.get('tool_calls')}"
                           for m in messages)
    fold = Fold()
    for frame in parse_sse(post_stream(f"{BASE_URL}/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": SUMMARY_PROMPT + transcript}]}, API_KEY)):
        fold.push(frame)
    return fold.message().get("content") or ""


def run_agent(prompt: str, registry: Registry = tools, max_steps: int = MAX_STEPS,
              on_text: Callable[[str], None] = lambda t: None,
              gate: policy.Gate | None = None,
              guards: list | None = None,
              session: Session | None = None,
              summarize: Callable[[list[dict]], str] = summarize_with_model,
              compact_at: int = COMPACT_AT) -> tuple[str, Session]:
    gate = gate or GATE
    guards = GUARDS if guards is None else guards
    # --- new: the loop appends EVENTS; the session derives what the model sees ------------
    session = session if session is not None else Session()
    session.append("turn/start")
    session.append("user", message={"role": "user", "content": prompt})
    answer = "[stopped: hit max_steps]"

    for _ in range(max_steps):
        fold = Fold()
        chunks = post_stream(f"{BASE_URL}/chat/completions", {
            "model": MODEL, "messages": session.messages(), "tools": registry.schemas()},
            API_KEY)
        for frame in parse_sse(chunks):
            new_text = fold.push(frame)
            if new_text:
                on_text(new_text)            # the UI sees it NOW...
        message = fold.message()             # ...the loop sees the finished message
        session.append("assistant", message=message)

        calls = message.get("tool_calls") or []
        if not calls:
            answer = message.get("content") or ""
            break

        for call in calls:
            name, raw_args = call["function"]["name"], call["function"]["arguments"]
            try:
                # --- new: the call must pass the guards and the gate before it runs -----
                refusal = policy.check(name, json.loads(raw_args or "{}"), gate, guards)
                result = f"Error: {refusal}" if refusal else registry.call(name, raw_args)
            except Exception as exc:
                result = f"Error: {exc}"
            session.append("tool", message={"role": "tool", "tool_call_id": call["id"],
                                            "content": result})

    # LOGGED, not just noticed: compaction looks for these. (A real bug in dshpy/.)
    session.append("turn/end")
    # At a turn boundary only: compacting mid-turn could hide a tool call whose result has not
    # been sent yet, and the API rejects that history.
    if session.size() > compact_at:
        session.compact(summarize)
    return answer, session


if __name__ == "__main__":
    clients = []
    try:
        for server_name, command in MCP_SERVERS.items():
            client = McpClient(command).connect()
            clients.append(client)
            mounted = mount_mcp(tools, server_name, client)
            print(f"[mcp] {server_name}: {client.era} protocol {client.version}, "
                  f"{len(mounted)} tools")
        args = sys.argv[1:]
        path = None
        if "--session" in args:
            i = args.index("--session")
            path, args = args[i + 1], args[:i] + args[i + 2:]
        session = Session(path)
        if session.events:
            print(f"[session] resumed {path}: {len(session.events)} events")
        run_agent(" ".join(args) or "Use a subagent to read README.md and summarize it.",
                  on_text=lambda t: print(t, end="", flush=True), session=session)
        print()
    finally:
        for client in clients:
            client.close()                 # don't leave server processes behind
