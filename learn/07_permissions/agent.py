"""Step 07 -- permissions.

Now the agent can read and write files, so a tool call can actually hurt. Every call passes a
GUARD (invariants nobody may override) and a GATE (configurable allow / ask / deny) first.
A refusal is returned to the model as an ordinary result, and it adapts.

Run:   uv run learn/07_permissions/agent.py "read README.md, then write a summary to notes.txt"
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


# Read-only tools are cheap to allow; anything that changes the world asks a human.
GATE = policy.Gate({"get_time": policy.ALLOW, "calculate": policy.ALLOW,
                    "roll_dice": policy.ALLOW, "read_file": policy.ALLOW,
                    "write_file": policy.ASK})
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
    run_agent(" ".join(sys.argv[1:]) or "Read README.md and summarize it.",
              on_text=lambda t: print(t, end="", flush=True))
    print()
