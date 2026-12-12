"""Step 06 -- streaming.

Same loop as step 05. The only change is HOW the reply arrives: as a stream of fragments
shown the moment they exist, folded into the same message dict the loop already understood.
That the loop below barely changed is the point -- streaming is a transport concern.

Run:   uv run learn/06_streaming/agent.py "count to ten slowly, then roll a d20"
"""

import ast
import json
import operator
import os
import random
import sys
from datetime import datetime
from typing import Callable

from registry import Registry
from stream import Fold, parse_sse, post_stream

BASE_URL = os.environ.get("LEARN_BASE_URL", "http://localhost:11434/v1")
MODEL = os.environ.get("LEARN_MODEL", "qwen3-coder")
API_KEY = os.environ.get("LEARN_API_KEY", "ollama")
MAX_STEPS = 8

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


def run_agent(prompt: str, registry: Registry = tools, max_steps: int = MAX_STEPS,
              on_text: Callable[[str], None] = lambda t: None) -> tuple[str, list[dict]]:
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
            try:
                result = registry.call(call["function"]["name"], call["function"]["arguments"])
            except Exception as exc:
                result = f"Error: {exc}"
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})

    return "[stopped: hit max_steps]", messages


if __name__ == "__main__":
    run_agent(" ".join(sys.argv[1:]) or "Count to ten, then roll a d20.",
              on_text=lambda t: print(t, end="", flush=True))
    print()
