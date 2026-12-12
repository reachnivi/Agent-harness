"""Step 05 -- the tool registry.

The loop below never mentions a tool by name. Adding a tool is one decorated function and
zero loop edits. That separation -- POLICY (the loop) from CAPABILITY (the tools) -- is the
first architectural idea in the ladder, and every later step leans on it.

Run:   uv run learn/05_tool_registry/agent.py "roll a d20 and tell me the time"
"""

import ast
import json
import operator
import os
import random
import sys
import urllib.request
from datetime import datetime

from registry import Registry

BASE_URL = os.environ.get("LEARN_BASE_URL", "http://localhost:11434/v1")
MODEL = os.environ.get("LEARN_MODEL", "qwen3-coder")
API_KEY = os.environ.get("LEARN_API_KEY", "ollama")
MAX_STEPS = 8


def post(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


# --- capability: tools describe themselves -------------------------------------------------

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
    return str(random.randint(1, sides))   # <- the whole cost of a new tool: this function


# --- policy: the loop, which no longer knows any tool's name --------------------------------

def run_agent(prompt: str, registry: Registry = tools,
              max_steps: int = MAX_STEPS) -> tuple[str, list[dict]]:
    messages = [{"role": "user", "content": prompt}]

    for _ in range(max_steps):
        reply = post(f"{BASE_URL}/chat/completions", {
            "model": MODEL, "messages": messages, "tools": registry.schemas(),
        })["choices"][0]
        message = reply["message"]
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
    answer, _ = run_agent(" ".join(sys.argv[1:]) or "Roll a d20 and tell me the time.")
    print(answer)
