"""Step 04 -- the agentic loop.

Wrap step 03 in a loop and you have an agent. That is genuinely it. Everything after this step
is ergonomics, safety, or cost.

THE FOUR RULES (you will otherwise rediscover them painfully)

  1. Every tool result goes back before the next request, ONE `tool` message per call.
     (The Anthropic API inverts this: one message holding all results. Get the protocol's
     rule backwards and parallel tool calling degrades quietly -- no error.)
  2. EVERY tool call gets a result. Drop one and the API rejects the next request.
  3. Failures are RESULTS, not exceptions. The model reads "Error: ..." and adapts. Raising
     kills that recovery loop.
  4. BOUND the loop. An unbounded agent loop is an unbounded bill.

Run:   uv run learn/04_loop/agent.py "what is 17 * 23, and what time is it?"
"""

import ast
import json
import operator
import os
import sys
import urllib.request
from datetime import datetime

BASE_URL = os.environ.get("LEARN_BASE_URL", "http://localhost:11434/v1")
MODEL = os.environ.get("LEARN_MODEL", "qwen3-coder")
API_KEY = os.environ.get("LEARN_API_KEY", "ollama")
MAX_STEPS = 8                                                     # rule 4


def post(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


# --- tools, as the model sees them ------------------------------------------------------------

TOOLS = [
    {"type": "function", "function": {
        "name": "get_time",
        "description": "Get the current date and time.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "calculate",
        "description": "Evaluate an arithmetic expression. Use this instead of mental math.",
        "parameters": {"type": "object", "required": ["expression"], "properties": {
            "expression": {"type": "string", "description": "e.g. '17 * 23'"}}}}},
]


# --- tools, as your code sees them ----------------------------------------------------------

def get_time() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.USub: operator.neg}


def calculate(expression: str) -> str:
    """NOT eval(). The expression is model-generated text -- untrusted input by definition --
    and eval() on untrusted input is arbitrary code execution. So: parse, then allow ONLY
    numbers and arithmetic. An allowlist is the only input validation that works."""
    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = walk(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("exponent too large")   # 2**10**9 is a denial of service
            return _OPS[type(node.op)](walk(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        raise ValueError(f"not allowed: {type(node).__name__}")
    return str(walk(ast.parse(expression, mode="eval").body))


def dispatch(name: str, args: dict) -> str:
    """Raises on anything wrong. That is fine: rule 3 means the loop catches it."""
    if name == "get_time":
        return get_time()
    if name == "calculate":
        return calculate(args["expression"])
    raise ValueError(f"unknown tool {name!r}")


# --- THE LOOP. This is the whole lesson. -----------------------------------------------------

def run_agent(prompt: str, max_steps: int = MAX_STEPS) -> tuple[str, list[dict]]:
    messages = [{"role": "user", "content": prompt}]

    for _ in range(max_steps):                                        # rule 4
        reply = post(f"{BASE_URL}/chat/completions",
                     {"model": MODEL, "messages": messages, "tools": TOOLS})["choices"][0]
        message = reply["message"]
        messages.append(message)

        calls = message.get("tool_calls") or []
        if not calls:
            return message.get("content") or "", messages

        for call in calls:                                            # rule 2: all of them
            try:
                args = json.loads(call["function"]["arguments"] or "{}")
                result = dispatch(call["function"]["name"], args)
            except Exception as exc:                                  # rule 3
                # Includes malformed JSON arguments: the model wrote them token by token.
                result = f"Error: {exc}"
            messages.append({"role": "tool", "tool_call_id": call["id"],   # rule 1
                             "content": result})

    return "[stopped: hit max_steps]", messages


if __name__ == "__main__":
    answer, history = run_agent(" ".join(sys.argv[1:]) or "What is 17 * 23, and what time is it?")
    for m in history:
        if m.get("tool_calls"):
            print("  calls:", [c["function"]["name"] for c in m["tool_calls"]])
    print(answer)
