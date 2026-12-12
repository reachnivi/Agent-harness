"""Step 03 -- one tool, one round trip.

The model NEVER executes anything. It returns a structured *request* to run something; your
code decides whether to run it, runs it, and sends the result back. The whole trust boundary
of an agent lives in that gap -- which is why permissions (step 07) are possible at all.

Run:   uv run learn/03_one_tool/agent.py "what time is it?"
"""

import json
import os
import sys
import urllib.request
from datetime import datetime

BASE_URL = os.environ.get("LEARN_BASE_URL", "http://localhost:11434/v1")
MODEL = os.environ.get("LEARN_MODEL", "qwen3-coder")
API_KEY = os.environ.get("LEARN_API_KEY", "ollama")


def post(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


# The tool as the MODEL sees it: a name, a description, and a JSON Schema for its arguments.
# This dict is sent with every request -- it is prompt text with extra structure, so the
# `description` genuinely matters: it is how the model decides WHEN to call this.
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Get the current date and time. Use it whenever the user asks about "
                       "the current time, date, or day of the week.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}]


# The tool as YOUR CODE sees it: an ordinary function the model cannot reach. It can only ask.
def get_time() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def ask(question: str) -> str:
    messages = [{"role": "user", "content": question}]

    # --- call 1: ask, with tools available ---------------------------------------------------
    reply = post(f"{BASE_URL}/chat/completions",
                 {"model": MODEL, "messages": messages, "tools": TOOLS})["choices"][0]
    message = reply["message"]

    # finish_reason "tool_calls" means: run something for me before I can answer.
    if reply["finish_reason"] != "tool_calls":
        return message.get("content") or ""

    # Keep the assistant message -- tool_calls and all -- in the history. This is the payoff
    # of step 02 storing the whole dict rather than just the text.
    messages.append(message)

    for call in message["tool_calls"]:
        # `arguments` is a JSON *string*, not an object. The model writes it token by token,
        # so it has to be parsed -- and can be malformed. (Step 04 deals with that.)
        args = json.loads(call["function"]["arguments"] or "{}")
        result = get_time() if call["function"]["name"] == "get_time" else f"unknown tool"

        # The result goes back as a `tool` message whose tool_call_id matches the request.
        # That id is the correlation key: get it wrong and the API rejects the request.
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})

    # --- call 2: same call, longer list ------------------------------------------------------
    # Identical to call 1 except the history now holds the result. That symmetry is the hint
    # that this wants to be a loop -- which is step 04.
    reply = post(f"{BASE_URL}/chat/completions",
                 {"model": MODEL, "messages": messages, "tools": TOOLS})["choices"][0]
    return reply["message"].get("content") or ""


if __name__ == "__main__":
    print(ask(" ".join(sys.argv[1:]) or "What time is it?"))
