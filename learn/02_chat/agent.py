"""Step 02 -- conversation state.

The API is STATELESS. It remembers nothing between calls. The `messages` list is the agent's
entire memory, and your code owns it. Every feature you will read about later -- "memory",
"context windows", "compaction", "sessions" -- is something done to this list.

Run:   uv run learn/02_chat/agent.py        (type 'dump' to see the raw list, ctrl-D to quit)
"""

import json
import os
import urllib.request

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


def turn(messages: list[dict], user_text: str) -> str:
    """One turn: add your message, send the WHOLE list, add the reply. Returns the reply text."""
    messages.append({"role": "user", "content": user_text})

    # The WHOLE list, every time. This is why long conversations get expensive: you re-send
    # the entire transcript on every turn, and you pay for all of it again.
    response = post(f"{BASE_URL}/chat/completions", {"model": MODEL, "messages": messages})

    # Store the assistant message exactly as it came back, as a dict -- not just its text.
    # Right now that looks pointless. In step 03 the message also carries `tool_calls`, and
    # anyone who stored only the text will have thrown them away.
    reply = response["choices"][0]["message"]
    messages.append(reply)
    return reply.get("content") or ""


if __name__ == "__main__":
    messages: list[dict] = []        # <- THIS is the agent. Everything else is plumbing.
    print("Chat. 'dump' shows the raw list, ctrl-D quits.\n")
    while True:
        try:
            text = input("you> ").strip()
        except EOFError:
            break
        if text == "dump":
            print(json.dumps(messages, indent=2))
        elif text:
            print(f"bot> {turn(messages, text)}\n")
