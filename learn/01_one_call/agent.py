"""Step 01 -- one call.

An LLM API is an HTTP POST with a JSON body. That is the entire thing. Every SDK, framework
and harness you will ever use is convenience built on top of these few lines.

Run:   uv run learn/01_one_call/agent.py "say hello in five words"
       uv run learn/01_one_call/agent.py --raw "hi"     # see the whole response envelope
"""

import json
import os
import sys
import urllib.request

# Where the model lives. Defaults to a local Ollama, which speaks the OpenAI/DeepSeek format
# at /v1. Point these at https://api.deepseek.com/v1 (with a key) and nothing else changes.
BASE_URL = os.environ.get("LEARN_BASE_URL", "http://localhost:11434/v1")
MODEL = os.environ.get("LEARN_MODEL", "qwen3-coder")
API_KEY = os.environ.get("LEARN_API_KEY", "ollama")  # Ollama ignores it; real APIs need it


def post(url: str, payload: dict) -> dict:
    """Send JSON, get JSON back. This function is the whole 'SDK'."""
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def ask(prompt: str) -> str:
    response = post(f"{BASE_URL}/chat/completions", {
        "model": MODEL,
        # A LIST of messages, even for one question. Hold that thought -- step 02 is about
        # why it is a list.
        "messages": [{"role": "user", "content": prompt}],
    })
    # The answer is buried in an envelope. Run with --raw once to see all of it.
    return response["choices"][0]["message"]["content"]


if __name__ == "__main__":
    args = sys.argv[1:]
    raw = "--raw" in args
    prompt = " ".join(a for a in args if a != "--raw") or "Say hello in exactly five words."

    if raw:
        print(json.dumps(post(f"{BASE_URL}/chat/completions", {
            "model": MODEL, "messages": [{"role": "user", "content": prompt}]}), indent=2))
    else:
        print(ask(prompt))
