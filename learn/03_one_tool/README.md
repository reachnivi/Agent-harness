# Step 03 — One tool, one round trip

**The one idea:** the model never executes anything. It *asks*; your code decides.

**New since step 02:** `diff -ru learn/02_chat learn/03_one_tool`

## Read this first

`ask()` in `agent.py`, top to bottom. The shape of a tool round trip is four messages and two
API calls:

```
user        "what time is it?"
assistant   tool_calls=[{id: call_1, function: {name: get_time, arguments: "{}"}}]
tool        tool_call_id=call_1, content="2026-12-12T15:00:00"     <- YOU produce this
assistant   "It's 3pm."
```

## Run it

```bash
uv run learn/03_one_tool/agent.py "what time is it?"
```

## Break it on purpose

- Change `tool_call_id` to `"wrong"`. Read the API error — you *will* cause it again, and you
  want to recognize it instantly.
- Delete the `description` from `TOOLS`. The model calls the tool less reliably, because the
  description is a prompt, not documentation.
- Use a model without tool support (`LEARN_MODEL=` an embedding model). It never asks — and it
  doesn't error either. Silent non-use is the failure, and it looks exactly like a bug in your
  code.

## What to notice

1. `arguments` is a **JSON string**, not an object. Generated token by token, it can be broken.
2. Call 2 is identical to call 1 with a longer list. That symmetry wants to be a loop.

*(The Anthropic API does this differently — tool calls are content blocks and all results go
back in ONE user message. The idea is identical; the wire is not. `dshpy/` supports both.)*
