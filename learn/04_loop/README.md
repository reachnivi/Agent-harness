# Step 04 — The agentic loop

**The one idea:** wrap step 03 in a loop and you have an agent. That is genuinely all an agent
is. Everything after this is ergonomics, safety, or cost.

**New since step 03:** `diff -ru learn/03_one_tool learn/04_loop` — a `for`, a second tool,
and error handling.

## Read this first

`run_agent()` — ~20 lines. If you can rewrite it from memory, you understand agents.

## The four rules

1. **Every result goes back before the next request**, one `tool` message per call. *(Anthropic
   inverts this — one message, all results. Backwards in either protocol degrades parallel
   tool calls with no error.)*
2. **Every tool call gets a result.** Drop one and the next request is rejected.
3. **Failures are results, not exceptions.** The model reads `Error: …` and adapts.
4. **Bound the loop.** Unbounded loop, unbounded bill.

## Run it

```bash
uv run learn/04_loop/agent.py "what is 17 * 23, and what time is it?"
```

Watch for **one** assistant turn with **two** tool calls. That's parallel tool calling.

## Break it on purpose

- Delete the `try/except`. Ask it to calculate `1/0`. Compare a crash to a recovery.
- Set `MAX_STEPS = 1000` and give it something open-ended.
- Add a third tool. Notice you have to edit **both** `TOOLS` and `dispatch()` — two places in
  the loop's own file. Step 05 removes exactly that.

## What to notice

`calculate()` is an AST allowlist, not `eval()`. Tool arguments are model-written text —
untrusted input by definition. The model doesn't have to be malicious; it only has to repeat
something a user pasted.
