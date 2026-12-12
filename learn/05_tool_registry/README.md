# Step 05 — The tool registry

**The one idea:** separate **policy** (the loop) from **capability** (the tools). The loop
stops knowing any tool's name.

**New since step 04:** `diff -ru learn/04_loop learn/05_tool_registry` — a new file
(`registry.py`), and the loop loses `TOOLS` and `dispatch()`.

## Read this first

1. `registry.py` — `Registry.tool()` derives the JSON Schema from the function signature.
2. `run_agent()` in `agent.py` — compare it to step 04's. It takes a `registry` and never says
   `"calculate"`.

## Run it

```bash
uv run learn/05_tool_registry/agent.py "roll a d20 and tell me the time"
```

## Do this

Add a tool of your own: one function, one `@tools.tool`. Count the lines you changed in the
loop. (Zero.)

## Break it on purpose

- Drop the type hint from `roll_dice(sides)`. The schema now says `string`, and a model may
  send `"20"`. That's why schemas come from the code — and why the code's types matter.
- Write a docstring with no summary line. The model gets an empty description and calls the
  tool worse.

## What to notice

Step 04 had **two lists that had to stay in sync**. A schema derived from the code cannot
drift from it. And a loop that takes a registry as an argument is a loop you can test with
fake tools — which is exactly what `test_a_new_tool_needs_no_loop_change` does.
