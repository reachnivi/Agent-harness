# Step 10 — Subagents

**The one idea:** a subtask gets its own **fresh context window**. The parent hands over a
task and gets back a paragraph; the child's tool calls never touch the parent's context.

**New since step 09:** `diff -ru learn/09_context learn/10_subagents` — one tool (`task`) and
one registry method (`subset`). The child is the **same `run_agent()`**, called recursively.

## Read this first

`task()` in `agent.py`. Note the three arguments to the inner `run_agent`: a smaller registry,
a fresh `Session()`, and a silent `on_text`.

## Run it

```bash
uv run learn/10_subagents/agent.py "use a subagent to read README.md and summarize it"
```

## Why delegate at all

Not parallelism — that's a separate question. **Context.** Reading thirty files to find one
function fills a window with text the agent will never mention again. A child does the reading
and throws its window away. (`docs/EVALS.md`: delegation saves the *parent's* context but costs
more *total* tokens. It's a trade, not a free win.)

## Break it on purpose

- Pass the parent's session to the child instead of `Session()`. Delegation now saves nothing.
- Give the child `tools` instead of `tools.subset(...)`. A "researcher" can now write files.
- Set `MAX_DEPTH = 100` and ask it to delegate a task that itself says "delegate this".

## What to notice

The restriction is **structural**: the child is *handed* fewer tools. A prompt saying "please
don't write files" is a request; a registry without `write_file` is a fact.

This step added a module-global `_depth` and threaded `on_text` and `session` through. The loop
keeps growing knobs. Step 11 is about that.
