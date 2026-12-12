# Step 11 — Plugins: the loop stops growing

**The one idea:** every capability so far has edited the loop. Invert it: the loop exposes a
couple of **events**, and capabilities are **plugins** that listen to them. Adding one stops
meaning a loop edit.

**New since step 10:** `diff -ru learn/10_subagents learn/11_plugins` — this one is a refactor,
so the diff is large on purpose. Read the three new files instead:

| file | lines | what it is |
|---|---|---|
| `kernel.py` | ~120 | find services by name, wait on dependencies, events, undo |
| `loop.py` | ~70 | the agent loop, knowing nothing about any capability |
| `plugins.py` | ~200 | steps 05–10, each re-expressed as a plugin |

## Read this first

1. **Count the pressure.** Open `learn/10_subagents/agent.py` and look at `run_agent()`'s
   signature: nine parameters, plus a module-global `_depth`. Every one was a capability
   that had to be threaded through the loop.
2. `loop.py` — `run()` is 31 lines of code with 3 parameters, down from 41 and 9. Find the two events: `"tool/execute"` and `"turn/end"`.
3. `plugins.py` — find `permissions`: it's a listener that refuses by **not calling `next()`**.
4. `build_app()` in `agent.py` — the whole agent is a list of `app.mount(...)` calls.

## Run it

```bash
uv run learn/11_plugins/agent.py "what is 17 * 23?"
```

## The five ideas (the same ones `dshpy/core/` is built on)

1. A **plugin** is a name, an `inject` list, and `apply()`.
2. **Services are found by key** (`ctx.tools`, `ctx.llm`), never by import — so any of them can
   be replaced by mounting something else. The tests fake the model by *mounting a different
   `llm` plugin*, not by monkeypatching.
3. **`inject` replaces boot order.** `build_app()` mounts the loop *first*, before the things it
   needs. It waits.
4. **Events.** `emit` notifies; `waterfall` wraps — a listener can call `next()`, change the
   result, or refuse.
5. **Effects.** Everything a plugin registers is undone when it unmounts: tools removed, MCP
   server processes stopped.

## Break it on purpose

- Comment out `app.mount(plugins.permissions, ...)`. The agent now writes files without
  asking. Nothing else changed — which is the power and the danger in one line.
- Mount two plugins that both `provide("tools", ...)`. What should happen? (`dshpy/` refuses.)
- Add a capability: a `timing` plugin that wraps `"tool/execute"` and reports how long each
  tool took. Notice you don't open `loop.py`.

## What to notice

`test_the_loop_never_mentions_any_capability` parses `loop.py` and fails if its **code** names
any capability. The architecture's central claim is a test, not a hope.

**The cost:** you lose "go to definition" on `ctx.llm`, and there's a kernel to understand
before anything makes sense. Steps 01–10 were simpler. This only pays off once there are many
capabilities, several people, or more than one provider — knowing when you're there is the
actual skill.

## Where next

[`dshpy/`](../../dshpy) is this step at full scale: the same five ideas, plus streaming over two
wire protocols, a filesystem and shell behind swappable seams, persistence and fork, scoped
registration for subagents, MCP, and an eval harness. `dshpy/core/context.py` will now look
familiar instead of foreign. Start with [`docs/PLUGINS.md`](../../docs/PLUGINS.md).
