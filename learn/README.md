# Learn to build an agent harness, one idea at a time

Eleven steps, from one HTTP POST to a plugin architecture. Each step is a **complete, runnable
folder** that adds **exactly one idea** to the one before it.

```bash
diff -ru learn/03_one_tool learn/04_loop      # the diff between two steps IS the lesson
```

No SDK anywhere — raw HTTP and hand-written protocols, so nothing is hidden. Every step runs
against a local model (Ollama) and has offline tests that need no model at all.

## The ladder

| step | the one idea | new file(s) | loop params |
|---|---|---|---|
| [01 one call](01_one_call) | an LLM API is an HTTP POST | `agent.py` | — |
| [02 chat](02_chat) | the messages list *is* the agent's memory | | — |
| [03 one tool](03_one_tool) | the model asks; your code executes | | — |
| [04 loop](04_loop) | wrap it in a loop → an agent. **The four rules.** | | 2 |
| [05 tool registry](05_tool_registry) | separate policy (loop) from capability (tools) | `registry.py` | 3 |
| [06 streaming](06_streaming) | show fragments now, fold them into a message | `stream.py` | 4 |
| [07 permissions](07_permissions) | a gate you configure, a guard you can't override | `policy.py` | 6 |
| [08 MCP](08_mcp) | tools from another process, discovered at runtime | `mcp_client.py`, `example_server.py` | 6 |
| [09 context](09_context) | a log of what happened, a view of what the model sees | `session.py` | 9 |
| [10 subagents](10_subagents) | a fresh context window per subtask | | 9 + a global |
| [11 plugins](11_plugins) | the loop stops growing: capabilities become plugins | `kernel.py`, `loop.py`, `plugins.py` | **3** |

Watch the last column (measured, not estimated). Every capability from step 05 to 10 gave the
loop another parameter, and its body doubled from 19 to 41 lines. Step 11 is the refactor that
stops that — and it only makes sense *because* you felt it happen. Then [`dshpy/`](../dshpy) is
step 11 at full scale.

## How to use a step

Every folder has a `README.md` with the same five sections:

1. **The one idea** — one sentence.
2. **Read this first** — which function, in what order. Usually under 50 lines.
3. **Run it** — one command.
4. **Break it on purpose** — two or three edits that fail in an instructive way. *This is where
   most of the learning is.* Code that works teaches less than code you watched fail.
5. **What to notice** — the thing that sets up the next step.

## Setup

```bash
ollama serve                         # in another terminal
ollama pull qwen3-coder              # any model with tool support
uv sync
uv run learn/01_one_call/agent.py "say hello in five words"
```

Pointing at a hosted API instead (DeepSeek, or anything OpenAI-compatible):

```bash
export LEARN_BASE_URL=https://api.deepseek.com/v1 LEARN_MODEL=deepseek-chat LEARN_API_KEY=...
```

## Tests

```bash
uv run pytest learn -v               # every step, offline, ~7 seconds
uv run pytest learn/08_mcp -v        # one step
```

Step 08's interop tests run this repo's MCP client **and** server against the official MCP SDK
in both directions and both protocol eras. They found two real bugs that testing our client
against our server could never have found — see [its README](08_mcp/README.md).

## Bugs these steps carry as lessons

Several "break it on purpose" exercises are bugs that actually happened while building this
repo. They are in the ladder because they are realistic, not hypothetical:

| bug | where it happened | step that teaches it |
|---|---|---|
| a fake recorded a request by reference, then saw a future the server never got | the ladder's own tests | 02 |
| `Path.resolve()` stopped detecting symlink loops on Python 3.13 | `dshpy/` | 07 |
| a lenient client hid a server that omitted required fields | step 08 itself | 08 |
| turn boundaries were noticed but not logged, so compaction never ran | `dshpy/` | 09 |
| a waterfall's `final` got an extra argument and every tool call failed | `dshpy/`, then step 11 | 11 |
