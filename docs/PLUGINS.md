# The plugin pattern, and how `dshpy/` maps to DeepSeek Harness

`dshpy/` is a small Python port of the architecture behind
[`deepseek-ai/deepseek-harness`](https://github.com/deepseek-ai/deepseek-harness) (MIT,
TypeScript), which is built on **Cordis** and whose thesis is *everything is a plugin* — the
model adapter, the tool registry, the session log, **and the agent loop itself**.

This repo now contains both a hand-written harness (`stages/`, `harness/`) and a plugin one
(`dshpy/`), doing the same job. Reading them against each other is the point.

## Cordis in five ideas

| # | Idea | Where it lives here |
|---|---|---|
| 1 | A plugin is an object with `inject` and `apply(ctx)` | every file in `dshpy/plugins/` and `dshpy/services/` |
| 2 | A context is a repository of services; plugins find each other **by key**, never by import | `dshpy/core/context.py` — `Context.__getattr__`, `ctx.provide` |
| 3 | `inject` replaces boot ordering: a plugin waits for its services, and deactivates if one disappears | `Runtime._settle`, `_on_service_lost` |
| 4 | Typed events with dispatch modes — `emit`, `waterfall`, `bail` | `dshpy/core/events.py` |
| 5 | Registrations are reversible effects | `dshpy/core/effects.py` |

### Why lookup-by-key is the whole trick

`from dshpy.plugins.llm_openai import OpenAIAdapter` welds the loop to one provider: the import
is a hard edge, and swapping the provider means editing the consumer.

`ctx.llm` does not. Whoever claimed the key is what you get, decided by configuration at boot.
The loop can be written, read and tested with no provider mounted at all.

The cost is real: you lose "go to definition" on `ctx.llm`. That is the price of a seam, and it
is why `inject` exists — it recovers at boot the guarantee the import used to give at import time.

### Why `waterfall` is the interesting dispatch mode

A `waterfall` listener receives `(*args, next)`:

```python
def listener(exec_, next):
    if not allowed(exec_):
        return Deny("policy")   # short-circuit: nothing below runs
    result = next()             # delegate to the rest of the chain
    return annotate(result)     # ...and you may still transform what comes back
```

Because `next()` is called *inside* the listener, a plugin can run code after the thing it
wraps. That single property is what lets permission policy, timeouts and result rewriting live
in plugins while the agent loop stays ignorant of all three.

## The tool pipeline

Every tool call runs this sequence. Each stage is an extension point; all are optional.

```
tools/pre-execute    (waterfall)  policy: allow / deny / ask      <- reorderable
  guards             (monotonic)  a final deny nothing can undo   <- NOT reorderable
    tools/execute    (waterfall)  around-dispatch: timeout, retry, metrics
      <tool body>
    tools/post-execute (waterfall) transform, block, annotate
tools/result         (emit)       observe the final outcome
```

### The gate/guard distinction, which is not pedantry

`tools/pre-execute` is **reorderable policy**. Listeners compose, and a plugin mounted later —
or one registered with `prepend=True` — can decline to delegate and thereby allow something an
earlier listener questioned. That is correct for policy, whose nature is that the answer
depends on configuration.

`ctx.tools.guard()` is a **monotonic final deny**. Once a guard denies, nothing can allow.

Put preferences in the gate and invariants in the guard. Path confinement belongs in the guard,
because no profile ordering should be able to switch it off. Put an invariant in the gate by
mistake and you are one badly-ordered config away from a bypass — which is how permission
systems grow holes. `tests/test_pipeline.py::test_a_guard_denies_and_cannot_be_overridden_by_later_policy`
pins this down.

## Services in this port

| Key | Provided by | Owns |
|---|---|---|
| `ctx.llm` | `services/llm.py` | the adapter seam, neutral vocabulary, `StreamChunk` protocol |
| `ctx.tools` | `services/tools.py` | tool registry + the pipeline above |
| `ctx.sessions` | `services/sessions.py` | append-only event log; model history is *derived* |
| `ctx.agent_loop` | `services/agent_loop.py` | the loop — itself just a plugin |
| `ctx.tokens` | `plugins/token_meter.py` | usage accounting, via the `llm/stream` waterfall |
| `ctx.fs` | `services/fs.py` | filesystem seam; `fs_local` is the provider |
| `ctx.shell` | `services/shell.py` | subprocess seam; `shell_local` is the provider |
| `ctx.persistence` | `services/persistence.py` | storing/reloading a log; JSONL backend |
| `ctx.compaction` | `services/compaction.py` | replacing a span of history with a summary |
| `ctx.subagents` | `services/subagents.py` | named registry of delegation providers |
| `ctx.mcp` | `plugins/mcp.py` | connected MCP servers, their era and tools |

dsh has many more (`ctx.agents`, `ctx.jobs`, `ctx.fs`, `ctx.sandbox`, `ctx.commands`,
`ctx.approval`, …). The four here are enough to show the shape.

## Streaming (phase 6)

`ctx.llm.stream()` returns an iterator of `StreamChunk`, ported near-verbatim from dsh:

```
block-start / text-delta / reasoning-delta / tool-call-delta / block-end / usage / finish
```

Three adapter rules, each fixing a real failure:

1. **`index` ties a delta to its block**, allocated in first-seen order and reused. A response
   interleaves text and several tool calls; without it you cannot tell whose delta you hold.
2. **Tool arguments stay raw JSON strings**, streamed as `arguments_delta`, parsed once at the
   end. Parsing a fragment is how you get a JSONDecodeError halfway through a reply.
3. **`usage` before `finish`, nothing after `finish`.** Consumers treat finish as terminal.

`BlockAssembler` is the one shared fold from chunks back to a `Completion`, so the loop (which
needs a finished message) and a UI (which wants deltas) read the same stream without either
reimplementing accumulation. `plugins/stream_ui.py` is the smallest consumer of the raw side.

**Two SSE dialects, one protocol.** OpenAI sends anonymous `data:` frames with fragmentary
`tool_calls[].function.arguments` and a `[DONE]` sentinel; Anthropic sends *named* events with
an explicit block lifecycle and the tool name on `content_block_start`. Both normalize to the
chunks above inside their adapter. `dshpy/sse.py` is the hand-written parser — the two tests
worth reading are the ones for a frame split across reads and a multi-byte character split
across reads, both valid input that a naive parser mangles.

**Failure normalization is the outermost layer.** An adapter may raise; `llm/stream` listeners
see the raw exception (retry needs it to tell a 503 from a 400); only at the very top is it
turned into a terminal `finish{error|aborted}`. Getting this order wrong — normalizing on the
inside — silently disables retry, which is exactly what happened on the first attempt.

## The filesystem and shell seams (phase 7)

Same three-role shape as `ctx.llm`: a contract (`services/fs.py`), a provider
(`plugins/fs_local.py`), and model-facing consumers (`plugins/tool_fs.py`). Pointing the agent
at a container becomes a config change rather than a fork of the tools.

**The intents are mutable objects, not positional arguments.** `fs/read-intent`,
`fs/write-intent` and `fs/edit-intent` each carry a dataclass that a listener may mutate before
calling `next()`. That is dsh's cooperative-listener idiom, and it is load-bearing: `next()`
takes no arguments, so a guard that needs to impose a version the caller never supplied has no
other way to do it. The first version of `fs.py` used positional args and needed an awkward
helper to work around exactly this.

**Path confinement moved out of `permission.py`.** It belongs next to the filesystem — it must
understand symlinks and roots, and it must cover every `ctx.fs` consumer rather than only tools
whose argument happens to be named `path`. It is still a *guard*, not a gate.

**Read-before-edit** is the version guard in action: `fs_guard` records the version of every
file read and imposes it on the next write. A model working from a copy it read three tool
calls ago will otherwise silently destroy whatever changed in between.

### Two bugs worth keeping in the record

- **Killing the process, not the group.** With `shell=True` the child is `/bin/sh -c ...`, and
  the shell may *fork* the real command. Terminating the shell leaves a grandchild holding the
  stdout pipe open, so `communicate()` then blocks until the orphan finishes on its own. The
  symptom is a timeout that reports success and still takes the full 30 seconds.
  `start_new_session=True` plus `os.killpg` is the fix.
- **`resolve()` anchors a relative path to the process cwd**, not to the agent's root. A
  confinement check that forgets this rejects `read_file("f.txt")` as an escape.

Both are in the tests now, which is the only reason they stay fixed.

## Persistence, fork and compaction (phase 8)

This phase is where the phase-3 decision pays off. Because the log is append-only and the model
view is *derived*, "save" is one appended line, "resume" is reading the lines back, and "fork"
is copying a prefix. None of them needed the agent loop touched.

**JSONL, not JSON.** A JSON array must be rewritten in full on every append and is unreadable
until the closing bracket. JSONL stays valid at every instant, so a crash costs at most the
line being written — and a torn final line is skippable rather than fatal. There is a test that
tears one.

**Fork only at a turn boundary.** A fork mid-turn leaves an assistant message asking for tools
whose results never arrive, and *both* wire protocols reject that as malformed. So the cut
point is a recorded `turn/end`, and an explicit one is validated rather than trusted.

**Compaction changes the projection, not the record.** Following dsh: three log-only events
(`compaction/start` / `summary` / `end`) bracket the operation, and the summary the model
actually sees rides on an ordinary `user/message` carrying
`surface_op={"op":"replace","start_seq":…,"end_seq":…}`. `derive_messages()` skips the shadowed
range; nothing is deleted. So a compacted session is still forkable at an earlier turn, still
auditable, still replayable — tested.

**The lock releases last, on purpose.** A crash mid-operation then leaves a `compaction/start`
with no matching `end`, which is detectable and clearable. Release first and a crash leaves an
`end` that falsely claims success, and you cannot tell a finished compaction from an abandoned
one by reading the log.

The system prompt is never shadowed: summarizing away an instruction silently changes the
agent's behavior for the rest of the session.

### One more bug worth keeping

`persistence_jsonl` first took `Path(session_id).name` to stay inside its directory. That *is*
safe — but `Path("../../escape").name` is `"escape"`, so a suspicious id was silently rewritten
and the caller read a different session than it asked for, with nothing reporting it. It now
refuses. Silent correction of suspicious input turns an attack into an unreproducible bug report.

## Scoped registration and subagents (phase 9)

`core/scope.py` is the kernel upgrade this document previously listed as omitted.

**A `ScopeKey` is an opaque object identity** — dsh uses the live Agent object and never
inspects it, and copying that exactly buys three things: no naming scheme to collide, no
opinion about what a scope *is* (so the same machinery scopes a session or a request later),
and lifetime by ownership rather than bookkeeping.

The visibility rule, in full:

> a registration with scope S is visible to S and nothing else;
> a registration with no scope is visible to everyone.

**Visibility is additive, so subtraction needs its own mechanism.** A subagent must not lose
the tools everyone already had merely by existing — so `ctx.tools.restrict(scope, allowed)` is
a separate filter. The first design re-registered a filtered *copy* of every tool into the
child's scope, which collided with the originals (global tools are visible inside every scope),
doubled the registry, and had to be undone item by item. One filter entry is exact and reverses
in one call.

**`ctx.subagents` is a named registry, not a single-provider seam** — unlike `ctx.fs` and
`ctx.shell`. dsh makes the same split, and the deciding question is simply whether the caller
needs to choose. "Read this file" has no selector; "delegate to *which* kind of agent" does.

**Capabilities are checked before the run and fail loud.** A provider that silently ignores a
requested depth limit is the worst case: nothing looks wrong until a recursive delegation burns
the budget, and the option you asked for was the one that would have told you.

**A depth limit is not a cycle guard.** Three agents delegating in a ring each stay at depth 1
while looping forever, so requests also carry their ancestry.

### Two things this surfaced

- **Inferring a scope from the calling context cannot work.** One `ToolsService` serves every
  context, so it holds the ctx it was *created* with and would scope every registration to that
  one regardless of the caller. `register(tool, scope=...)` is explicit instead. Magic that
  silently reads the wrong value is worse than an argument.
- **A shared event bus makes scope part of an event's contract.** A subagent emits
  `agent/stream` on the same bus, so `stream_ui` rendered the child's reply *and* the parent's
  — two answers to one question with no way to tell which was authoritative. The event now
  carries its scope.

## MCP (tools from other processes)

`plugins/mcp.py` connects MCP servers over stdio and registers each tool into `ctx.tools` as
`mcp__<server>__<tool>`. From there an MCP tool goes through the **ordinary** pipeline —
permission gate, guards, timeout, telemetry — with no special case anywhere. That is the
architecture paying off: MCP is a plugin that registers tools, not a branch in the loop.

Opt-in, as in dsh: `DS_MCP='{"text": ["python", "learn/08_mcp/example_server.py"]}'`.

**Two protocol eras.** 2026-07-28 removed the `initialize` handshake; every request now carries
its version, client info and capabilities in `params._meta`. `mcp_protocol.py` probes
`server/discover` and goes modern only on positive evidence, falling back to the handshake on
anything else — the official SDK's denylist rule. The wire facts came from **recordings of the
official SDK client talking to its own server**, not memory: the spec change postdates the
knowledge this was written with, and the spec site was unreachable from this environment.

Decisions worth knowing:

- **Descriptions are untrusted.** Third-party text straight into the model's context — the
  "tool poisoning" vector. Capped and labelled with their origin; the gate is the real defence.
- **MCP tools fall through to `ask`.** No default-policy entry: trust in third-party code is
  granted per tool.
- **A full JSON Schema passes through untouched.** `ToolDefinition` gained `input_schema`,
  because rebuilding from the flat parameter DSL would strip nested objects and arrays.
- **Cancellation tells the server.** A cancelled call sends `notifications/cancelled` rather
  than walking away from work the server is still doing.
- **A broken optional server is skipped**, not fatal, unless marked `required`.

`learn/08_mcp` is the readable version of the same protocol, and its interop tests found two
bugs that self-testing could not — see `learn/08_mcp/README.md`.

## What was deliberately left out

Faithfulness has a cost, and these were judged not worth it for a learning port:

- **`parallel` / `serial` dispatch modes** — the async variants. Mechanical to add; teach nothing new.
- **Bundles, profiles-as-packages, `cordis.patch.yml` layering, HMR** — real dsh composes a
  plugin tree from ordered layers, each patchable by the ones above. That is config plumbing,
  not architectural insight. `profiles/default.py` is the one-layer version.
- **Async.** dsh's adapters are `AsyncIterable` because Node is async; ours are sync generators.
  Identical streaming semantics, and it keeps `async def` out of the kernel and every plugin.
  The one real cost: tool calls in a batch run sequentially, where dsh runs them concurrently.
- **`replay_state`** — dsh's adapters carry provider-private metadata on `finish` for replaying
  a response. Ours don't, so history is rebuilt from the neutral vocabulary only.

### Cancellation is cooperative, and that is a real limit

`plugins/timeout.py` sets a deadline on `exec.token`; long-running tool bodies poll it with
`exec.token.check()`. A tool that never polls **cannot be interrupted** — Python has no safe
way to stop an arbitrary thread — and there is a test asserting exactly that rather than hiding
it. This replaced phase 5's daemon thread, which returned on time while the work carried on
invisibly. Failing visibly beats succeeding falsely.

## Writing a plugin

```python
# dshpy/plugins/my_tool.py
from dshpy.services.tools import define_tool

name = "my-tool"
inject = ["tools"]           # activation waits until ctx.tools exists

def apply(ctx, config=None):
    ctx.effect(ctx.tools.register(define_tool(
        name="roll_dice",
        description="Roll an n-sided die.",
        parameters={"sides": {"type": "number", "required": True}},
        execute=lambda args, exec: str(random.randint(1, int(args["sides"]))),
    )))
```

Add `{"plugin": my_tool}` to `dshpy/profiles/default.py`. Anywhere in the list — `inject`
decides activation order, and `tests/test_profile.py::test_profile_row_order_does_not_matter`
shuffles the rows twelve ways to prove it.

## The two harnesses, side by side

| | `stages/` + `harness/` | `dshpy/` |
|---|---|---|
| Architecture | one hardcoded loop | plugin tree |
| Add a tool | edit `TOOLS` **and** `dispatch()` | one registration in a plugin |
| Add policy | edit the loop | listen on `tools/pre-execute` |
| Change provider | rewrite the loop | change one profile row |
| Tool results | the loop knows the wire format | the adapter does; the loop never learns it |
| SDK | `anthropic` | none — stdlib `urllib` |
| Lines to read before you understand it | ~200 | ~700 |

That last row is the honest cost. The plugin version is three times the code and buys you
nothing at all until the second provider, the second policy, or the second person shows up.
Then it buys you quite a lot. Knowing which situation you are in is the actual skill.
