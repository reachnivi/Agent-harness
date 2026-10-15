"""`ctx.agent_loop` — the agent loop, mounted as a plugin like everything else.

This is the claim that makes dsh's architecture more than a tool registry: **the loop itself is
a plugin.** It provides a service, declares what it injects, and can be unmounted and replaced
from configuration without patching anything.

WHAT IS AND ISN'T HERE

    Compare `run_agent()` in stages/s03_loop.py, which knew: the wire format, the tool list, how
    to dispatch a tool by name, and how to format tool results for one specific provider.

    This loop knows none of that. It reads schemas from `ctx.tools`, calls `ctx.llm.generate()`,
    and hands results to `ctx.tools.execute()`. Swapping the provider, adding a tool, gating a
    tool behind a permission prompt, or putting a timeout around dispatch are all things that
    happen *elsewhere* and require no edit here.

    The four rules from stage 3 are still in force — they just moved. Rules 1 and 2 (how results
    are shaped and returned) are now the adapter's problem, because they differ per protocol.
    Rule 3 (failures are results) lives in the tools pipeline. Only rule 4 — bound the loop —
    is still visibly the loop's job, because only the loop knows what a step is.
"""

from __future__ import annotations

from dshpy.cancel import NEVER, CancelToken
from dshpy.services.llm import BlockAssembler, GenerateOptions, Message

name = "agent-loop"
inject = ["llm", "tools", "sessions"]

DEFAULT_MAX_STEPS = 8


class AgentLoopService:
    def __init__(self, ctx, config: dict) -> None:
        self._ctx = ctx
        self.model: str = config.get("model", "qwen3-coder")
        self.provider: str | None = config.get("provider")
        self.max_steps: int = config.get("max_steps", DEFAULT_MAX_STEPS)
        self.max_tokens: int | None = config.get("max_tokens")
        self.system: str | None = config.get("system")
        # Set by the subagent provider: a child runs the same loop against its own
        # session log and a restricted tool scope. The loop itself needs no branching.
        self._sessions_override = None
        self._scope = None
        self._depth = 0
        self._parents: tuple = ()

    def run(self, user_input: str, token: CancelToken | None = None) -> str:
        ctx = self._ctx
        sessions = self._sessions_override or ctx.sessions
        tools, llm = ctx.tools, ctx.llm
        scope = self._scope
        # One token for the whole turn: cancelling it stops the model request AND every
        # tool still running under it. Per-tool deadlines hang off this as children.
        token = token or NEVER

        if self.system and not any(e.kind == "system/message" for e in sessions.events()):
            sessions.append("system/message", content=self.system)
        sessions.append("user/message", content=user_input)

        # turn/* and step/* are DURABLE session events, not only live ones.
        #
        # This was a real bug: the loop used to emit them and never log them, so
        # `sessions.turn_boundaries()` was always empty and fork, compaction and pruning could
        # never fire in a real session. The phase-8 tests missed it because their helper built
        # the log by hand with `sessions.append("turn/end")` -- testing the projection while
        # bypassing the thing that was supposed to write it. The eval harness, which drives the
        # real loop, caught it immediately.
        sessions.append("turn/start", input=user_input)
        ctx.emit("turn/start", user_input)
        final_text = ""

        for step in range(self.max_steps):  # rule 4: bounded
            sessions.append("step/start", step=step)
            ctx.emit("step/start", step)
            # try/finally so `step/end` is logged even on the `break` below. Without it a
            # single-step turn logged step/start and never step/end, leaving an asymmetric
            # log that anything counting steps would read wrong.
            try:

                # Stream, and fold as we go. Two consumers of one stream: this assembler
                # (which needs a finished message to continue the loop) and whatever listens to
                # `agent/stream` (which wants deltas as they arrive). Calling llm.generate() here
                # would work identically but would give a UI nothing to render until the turn
                # ended -- the whole point of streaming is that those two needs differ.
                options = GenerateOptions(
                    messages=sessions.derive_messages(),
                    tools=tools.schemas(scope),
                    model=self.model,
                    max_tokens=self.max_tokens,
                    token=token,
                )
                assembler = BlockAssembler()
                for chunk in llm.stream(options, self.provider):
                    # Carry the scope: a child agent shares this event bus, so a listener has
                    # no other way to tell the root agent's stream from a subagent's. Without
                    # it the UI renders both and the user sees two answers to one question.
                    ctx.emit("agent/stream", chunk, scope)
                    assembler.push(chunk)
                completion = assembler.result()

                sessions.append(
                    "assistant/message",
                    content=completion.text,
                    tool_calls=[vars(tc) for tc in completion.tool_calls],
                )
                final_text = completion.text

                if not completion.tool_calls:
                    break

                for call in completion.tool_calls:
                    sessions.append("tool/call", call_id=call.id,
                                    name=call.name, arguments=call.arguments)
                    # Everything interesting -- policy, guards, timeouts, result rewriting --
                    # happens inside this one call, contributed by plugins the loop never names.
                    result = tools.execute(call.id, call.name, call.arguments,
                                           token=token, scope=scope,
                                           depth=self._depth, parents=self._parents)
                    sessions.append("tool/result", call_id=result.call_id, name=result.name,
                                    content=result.content, is_error=result.is_error)

            finally:
                sessions.append("step/end", step=step)
                ctx.emit("step/end", step)
        else:
            ctx.emit("turn/truncated", self.max_steps)

        # Logged BEFORE the emit, so a `turn/end` listener that reads turn_boundaries() --
        # auto-compaction and pruning both do -- already sees the turn it was woken for.
        sessions.append("turn/end", text=final_text)
        ctx.emit("turn/end", final_text)
        return final_text


def apply(ctx, config=None) -> None:
    ctx.provide("agent_loop", AgentLoopService(ctx, config or {}))
