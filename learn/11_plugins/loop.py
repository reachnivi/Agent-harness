"""The agent loop, as a plugin. Compare it to step 10's run_agent().

It knows: how to ask the model, how to fold the stream, how to run a tool, when a turn ends.
It does NOT know about permissions, compaction, MCP, subagents or the terminal -- this file
never mentions any of them, and a test checks that it stays that way.

Two events are its whole extension surface:
  "tool/execute"  a waterfall around every tool call -- policy plugins wrap it
  "turn/end"      a notification after every turn -- compaction listens
plus "text" for anything that wants to show output as it streams.
"""

import json

from session import Session
from stream import Fold

name = "loop"
inject = ["llm", "tools"]


class Loop:
    def __init__(self, ctx, max_steps: int) -> None:
        self.ctx, self.max_steps = ctx, max_steps

    def run(self, prompt: str, session: Session | None = None,
            registry=None) -> tuple[str, Session]:
        ctx = self.ctx
        registry = registry or ctx.tools
        session = session if session is not None else Session()
        session.append("turn/start")
        session.append("user", message={"role": "user", "content": prompt})
        answer = "[stopped: hit max_steps]"

        for _ in range(self.max_steps):
            fold = Fold()
            for frame in ctx.llm.stream(session.messages(), registry.schemas()):
                if (text := fold.push(frame)):
                    ctx.emit("text", text, session)
            message = fold.message()
            session.append("assistant", message=message)

            calls = message.get("tool_calls") or []
            if not calls:
                answer = message.get("content") or ""
                break

            def execute(c, _session):
                # `final` receives EVERY argument the event carries -- (call, session) here.
                # An earlier version declared `execute(c, reg=registry)`, so the session was
                # silently bound to `reg` and every tool call failed. Same bug dshpy/ hit once.
                try:
                    return registry.call(c["function"]["name"], c["function"]["arguments"])
                except Exception as exc:
                    return f"Error: {exc}"

            for call in calls:
                # Whatever is listening -- a permission gate, a timer, nothing -- gets to wrap
                # this. The loop does not know and does not need to.
                result = ctx.waterfall("tool/execute", call, session, final=execute)
                session.append("tool", message={"role": "tool", "tool_call_id": call["id"],
                                                "content": result})

        session.append("turn/end")
        ctx.emit("turn/end", session)
        return answer, session


def apply(ctx, max_steps: int = 8) -> None:
    ctx.provide("loop", Loop(ctx, max_steps))
