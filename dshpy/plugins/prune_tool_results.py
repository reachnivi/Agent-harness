"""Shrink spent tool results back down to a stub. The "select" lever.

THE IDEA

    A `read_file` result is enormous and is interesting for about one turn. After the agent has
    used it, keeping 400 lines of a file in the window costs attention on every subsequent
    request and buys nothing — the agent can always read it again.

    So after N turn boundaries, a large tool result is replaced in the model's view by:

        <read_file on src/foo.py: 412 lines elided, call read_file again if you need it>

    The identifier stays, the body goes. That is **just-in-time retrieval** applied to history
    rather than to the initial prompt, and it is the technique this harness was missing.

HOW IT WORKS WITHOUT A NEW MECHANISM

    It reuses phase 8's `surface_op`. The plugin appends a *new* `tool/result` event with the
    same `call_id` but stub content, carrying
    `surface_op={"op":"replace","start_seq":N,"end_seq":N}` pointing at the original.

    `derive_messages()` renders a replacement **at the position it shadows**, which is what
    makes this legal: a tool result must follow the assistant message that requested it, or
    both wire protocols reject the history. Appending the stub at the end of the log and
    letting it render there would produce a malformed request. (That positional behavior was
    added for this plugin; compaction happened not to need it, since its summary is a user
    message that reads fine anywhere.)

    Nothing is deleted. The full result stays in the log, so a transcript, a fork or an audit
    still has it — the same property compaction has.

THE RISK, STATED PLAINLY

    This is lossy in a different way from compaction: compaction summarizes, so it keeps a
    distorted version of everything; pruning keeps a perfect version of nothing. If the agent
    needed a detail from a pruned result and has no way to re-derive it, pruning made things
    worse. Selective loading is only as good as the retrieval that backs it — which is exactly
    why `evals/` measures `passed` next to `peak_context` rather than celebrating the smaller
    number on its own.
"""

from __future__ import annotations

name = "prune-tool-results"
inject = ["sessions"]

DEFAULT_AFTER_TURNS = 1
DEFAULT_MIN_CHARS = 200


def apply(ctx, config=None) -> None:
    config = config or {}
    after_turns = config.get("after_turns", DEFAULT_AFTER_TURNS)
    min_chars = config.get("min_chars", DEFAULT_MIN_CHARS)
    keep_errors = config.get("keep_errors", True)

    def prune(_final_text=None) -> None:
        sessions = ctx.sessions
        events = sessions.events()

        boundaries = [e.seq for e in events if e.kind == "turn/end"]
        if len(boundaries) <= after_turns:
            return
        cutoff = boundaries[-(after_turns + 1)]

        # Anything already shadowed has been pruned (or compacted) once already.
        shadowed: set[int] = set()
        for event in events:
            op = event.surface_op
            if op and op.get("op") == "replace":
                shadowed.update(range(op["start_seq"], op["end_seq"] + 1))

        pruned = 0
        for event in events:
            if event.kind != "tool/result" or event.seq > cutoff or event.seq in shadowed:
                continue
            content = event.data.get("content", "")
            if len(content) < min_chars:
                continue
            # An error is short and load-bearing: it is usually the reason the agent is about
            # to try something different. Pruning it invites the same failure twice.
            if keep_errors and event.data.get("is_error"):
                continue

            lines = content.count("\n") + 1
            sessions.append(
                "tool/result",
                call_id=event.data["call_id"],
                name=event.data.get("name"),
                content=(
                    f"<{event.data.get('name')} result elided: {lines} lines, "
                    f"{len(content)} chars. Call it again if you need the contents.>"
                ),
                is_error=False,
                pruned_from=event.seq,
                surface_op={"op": "replace", "start_seq": event.seq, "end_seq": event.seq},
            )
            pruned += 1

        if pruned:
            ctx.emit("context/pruned", pruned)

    # Turn boundary only, for the same reason compaction uses one: rewriting the view of a turn
    # still in flight can separate a tool call from its result.
    ctx.on("turn/end", prune)
