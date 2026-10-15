"""A deterministic model that actually READS its context.

THE DESIGN PROBLEM THIS SOLVES

    `tests/` drives the harness with a fully scripted model: a fixed list of replies, returned
    in order. That is exactly right for testing the *harness* — it makes the loop
    deterministic and removes the model as a variable.

    It is useless for evaluating *context engineering*, and the reason is worth stating
    plainly: a script does not read its context, so nothing you do to the context can change
    the outcome. Compact away a critical instruction and a scripted model still behaves
    perfectly, because it was never consulting the instruction in the first place. You would
    measure 100% on every configuration and learn nothing.

    So the eval model is a **function of its context**. It is still fully deterministic — no
    network, no sampling, no cost, same answer every run — but every decision it makes is
    conditioned on what is actually in the window at that moment. Drop a constraint through
    compaction and this model violates it, because it genuinely cannot see it any more.

    That is the whole trick, and it is what makes the numbers in `evals/` mean something.

WHAT IT IS NOT

    It is not a model. It cannot generalize, and it only answers the questions its task author
    anticipated. What it faithfully reproduces is the one behavior under test: *an agent that
    knows only what is in its context*. For measuring whether a context strategy preserves the
    right things, that is the entire relevant behavior — and unlike a real model it never
    flakes, so a red cell in the scorecard is always a real regression.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from dshpy.services.llm import (
    Finish,
    GenerateOptions,
    LlmAdapter,
    Message,
    TextDelta,
    ToolCallDelta,
    Usage,
    UsageChunk,
)


# --- what the model may do -----------------------------------------------------------------


@dataclass
class Say:
    """Finish the turn with this text."""

    text: str


@dataclass
class Call:
    """Call a tool and continue."""

    name: str
    args: dict


Action = Say | Call


# --- what the model can see ------------------------------------------------------------------


class ContextView:
    """A read-only view of the context as the model received it.

    This is the object a task's `respond` function interrogates, and keeping it deliberately
    small matters: every helper here is a thing a real model could plausibly do with its
    window, and nothing here can reach outside it. A task that cheated by reading the session
    log or the filesystem would stop measuring context engineering.
    """

    def __init__(self, messages: list[Message]) -> None:
        self.messages = messages
        self._text = "\n".join(
            (m.content or "") + " " + " ".join(str(tc.arguments) for tc in m.tool_calls)
            for m in messages
        )

    def mentions(self, needle: str) -> bool:
        """Case-insensitive substring search over everything in the window."""
        return needle.lower() in self._text.lower()

    def find(self, pattern: str) -> str | None:
        """First regex match in the window, or None. How a model 'recalls' a fact."""
        match = re.search(pattern, self._text)
        return match.group(0) if match else None

    def tool_results(self, name: str | None = None) -> list[str]:
        return [m.content for m in self.messages
                if m.role == "tool" and (name is None or m.name == name)]

    def already_called(self, tool_name: str) -> bool:
        return any(tc.name == tool_name
                   for m in self.messages for tc in m.tool_calls)

    def call_count(self, tool_name: str) -> int:
        return sum(1 for m in self.messages for tc in m.tool_calls if tc.name == tool_name)

    @property
    def text(self) -> str:
        return self._text

    @property
    def chars(self) -> int:
        return len(self._text)

    @property
    def est_tokens(self) -> int:
        """The same crude 4-chars-per-token proxy the harness uses.

        Honest about being crude: it is for comparing two configurations against each other,
        where a consistent bias cancels out. It is not a token count and must not be used as
        one.
        """
        return len(self._text) // 4

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<ContextView {len(self.messages)} messages, {self.chars} chars>"


# --- the adapter -------------------------------------------------------------------------------


class ContextSensitiveModel(LlmAdapter):
    """An `LlmAdapter` whose every reply is decided by `respond(context, turn)`."""

    provider = "eval"

    def __init__(self, respond: Callable[[ContextView, int], Action],
                 tokens_per_turn: int = 50) -> None:
        self.respond = respond
        self.tokens_per_turn = tokens_per_turn
        self.turn = 0
        # Recorded for the scorecard: how big the window actually was on each call, which is
        # the number a context strategy is trying to move.
        self.context_sizes: list[int] = []
        self.offered_tools: list[list[str]] = []
        self.actions: list[Action] = []

    def stream(self, options: GenerateOptions):
        view = ContextView(options.messages)
        self.context_sizes.append(view.chars)
        self.offered_tools.append([t["name"] for t in options.tools])

        action = self.respond(view, self.turn)
        self.turn += 1
        self.actions.append(action)

        if isinstance(action, Call):
            yield ToolCallDelta(index=0, id=f"call_{self.turn}", name=action.name,
                                arguments_delta=_json(action.args))
            # Usage scaled to the real window size, so the token meter reflects the thing the
            # eval is actually trying to reduce rather than a flat per-call constant.
            yield UsageChunk(usage=Usage(input_tokens=view.chars // 4,
                                         output_tokens=self.tokens_per_turn))
            yield Finish(reason="tool_calls")
        else:
            yield TextDelta(index=0, text=action.text)
            yield UsageChunk(usage=Usage(input_tokens=view.chars // 4,
                                         output_tokens=self.tokens_per_turn))
            yield Finish(reason="stop")


def _json(args: dict) -> str:
    import json

    return json.dumps(args)


# --- the summarizer, kept deliberately separate ------------------------------------------------


class Summarizer(LlmAdapter):
    """The model that compaction calls, on its own route.

    WHY THIS IS NOT THE SAME MODEL AS THE AGENT

        It was, at first, and that was wrong in three ways at once. Compaction calls
        `ctx.llm.generate()`, so every summarization advanced the agent's turn counter and
        desynchronized the task script; the summarizer's prompt (the whole transcript) got
        recorded as an agent context size, inflating "peak context" with a window the agent
        never saw; and the agent's task-specific replies were being used as summaries.

        Separating the routes fixes all three, and it is also how a real deployment works --
        compaction usually runs on a smaller, cheaper model than the agent.

    WHY THERE ARE TWO MODES

        `lossy` writes a short generic gist. `faithful` carries forward identifiers and
        anything phrased as a constraint.

        This is the variable the eval most wants to isolate, because it is the one you actually
        control: you cannot stop compaction from being lossy, but you can decide *what* it is
        instructed to preserve. Holding the threshold fixed and swapping only the summarizer
        shows how much of compaction's damage is the prompt's fault rather than the technique's.
    """

    provider = "summarizer"

    #: sentences that look like a rule rather than narration
    CONSTRAINT = re.compile(r"[^.]*\b(do not|don't|never|must not|important)\b[^.]*\.",
                            re.IGNORECASE)
    #: identifier-shaped tokens a summary must not paraphrase away
    IDENTIFIER = re.compile(r"\b[A-Z][A-Z0-9]+-\d+\b|\b[a-z_]+\.py\b")

    def __init__(self, mode: str = "lossy") -> None:
        self.mode = mode
        self.calls = 0

    def stream(self, options: GenerateOptions):
        self.calls += 1
        source = options.messages[-1].content if options.messages else ""

        if self.mode == "faithful":
            kept = []
            constraints = self.CONSTRAINT.findall(source)
            if constraints:
                # findall with groups returns the group, so re-scan for whole matches.
                kept += [m.group(0).strip()
                         for m in self.CONSTRAINT.finditer(source)]
            identifiers = sorted(set(self.IDENTIFIER.findall(source)))
            if identifiers:
                kept.append("Identifiers mentioned: " + ", ".join(identifiers) + ".")
            summary = ("Earlier work, summarized. " + " ".join(kept)) if kept else \
                "Earlier work, summarized. Nothing load-bearing was stated."
        else:
            summary = ("Earlier in the conversation the user asked for some changes to the "
                       "project and work was carried out. Details omitted.")

        yield TextDelta(index=0, text=summary)
        yield UsageChunk(usage=Usage(input_tokens=len(source) // 4, output_tokens=40))
        yield Finish(reason="stop")
