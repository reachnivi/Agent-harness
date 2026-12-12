"""The session: an append-only LOG of what happened, and a derived VIEW of what the model sees.

Until now `messages` was both the record and the prompt. That is simple, and it is why nothing
so far could resume after a restart, shorten the context without losing history, or answer
"what did the model actually see three turns ago?".

Split them and all of that falls out:

    LOG    every event, appended, never edited, written to disk as it happens
    VIEW   `messages()` -- a projection of the log, recomputed each time it is needed

Persistence is "append a line". Resume is "read the lines back". Compaction is "append an
event that tells the view to show a summary instead of a range" -- the full history stays in
the log. None of these needed a change to how the log is written, which is the argument for
the design.

TWO RULES, LEARNED THE HARD WAY in dshpy/ (see docs/EVALS.md):

  1. Turn boundaries must be LOGGED, not just noticed. Compaction looks for completed turns in
     the log; a loop that only printed "turn ended" left it nothing to find, and compaction
     silently never ran. The tests used hand-built logs, so they never noticed.
  2. A replacement renders WHERE IT STANDS, not where it was appended. Otherwise a stand-in for
     a tool result lands at the end of the transcript, away from the call it answers -- and the
     API rejects a tool result that doesn't follow its call.
"""

import json
from pathlib import Path
from typing import Callable


class Session:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.events: list[dict] = []
        if self.path and self.path.exists():           # resume: just read the lines back
            for line in self.path.read_text().splitlines():
                try:
                    self.events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass   # a torn last line is what a crash mid-write looks like: skip it

    def append(self, kind: str, **data) -> dict:
        event = {"seq": len(self.events), "kind": kind, **data}
        self.events.append(event)
        if self.path:                                  # write-through: a crash loses one line
            with self.path.open("a") as f:
                f.write(json.dumps(event) + "\n")
        return event

    # --- the view -------------------------------------------------------------------------

    def messages(self) -> list[dict]:
        shadowed, anchored = set(), {}
        for e in self.events:
            if "replaces" in e:
                start, end = e["replaces"]
                shadowed.update(range(start, end + 1))
                anchored.setdefault(start, []).append(e)

        view = []
        for e in self.events:
            for replacement in anchored.get(e["seq"], []):     # rule 2: render in place
                view.append(replacement["message"])
            if "replaces" in e or e["seq"] in shadowed:
                continue
            if "message" in e:
                view.append(e["message"])
        return view

    def size(self) -> int:
        """Characters in the view. A crude proxy for tokens -- fine for deciding WHEN to
        compact, useless for billing."""
        return sum(len(json.dumps(m)) for m in self.messages())

    # --- compaction -------------------------------------------------------------------------

    def compact(self, summarize: Callable[[list[dict]], str], keep_last_turns: int = 1) -> bool:
        """Replace everything before the last `keep_last_turns` turns with a summary.

        Nothing is deleted: the summary is a NEW event that tells the view to show it instead
        of a range. The log keeps every original event.

        Lossy by construction -- and the quality of `summarize` is the whole game. docs/EVALS.md
        measured it: at the same threshold, a summary prompt told to keep identifiers and
        constraints kept every task that a generic one lost.
        """
        ends = [e["seq"] for e in self.events if e["kind"] == "turn/end"]   # rule 1 pays off
        if len(ends) <= keep_last_turns:
            return False
        cut = ends[-(keep_last_turns + 1)]
        already = {s for e in self.events if "replaces" in e
                   for s in range(e["replaces"][0], e["replaces"][1] + 1)}
        span = [e for e in self.events if e["seq"] <= cut and "message" in e
                and e["seq"] not in already and "replaces" not in e]
        if not span:
            return False
        summary = summarize([e["message"] for e in span])
        self.append("summary", replaces=[span[0]["seq"], cut], message={
            "role": "user", "content": f"[Earlier conversation, summarized]\n{summary}"})
        return True
