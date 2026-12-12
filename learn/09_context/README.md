# Step 09 — Context: a log, a view, persistence, compaction

**The one idea:** split *what happened* (an append-only log) from *what the model sees* (a
view derived from it). Resume, persistence and compaction all fall out of that split.

**New since step 08:** `diff -ru learn/08_mcp learn/09_context` — a new file (`session.py`),
and the loop stops owning a `messages` list: it appends events and asks for the view.

## Read this first

1. `session.py` — top docstring, then `messages()` and `compact()`. ~100 lines.
2. The marked block in `run_agent()`.

## Run it

```bash
uv run learn/09_context/agent.py --session chat.jsonl "my name is Ada"
uv run learn/09_context/agent.py --session chat.jsonl "what is my name?"
cat chat.jsonl                     # the whole log, one event per line
```

The second run is a new process. It remembers because it read the log back.

To watch compaction, make it fire early: `LEARN_COMPACT_AT=500`.

## Two rules, both real bugs in `dshpy/`

1. **Turn boundaries must be logged**, not just noticed. Compaction looks for completed turns
   in the log. When `dshpy/` only *emitted* "turn ended", compaction silently never ran — and
   its tests passed because they built logs by hand.
2. **A replacement renders where it stands.** Otherwise a stand-in lands at the end of the
   transcript, separated from what it replaced.

## Break it on purpose

- Delete `session.append("turn/end")`. Compaction never fires. No error.
- Make `compact()` delete the old events instead of appending a summary. Now try to answer
  "what did the model see two turns ago?" — or resume and keep the full history.
- Replace `SUMMARY_PROMPT` with `"Summarize this."`. Tell the agent a code early on, chat past
  `LEARN_COMPACT_AT`, then ask for the code back. (`docs/EVALS.md` measured exactly this.)

## What to notice

Compaction is **lossy** and **not free** — summarizing is itself a model call. It buys a smaller
window, not a cheaper session. Measure before you reach for it.
