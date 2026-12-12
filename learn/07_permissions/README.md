# Step 07 — Permissions

**The one idea:** a **gate** you can configure, and a **guard** you cannot talk out of its
answer. And a refusal is a *result*, not an exception.

**New since step 06:** `diff -ru learn/06_streaming learn/07_permissions` — a new file
(`policy.py`), two file tools, and one new line in the loop: `policy.check(...)`.

## Read this first

1. `policy.py`, top docstring — gate vs guard is the whole lesson.
2. `PathGuard._resolve` — why `Path.resolve()` alone stopped being safe in Python 3.13.
3. The marked line in `run_agent()`.

## Run it

```bash
uv run learn/07_permissions/agent.py "read README.md, then write a summary to notes.txt"
```

It will ask before writing. Say no, and watch the model adapt instead of crashing.

## Break it on purpose

- Move `PathGuard`'s check into the `Gate` rules as a deny-list. Now set `default=ALLOW` — a
  perfectly reasonable config for a trusted environment — and the "invariant" is gone. That is
  why invariants are not configuration.
- Replace `_resolve` with plain `candidate.resolve()`. Run the symlink-loop test on Python
  3.13+. (This happened for real in `dshpy/`.)
- Raise an exception on refusal instead of returning `Error: …`. The model never learns why.

## What to notice

This step **edited the loop** to add one line. Every capability so far has needed a loop edit.
Hold onto that — step 11 is about making that stop.
