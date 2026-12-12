"""Permissions: a GATE you can configure, and a GUARD you cannot talk out of its answer.

They look redundant and are not -- getting this wrong is how permission systems grow holes.

  GATE   per-tool policy: allow / ask a human / deny. It is CONFIGURATION: a different
         deployment legitimately wants different answers, so it must be easy to change.

  GUARD  an invariant, e.g. "no file access outside the project root". It is NOT
         configuration: no policy, no "always allow", no human clicking yes may override it.

Put an invariant in the gate by mistake and you are one generous config away from a bypass.

A REFUSAL IS A RESULT. Nothing here raises. A denial comes back to the model as ordinary tool
output ("Error: user declined..."), the model reads it and picks another approach -- rule 3
from step 04, now carrying policy.
"""

from pathlib import Path
from typing import Callable

ALLOW, ASK, DENY = "allow", "ask", "deny"


def ask_human(name: str, args: dict) -> bool:
    try:
        return input(f"\n  allow {name}({args})? [y/N] ").strip().lower().startswith("y")
    except EOFError:
        return False                       # no human attached: the safe answer is no


class Gate:
    def __init__(self, rules: dict[str, str], default: str = ASK,
                 ask: Callable[[str, dict], bool] = ask_human) -> None:
        self.rules, self.default, self.ask = rules, default, ask

    def check(self, name: str, args: dict) -> str | None:
        verdict = self.rules.get(name, self.default)
        if verdict == ALLOW:
            return None
        if verdict == DENY:
            return f"tool {name!r} is denied by policy"
        return None if self.ask(name, args) else "the user declined to run this tool"


class PathGuard:
    """Any argument named like a path must resolve inside `root`. Symlinks included."""

    PATH_ARGS = {"path", "file", "filename", "directory"}

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()

    def check(self, name: str, args: dict) -> str | None:
        for key, value in args.items():
            if key in self.PATH_ARGS and isinstance(value, str):
                candidate = Path(value).expanduser()
                if not candidate.is_absolute():
                    candidate = self.root / candidate   # relative to the ROOT, not the cwd
                try:
                    resolved = _resolve(candidate)
                except OSError as exc:
                    return f"unusable path {value!r}: {exc}"
                if resolved != self.root and self.root not in resolved.parents:
                    return f"path {value!r} is outside the project root"
        return None


def _resolve(candidate: Path) -> Path:
    """Follow every symlink, and refuse a loop -- explicitly.

    Plain `.resolve()` changed in Python 3.13: on a symlink loop it used to raise, and now it
    silently returns the path unresolved. A guard that relied on the exception stopped seeing
    loops when the interpreter was upgraded. (This exact bug happened in dshpy/.) Strict first;
    lenient only when the path legitimately does not exist yet, e.g. a file about to be created.
    """
    try:
        return candidate.resolve(strict=True)
    except FileNotFoundError:
        return candidate.resolve()


def check(name: str, args: dict, gate: Gate, guards: list) -> str | None:
    """Refusal reason, or None to proceed.

    Guards run FIRST: there is no point asking a human to approve something an invariant will
    refuse anyway, and a guard's answer cannot be overridden whichever order you pick.
    """
    for guard in guards:
        if (reason := guard.check(name, args)):
            return reason
    return gate.check(name, args)
