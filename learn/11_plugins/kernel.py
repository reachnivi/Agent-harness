"""A plugin kernel in ~100 lines. The same five ideas as dshpy/core/, minus the scale.

  1. A PLUGIN is an object with a `name`, an `inject` list, and `apply(ctx, **config)`.
  2. SERVICES are found BY KEY: `ctx.tools`, `ctx.llm`. A plugin never imports another
     plugin's implementation, so any of them can be swapped by mounting a different one.
  3. `inject` REPLACES BOOT ORDER: a plugin waits until the services it names exist. Mount the
     loop first and it simply activates later, when its dependencies arrive.
  4. EVENTS: `emit` notifies; `waterfall` wraps -- each listener gets `next` and may call it,
     change what comes back, or not call it at all (that is how a permission check refuses).
  5. EFFECTS: everything a plugin registers is undone when it unmounts.

Why bother? Because of what steps 07-10 did to the loop: a policy call, a session, compaction,
a depth counter, a UI callback -- every capability edited the loop. Here the loop exposes two
events and never learns what is listening to them.
"""

from collections import defaultdict
from typing import Any, Callable


class Ctx:
    """What a plugin's apply() receives: the app, plus a list of things to undo later."""

    def __init__(self, app: "App", name: str) -> None:
        self._app, self.name, self._undo = app, name, []

    def __getattr__(self, key: str) -> Any:          # idea 2: services by key
        try:
            return self._app.services[key]
        except KeyError:
            raise AttributeError(f"no service {key!r} -- is it in this plugin's inject?") from None

    def provide(self, key: str, value: Any) -> None:
        self._app.services[key] = value
        self.effect(lambda: self._app.services.pop(key, None))
        self._app._settle()                            # someone may have been waiting for it

    def on(self, event: str, fn: Callable) -> None:
        self._app.listeners[event].append(fn)
        self.effect(lambda: self._app.listeners[event].remove(fn))

    def effect(self, undo: Callable[[], Any]) -> None:   # idea 5
        self._undo.append(undo)

    def emit(self, event: str, *args) -> None:
        self._app.emit(event, *args)

    def waterfall(self, event: str, *args, final: Callable) -> Any:
        return self._app.waterfall(event, *args, final=final)


class App:
    def __init__(self) -> None:
        self.services: dict[str, Any] = {}
        self.listeners: dict[str, list[Callable]] = defaultdict(list)
        self._pending: list[tuple[Any, dict]] = []     # mounted, not yet activated
        self._active: list[Ctx] = []
        self._settling = False

    def __getattr__(self, key: str) -> Any:
        try:
            return self.services[key]
        except KeyError:
            raise AttributeError(key) from None

    def mount(self, plugin: Any, **config) -> None:
        self._pending.append((plugin, config))
        self._settle()

    def _settle(self) -> None:
        """idea 3: activate every waiting plugin whose services now exist, until none can.

        Re-entrant calls return at once. A plugin's apply() calls provide(), which calls this --
        while the outer call is still mid-loop. Without the guard the inner call could activate
        a plugin the outer loop then tries to activate a second time.
        """
        if self._settling:
            return
        self._settling = True
        try:
            progress = True
            while progress:
                progress = False
                for entry in list(self._pending):
                    plugin, config = entry
                    if all(key in self.services for key in getattr(plugin, "inject", [])):
                        self._pending.remove(entry)
                        ctx = Ctx(self, plugin.name)
                        self._active.append(ctx)
                        plugin.apply(ctx, **config)
                        progress = True
        finally:
            self._settling = False

    def waiting(self) -> dict[str, list[str]]:
        """Which plugins are not active yet, and what they are waiting for."""
        return {p.name: [k for k in getattr(p, "inject", []) if k not in self.services]
                for p, _ in self._pending}

    def emit(self, event: str, *args) -> None:
        for fn in list(self.listeners[event]):
            fn(*args)

    def waterfall(self, event: str, *args, final: Callable) -> Any:
        chain = list(self.listeners[event])

        def step(i: int) -> Any:
            if i == len(chain):
                return final(*args)
            return chain[i](*args, lambda: step(i + 1))
        return step(0)

    def dispose(self) -> None:
        for ctx in reversed(self._active):             # newest first
            for undo in reversed(ctx._undo):
                undo()
        self._active.clear()
