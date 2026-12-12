"""The tool registry: tools describe themselves, and the loop just asks the registry.

Step 04 made you edit TWO places to add a tool -- the TOOLS schema list and dispatch() -- both
in the loop's own file. Two lists that must stay in sync is a bug waiting to happen, and a loop
that knows every tool's name cannot be reused.

Here a tool is one decorated function. The decorator derives the JSON Schema from the
function's signature and docstring, so the schema cannot drift from the code it describes.
"""

import inspect
import json
import re
from typing import Callable

_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean",
               list: "array", dict: "object"}


class Registry:
    def __init__(self) -> None:
        self._tools: dict[str, Callable] = {}
        self._schemas: dict[str, dict] = {}

    def tool(self, fn: Callable) -> Callable:
        """Decorator: register `fn` as a tool, deriving its schema from its signature."""
        doc = inspect.getdoc(fn) or ""
        summary = doc.split("\n\n")[0].replace("\n", " ").strip()
        arg_docs = dict(re.findall(r"^\s*(\w+):\s*(.+)$", doc.split("Args:")[-1], re.M)) \
            if "Args:" in doc else {}

        properties, required = {}, []
        for name, param in inspect.signature(fn).parameters.items():
            prop = {"type": _JSON_TYPES.get(param.annotation, "string")}
            if name in arg_docs:
                prop["description"] = arg_docs[name]
            properties[name] = prop
            if param.default is inspect.Parameter.empty:
                required.append(name)

        self._tools[fn.__name__] = fn
        self._schemas[fn.__name__] = {"type": "function", "function": {
            "name": fn.__name__,
            "description": summary,
            "parameters": {"type": "object", "properties": properties, "required": required},
        }}
        return fn

    def register_raw(self, name: str, description: str, input_schema: dict,
                     fn: Callable[[dict], str]) -> None:
        """Register a tool that brings its OWN schema -- e.g. one discovered over MCP.

        There is no Python signature to inspect: the schema came from another process. So the
        caller supplies it, and `fn` receives the raw arguments dict.
        """
        self._tools[name] = lambda **kwargs: fn(kwargs)
        self._schemas[name] = {"type": "function", "function": {
            "name": name, "description": description,
            "parameters": input_schema or {"type": "object", "properties": {}}}}
        return lambda: self.remove(name)   # a disposer: registrations are reversible

    def remove(self, name: str) -> None:
        self._tools.pop(name, None)
        self._schemas.pop(name, None)

    def subset(self, names: list[str]) -> "Registry":
        """A new registry holding only `names` -- how a subagent gets a smaller tool set.

        A copy, not a filter on this one: the child's restriction must not leak into the
        parent's view, and the parent must not be able to widen the child's by accident.
        """
        child = Registry()
        for name in names:
            if name in self._tools:
                child._tools[name] = self._tools[name]
                child._schemas[name] = self._schemas[name]
        return child

    def schemas(self) -> list[dict]:
        return list(self._schemas.values())

    def names(self) -> list[str]:
        return list(self._tools)

    def call(self, name: str, arguments: str) -> str:
        """Run a tool by name with the model's raw JSON-string arguments. Raises on failure --
        the loop turns that into an error result (rule 3)."""
        if name not in self._tools:
            raise ValueError(f"unknown tool {name!r}; available: {', '.join(self._tools)}")
        args = json.loads(arguments or "{}")
        result = self._tools[name](**args)
        return result if isinstance(result, str) else json.dumps(result)
