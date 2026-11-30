"""Explicit tool registry.

Design rules:
* There is no global registry and no auto-discovery (no plugin scanning,
  no import side effects). A tool is callable only after code calls
  ``ToolRegistry.register`` on a specific registry instance.
* Arguments from the model are validated against the tool's JSON-schema
  subset *before* the handler runs; unknown arguments are rejected.
* Handler exceptions are captured as a failed ``ToolResult`` so a bad tool
  call cannot crash the agent loop.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from zackagent.llm.base import ToolSpec

_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,63}$")

_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


class ToolError(Exception):
    """Base class for registry errors."""


class ToolNotFoundError(ToolError):
    pass


class ToolValidationError(ToolError):
    pass


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    handler: Callable[..., Any]
    parameters: dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )

    def spec(self) -> ToolSpec:
        return ToolSpec(name=self.name, description=self.description, parameters=self.parameters)


@dataclass(frozen=True)
class ToolResult:
    name: str
    ok: bool
    output: str
    error: str | None = None


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    # ------------------------------------------------------------ registration
    def register(self, tool: Tool) -> Tool:
        if not _NAME_RE.match(tool.name):
            raise ToolError(f"Invalid tool name: {tool.name!r}")
        if tool.name in self._tools:
            raise ToolError(f"Tool already registered: {tool.name!r}")
        if tool.parameters.get("type") != "object":
            raise ToolError("Tool parameters schema must have type 'object'")
        self._tools[tool.name] = tool
        return tool

    def unregister(self, name: str) -> None:
        if name not in self._tools:
            raise ToolNotFoundError(name)
        del self._tools[name]

    # ----------------------------------------------------------------- lookup
    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFoundError(name) from None

    def names(self) -> list[str]:
        return sorted(self._tools)

    def specs(self) -> list[ToolSpec]:
        return [self._tools[n].spec() for n in self.names()]

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    # -------------------------------------------------------------- execution
    def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Validate and execute a tool. Never raises for model-caused errors."""
        if name not in self._tools:
            return ToolResult(name=name, ok=False, output="", error=f"Unknown tool: {name}")
        tool = self._tools[name]
        try:
            validate_arguments(tool.parameters, arguments)
        except ToolValidationError as exc:
            return ToolResult(name=name, ok=False, output="", error=f"Invalid arguments: {exc}")
        try:
            value = tool.handler(**arguments)
        except Exception as exc:  # noqa: BLE001 - isolate tool failures from the runtime
            return ToolResult(
                name=name, ok=False, output="", error=f"{type(exc).__name__}: {exc}"
            )
        return ToolResult(name=name, ok=True, output=_stringify(value))


def validate_arguments(schema: dict[str, Any], arguments: Any) -> None:
    """Validate ``arguments`` against a small JSON-schema subset.

    Supported keywords: ``type`` (object/string/integer/number/boolean/array),
    ``properties``, ``required``, ``additionalProperties`` (default: False),
    ``enum`` and ``items``.
    """
    _validate(schema, arguments, path="arguments")


def _validate(schema: dict[str, Any], value: Any, path: str) -> None:
    expected = schema.get("type")
    if expected is not None:
        types = _JSON_TYPES.get(expected)
        if types is None:
            raise ToolValidationError(f"{path}: unsupported schema type {expected!r}")
        # bool is a subclass of int in Python; don't accept True as an integer.
        if isinstance(value, bool) and expected in {"integer", "number"}:
            raise ToolValidationError(f"{path}: expected {expected}, got boolean")
        if not isinstance(value, types):
            raise ToolValidationError(
                f"{path}: expected {expected}, got {type(value).__name__}"
            )

    if "enum" in schema and value not in schema["enum"]:
        raise ToolValidationError(f"{path}: {value!r} is not one of {schema['enum']!r}")

    if expected == "object":
        properties: dict[str, Any] = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                raise ToolValidationError(f"{path}: missing required field {key!r}")
        if not schema.get("additionalProperties", False):
            extra = sorted(set(value) - set(properties))
            if extra:
                raise ToolValidationError(f"{path}: unexpected field(s) {extra!r}")
        for key, sub in properties.items():
            if key in value:
                _validate(sub, value[key], f"{path}.{key}")

    if expected == "array" and "items" in schema:
        for i, item in enumerate(value):
            _validate(schema["items"], item, f"{path}[{i}]")


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)
