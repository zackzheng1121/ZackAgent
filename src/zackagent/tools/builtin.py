"""A small set of read-only built-in tools.

They are NOT active by default: call ``register_builtin_tools(registry)`` to
opt in. None of them touch the network or write to disk.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone

from zackagent.hardware import HardwareProfile, detect_hardware
from zackagent.tools.registry import Tool, ToolRegistry


def _current_time() -> str:
    return datetime.now(timezone.utc).isoformat()


def register_builtin_tools(
    registry: ToolRegistry,
    *,
    hardware_provider: Callable[[], HardwareProfile] = detect_hardware,
) -> list[str]:
    tools = [
        Tool(
            name="current_time",
            description="Return the current UTC time in ISO 8601 format.",
            handler=_current_time,
        ),
        Tool(
            name="hardware_info",
            description="Return the local machine's CPU, memory and GPU information.",
            handler=lambda: hardware_provider().to_dict(),
        ),
    ]
    for tool in tools:
        registry.register(tool)
    return [t.name for t in tools]
