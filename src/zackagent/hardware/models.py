"""Plain data structures describing the local machine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class CPUInfo:
    model: str | None
    architecture: str
    logical_cores: int | None
    physical_cores: int | None


@dataclass(frozen=True)
class MemoryInfo:
    total_bytes: int | None
    available_bytes: int | None


@dataclass(frozen=True)
class GPUInfo:
    vendor: str
    name: str
    memory_total_bytes: int | None = None
    driver_version: str | None = None


@dataclass(frozen=True)
class HardwareProfile:
    os: str
    os_release: str
    python_version: str
    cpu: CPUInfo
    memory: MemoryInfo
    gpus: list[GPUInfo] = field(default_factory=list)
    # Human-readable notes about anything that could not be detected.
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
