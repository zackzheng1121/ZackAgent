"""Hardware detection using only the standard library.

Detection never sends data anywhere; it only reads local files (``/proc``) and
runs local, read-only commands (``sysctl``, ``nvidia-smi``) when they exist.

All OS access goes through injectable callables so the logic can be tested
without depending on the machine the tests run on.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from zackagent.hardware.models import CPUInfo, GPUInfo, HardwareProfile, MemoryInfo

ReadFile = Callable[[str], "str | None"]
RunCommand = Callable[[Sequence[str]], "str | None"]
Which = Callable[[str], "str | None"]

_MIB = 1024 * 1024


def _default_read_file(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _default_run_command(args: Sequence[str]) -> str | None:
    try:
        result = subprocess.run(
            list(args), capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout


class HardwareDetector:
    def __init__(
        self,
        *,
        system: str | None = None,
        machine: str | None = None,
        release: str | None = None,
        cpu_count: int | None = None,
        read_file: ReadFile = _default_read_file,
        run_command: RunCommand = _default_run_command,
        which: Which = shutil.which,
    ) -> None:
        self.system = system if system is not None else platform.system()
        self.machine = machine if machine is not None else platform.machine()
        self.release = release if release is not None else platform.release()
        self.cpu_count = cpu_count if cpu_count is not None else os.cpu_count()
        self._read_file = read_file
        self._run = run_command
        self._which = which

    # ------------------------------------------------------------------ public
    def detect(self) -> HardwareProfile:
        warnings: list[str] = []
        cpu = self._detect_cpu(warnings)
        memory = self._detect_memory(warnings)
        gpus = self._detect_gpus(cpu)
        return HardwareProfile(
            os=self.system,
            os_release=self.release,
            python_version=platform.python_version(),
            cpu=cpu,
            memory=memory,
            gpus=gpus,
            warnings=warnings,
        )

    # --------------------------------------------------------------------- CPU
    def _detect_cpu(self, warnings: list[str]) -> CPUInfo:
        model: str | None = None
        physical: int | None = None

        if self.system == "Linux":
            text = self._read_file("/proc/cpuinfo")
            if text:
                model, physical = parse_linux_cpuinfo(text)
        elif self.system == "Darwin":
            out = self._run(["sysctl", "-n", "machdep.cpu.brand_string"])
            model = out.strip() if out and out.strip() else None
            out = self._run(["sysctl", "-n", "hw.physicalcpu"])
            physical = _to_int(out)
        elif self.system == "Windows":
            model = platform.processor() or None

        if model is None:
            warnings.append("CPU model could not be detected")
        return CPUInfo(
            model=model,
            architecture=self.machine,
            logical_cores=self.cpu_count,
            physical_cores=physical,
        )

    # ------------------------------------------------------------------ memory
    def _detect_memory(self, warnings: list[str]) -> MemoryInfo:
        total: int | None = None
        available: int | None = None

        if self.system == "Linux":
            text = self._read_file("/proc/meminfo")
            if text:
                total, available = parse_linux_meminfo(text)
        elif self.system == "Darwin":
            total = _to_int(self._run(["sysctl", "-n", "hw.memsize"]))
        elif self.system == "Windows":
            total, available = _windows_memory()

        if total is None:
            warnings.append("Total memory could not be detected")
        return MemoryInfo(total_bytes=total, available_bytes=available)

    # --------------------------------------------------------------------- GPU
    def _detect_gpus(self, cpu: CPUInfo) -> list[GPUInfo]:
        gpus: list[GPUInfo] = []
        if self._which("nvidia-smi"):
            out = self._run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader,nounits",
                ]
            )
            if out:
                gpus.extend(parse_nvidia_smi(out))
        # Apple Silicon: the GPU shares unified memory with the CPU.
        if self.system == "Darwin" and self.machine == "arm64":
            gpus.append(GPUInfo(vendor="apple", name=cpu.model or "Apple Silicon GPU"))
        return gpus


# ----------------------------------------------------------------- parsers
def parse_linux_cpuinfo(text: str) -> tuple[str | None, int | None]:
    """Return ``(model_name, physical_core_count)`` from ``/proc/cpuinfo``."""
    model: str | None = None
    cores: set[tuple[str, str]] = set()
    physical_id = core_id = None
    for raw in text.splitlines() + [""]:
        line = raw.strip()
        if not line:
            if physical_id is not None and core_id is not None:
                cores.add((physical_id, core_id))
            physical_id = core_id = None
            continue
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key == "model name" and model is None:
            model = value
        elif key == "physical id":
            physical_id = value
        elif key == "core id":
            core_id = value
    return model, (len(cores) or None)


def parse_linux_meminfo(text: str) -> tuple[int | None, int | None]:
    """Return ``(total_bytes, available_bytes)`` from ``/proc/meminfo``."""
    values: dict[str, int] = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if not parts:
            continue
        number = _to_int(parts[0])
        if number is None:
            continue
        unit = parts[1].lower() if len(parts) > 1 else ""
        values[key.strip()] = number * 1024 if unit == "kb" else number
    return values.get("MemTotal"), values.get("MemAvailable")


def parse_nvidia_smi(text: str) -> list[GPUInfo]:
    """Parse ``nvidia-smi --format=csv,noheader,nounits`` output (memory in MiB)."""
    gpus: list[GPUInfo] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 3:
            continue
        name, mem_mib, driver = fields[0], fields[1], fields[2]
        mem = _to_int(mem_mib)
        gpus.append(
            GPUInfo(
                vendor="nvidia",
                name=name,
                memory_total_bytes=mem * _MIB if mem is not None else None,
                driver_version=driver or None,
            )
        )
    return gpus


def _to_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value.strip())
    except ValueError:
        return None


def _windows_memory() -> tuple[int | None, int | None]:  # pragma: no cover - Windows only
    if sys.platform != "win32":
        return None, None
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None, None
    return int(status.ullTotalPhys), int(status.ullAvailPhys)


def detect_hardware() -> HardwareProfile:
    """Detect the hardware of the current machine."""
    return HardwareDetector().detect()
