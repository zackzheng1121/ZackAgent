from zackagent.hardware import HardwareDetector, detect_hardware
from zackagent.hardware.detect import (
    parse_linux_cpuinfo,
    parse_linux_meminfo,
    parse_nvidia_smi,
)

CPUINFO = """\
processor\t: 0
model name\t: AMD Ryzen 7 5800X 8-Core Processor
physical id\t: 0
core id\t\t: 0

processor\t: 1
model name\t: AMD Ryzen 7 5800X 8-Core Processor
physical id\t: 0
core id\t\t: 0

processor\t: 2
model name\t: AMD Ryzen 7 5800X 8-Core Processor
physical id\t: 0
core id\t\t: 1
"""

MEMINFO = """\
MemTotal:       32768000 kB
MemFree:         1000000 kB
MemAvailable:   16384000 kB
"""

NVIDIA = "NVIDIA GeForce RTX 3080, 10240, 550.54\nNVIDIA RTX A4000, 16376, 550.54\n"


def test_parse_linux_cpuinfo_counts_unique_physical_cores():
    model, physical = parse_linux_cpuinfo(CPUINFO)
    assert model == "AMD Ryzen 7 5800X 8-Core Processor"
    assert physical == 2  # 3 logical CPUs, 2 distinct (physical id, core id)


def test_parse_linux_cpuinfo_without_topology():
    assert parse_linux_cpuinfo("processor : 0\nmodel name : X\n") == ("X", None)


def test_parse_linux_meminfo_converts_kb_to_bytes():
    total, available = parse_linux_meminfo(MEMINFO)
    assert total == 32768000 * 1024
    assert available == 16384000 * 1024


def test_parse_nvidia_smi():
    gpus = parse_nvidia_smi(NVIDIA)
    assert [g.name for g in gpus] == ["NVIDIA GeForce RTX 3080", "NVIDIA RTX A4000"]
    assert gpus[0].memory_total_bytes == 10240 * 1024 * 1024
    assert gpus[0].driver_version == "550.54"
    assert all(g.vendor == "nvidia" for g in gpus)


def test_parse_nvidia_smi_skips_malformed_lines():
    assert parse_nvidia_smi("garbage\n\n") == []


def _linux_detector(*, nvidia: bool):
    files = {"/proc/cpuinfo": CPUINFO, "/proc/meminfo": MEMINFO}
    return HardwareDetector(
        system="Linux",
        machine="x86_64",
        release="6.0",
        cpu_count=3,
        read_file=files.get,
        run_command=lambda args: NVIDIA if args[0] == "nvidia-smi" else None,
        which=lambda cmd: "/usr/bin/nvidia-smi" if nvidia and cmd == "nvidia-smi" else None,
    )


def test_linux_profile_with_nvidia_gpu():
    profile = _linux_detector(nvidia=True).detect()
    assert profile.os == "Linux"
    assert profile.cpu.logical_cores == 3
    assert profile.cpu.physical_cores == 2
    assert profile.memory.total_bytes == 32768000 * 1024
    assert len(profile.gpus) == 2
    assert profile.warnings == []


def test_linux_profile_without_gpu():
    assert _linux_detector(nvidia=False).detect().gpus == []


def test_darwin_apple_silicon():
    outputs = {
        "machdep.cpu.brand_string": "Apple M2 Pro\n",
        "hw.physicalcpu": "10\n",
        "hw.memsize": str(16 * 1024**3) + "\n",
    }
    detector = HardwareDetector(
        system="Darwin",
        machine="arm64",
        release="23.0",
        cpu_count=10,
        read_file=lambda p: None,
        run_command=lambda args: outputs.get(args[-1]),
        which=lambda cmd: None,
    )
    profile = detector.detect()
    assert profile.cpu.model == "Apple M2 Pro"
    assert profile.cpu.physical_cores == 10
    assert profile.memory.total_bytes == 16 * 1024**3
    assert [(g.vendor, g.name) for g in profile.gpus] == [("apple", "Apple M2 Pro")]


def test_missing_information_becomes_warnings_not_errors():
    detector = HardwareDetector(
        system="Linux",
        machine="x86_64",
        release="6.0",
        cpu_count=None,
        read_file=lambda p: None,
        run_command=lambda args: None,
        which=lambda cmd: None,
    )
    profile = detector.detect()
    assert profile.cpu.model is None
    assert profile.memory.total_bytes is None
    assert len(profile.warnings) == 2


def test_detect_hardware_on_this_machine_is_serializable():
    data = detect_hardware().to_dict()
    assert set(data) >= {"os", "cpu", "memory", "gpus", "warnings"}
