"""Local readiness checker (Hardware Doctor, Offline Piper TTS & Ollama Model Setup)."""
from __future__ import annotations

import asyncio
import ctypes
import os
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx

from config import ROOT_DIR, config
from core.hardware import GpuInfo, detect_gpu
from speech.tts import TTSEngine


@dataclass(frozen=True)
class HardwareInfo:
    gpu: GpuInfo
    ram_gb: float | None
    cpu_cores: int
    disk_free_gb: float | None
    cpu_threads: int | None = None


@dataclass(frozen=True)
class ModelProfile:
    tier: str
    label: str
    llm_provider: str
    llm_fallback: str | None
    ollama_model: str
    base_model: str
    modelfile: str | None
    suggest_groq_stt: bool
    env_lines: tuple[str, ...]


class _MEMORYSTATUSEX(ctypes.Structure):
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


def get_total_ram_gb(meminfo_path: Path = Path("/proc/meminfo")) -> float | None:
    """Return total physical RAM in GiB on Windows or Linux, or None if unavailable."""
    if sys.platform == "win32":
        try:
            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return None
            return round(stat.ullTotalPhys / (1024**3), 1)
        except Exception:
            return None
    if sys.platform.startswith("linux"):
        try:
            for line in meminfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return round(int(parts[1]) / (1024 * 1024), 1)
                    return None
        except OSError:
            return None
    return None


def get_free_disk_gb(path: Path = ROOT_DIR) -> float | None:
    """Return free disk space in GiB on the drive containing `path`."""
    try:
        return round(shutil.disk_usage(path).free / (1024**3), 1)
    except OSError:
        return None


_RELATION_PROCESSOR_CORE = 0


def _linux_physical_cpu_cores(
    cpuinfo_path: Path = Path("/proc/cpuinfo"),
    getaffinity: Callable[[int], set[int]] | None = None,
) -> int | None:
    """Return physical CPU cores on Linux via sched_getaffinity + /proc/cpuinfo, or None."""
    aff_fn = getaffinity if getaffinity is not None else getattr(os, "sched_getaffinity", None)
    allowed: set[int] | None = None
    if callable(aff_fn):
        try:
            allowed = set(aff_fn(0))
        except OSError:
            allowed = None

    pairs: set[tuple[str, str]] = set()
    seen_procs = 0
    try:
        if cpuinfo_path.is_file():
            text = cpuinfo_path.read_text(encoding="utf-8", errors="ignore")
            for block in text.strip().split("\n\n"):
                proc_id: int | None = None
                phys_id = ""
                core_id = ""
                for line in block.splitlines():
                    if ":" not in line:
                        continue
                    k, v = (part.strip() for part in line.split(":", 1))
                    if k == "processor" and v.isdigit():
                        proc_id = int(v)
                    elif k == "physical id":
                        phys_id = v
                    elif k == "core id":
                        core_id = v
                if proc_id is None:
                    continue
                if allowed is not None and proc_id not in allowed:
                    continue
                seen_procs += 1
                if phys_id and core_id:
                    pairs.add((phys_id, core_id))
    except OSError:
        pass

    if pairs:
        return len(pairs)
    if allowed:
        return len(allowed)
    if seen_procs > 0:
        return seen_procs
    return None


def get_physical_cpu_cores(
    threads: int | None = None,
    *,
    cpuinfo_path: Path = Path("/proc/cpuinfo"),
    getaffinity: Callable[[int], set[int]] | None = None,
) -> int:
    """Return physical CPU core count on Windows or Linux, falling back to logical // 2."""
    logical = (os.cpu_count() or 0) if threads is None else threads
    if sys.platform.startswith("linux"):
        cores = _linux_physical_cpu_cores(cpuinfo_path=cpuinfo_path, getaffinity=getaffinity)
        if cores is not None:
            return cores
    if sys.platform == "win32":
        try:
            fn = ctypes.windll.kernel32.GetLogicalProcessorInformationEx
            fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
            fn.restype = ctypes.c_int
            length = ctypes.c_ulong(0)
            fn(_RELATION_PROCESSOR_CORE, None, ctypes.byref(length))
            if length.value >= 8:
                buf = ctypes.create_string_buffer(length.value)
                if fn(_RELATION_PROCESSOR_CORE, buf, ctypes.byref(length)):
                    raw = buf.raw[: length.value]
                    offset = 0
                    cores = 0
                    while offset + 8 <= len(raw):
                        rel, size = struct.unpack_from("<II", raw, offset)
                        if size < 8:
                            break
                        if rel == _RELATION_PROCESSOR_CORE:
                            cores += 1
                        offset += size
                    if cores > 0:
                        return cores
        except Exception:
            pass
    return max(1, logical // 2) if logical > 0 else 0


def probe_hardware(root_dir: Path = ROOT_DIR) -> HardwareInfo:
    """Collect GPU, RAM, CPU core count, and free disk space."""
    gpu = detect_gpu(config.ollama_base_url, log_path=config.ollama_log_path or None)
    threads = os.cpu_count() or 0
    return HardwareInfo(
        gpu=gpu,
        ram_gb=get_total_ram_gb(),
        cpu_cores=get_physical_cpu_cores(threads),
        disk_free_gb=get_free_disk_gb(root_dir),
        cpu_threads=threads,
    )


def recommend_profile(hw: HardwareInfo) -> ModelProfile:
    """Pick one recommended LLM/STT profile based on VRAM, RAM, and CPU cores."""
    has_gpu = hw.gpu.vram_total_gb is not None and hw.gpu.backend != "CPU" and hw.gpu.gpu_count > 0
    low_ram = hw.ram_gb is not None and hw.ram_gb < 12.0
    suggest_groq = 0 < hw.cpu_cores < 6

    if low_ram or not has_gpu or (hw.gpu.vram_total_gb or 0.0) < 3.5:
        env_lines = [
            "LLM_PROVIDER=ninerouter",
            "LLM_FALLBACK=ollama",
            "OLLAMA_MODEL=qwen3:1.7b",
        ]
        if suggest_groq:
            env_lines.extend(["WHISPER_MODEL=base", "STT_PROVIDER=groq"])
        return ModelProfile(
            tier="low",
            label="9router (cloud) main + small local Ollama fallback (qwen3:1.7b)",
            llm_provider="ninerouter",
            llm_fallback="ollama",
            ollama_model="qwen3:1.7b",
            base_model="qwen3:1.7b",
            modelfile=None,
            suggest_groq_stt=suggest_groq,
            env_lines=tuple(env_lines),
        )

    if (hw.gpu.vram_total_gb or 0.0) >= 7.5:
        env_lines = [
            "LLM_PROVIDER=ollama",
            "OLLAMA_MODEL=qwen3-8k",
        ]
        if suggest_groq:
            env_lines.extend(["WHISPER_MODEL=base", "STT_PROVIDER=groq"])
        return ModelProfile(
            tier="high",
            label="Local Ollama (qwen3-8k: qwen3:8b, num_ctx 8192)",
            llm_provider="ollama",
            llm_fallback=None,
            ollama_model="qwen3-8k",
            base_model="qwen3:8b",
            modelfile="ollama/Modelfile.qwen3-8k",
            suggest_groq_stt=suggest_groq,
            env_lines=tuple(env_lines),
        )

    env_lines = [
        "LLM_PROVIDER=ollama",
        "OLLAMA_MODEL=qwen3-4b-8k",
    ]
    if suggest_groq:
        env_lines.append("STT_PROVIDER=groq")
    return ModelProfile(
        tier="mid",
        label="Local Ollama (qwen3-4b-8k: qwen3:4b, num_ctx 8192)",
        llm_provider="ollama",
        llm_fallback=None,
        ollama_model="qwen3-4b-8k",
        base_model="qwen3:4b",
        modelfile="ollama/Modelfile.qwen3-4b-8k",
        suggest_groq_stt=suggest_groq,
        env_lines=tuple(env_lines),
    )


def build_ollama_commands(profile: ModelProfile) -> list[list[str]]:
    """Build exact `ollama` CLI argument lists for `profile`."""
    cmds: list[list[str]] = [["ollama", "pull", profile.base_model]]
    if profile.modelfile:
        cmds.append(["ollama", "create", profile.ollama_model, "-f", str(Path(profile.modelfile))])
    return cmds


def format_doctor_report(hw: HardwareInfo, profile: ModelProfile) -> str:
    """Format the hardware summary, recommended profile, .env lines, and Ollama commands."""
    gpu_desc = hw.gpu.name
    if hw.gpu.backend and hw.gpu.backend != "unknown":
        gpu_desc = f"{gpu_desc} ({hw.gpu.backend})"
    vram_str = f"{hw.gpu.vram_total_gb:g} GB" if hw.gpu.vram_total_gb is not None else "None / Unknown"
    ram_str = f"{hw.ram_gb:g} GB" if hw.ram_gb is not None else "Unknown"
    if hw.cpu_cores > 0 and hw.cpu_threads:
        cores_str = f"{hw.cpu_cores}/{hw.cpu_threads} cores/threads"
    elif hw.cpu_cores > 0:
        cores_str = f"{hw.cpu_cores} cores"
    else:
        cores_str = "Unknown"
    disk_str = f"{hw.disk_free_gb:g} GB free" if hw.disk_free_gb is not None else "Unknown"

    lines = [
        "--- Hardware ---",
        f"  GPU       : {gpu_desc}",
        f"  VRAM      : {vram_str}",
        f"  Total RAM : {ram_str}",
        f"  CPU       : {cores_str}",
        f"  Disk      : {disk_str}",
        "",
        f"Recommended profile: {profile.label}",
        "",
        "Set these lines in .env:",
        *[f"  {line}" for line in profile.env_lines],
    ]
    if profile.llm_provider == "ninerouter":
        lines.append("  (Also set NINEROUTER_API_KEY and NINEROUTER_MODEL in .env.)")
        lines.append("  (Install and run 9router first: https://github.com/decolua/9router — otherwise the bot falls back to the small Ollama model.)")
    if profile.suggest_groq_stt:
        lines.append("  (CPU < 6 cores: set GROQ_API_KEY in .env for cloud STT, or use WHISPER_MODEL=base for lighter local Whisper.)")

    lines.append("")
    lines.append("Ollama commands:")
    for cmd in build_ollama_commands(profile):
        lines.append(f"  {' '.join(cmd)}")
    return "\n".join(lines)


def maybe_install_model(
    profile: ModelProfile,
    *,
    root_dir: Path = ROOT_DIR,
    which: Callable[[str], str | None] = shutil.which,
    input_fn: Callable[[str], str] = input,
    run_fn: Callable[..., Any] = subprocess.run,
    print_fn: Callable[..., Any] = print,
) -> bool:
    """Optionally pull/create the recommended Ollama model. Returns True if commands succeeded."""
    if which("ollama") is None:
        hint = "winget install Ollama.Ollama" if sys.platform == "win32" else "https://ollama.com/download/linux"
        print_fn(f"[INFO] Ollama is not installed. Install with: {hint}")
        return False

    try:
        answer = input_fn("Download and create the recommended model now? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False

    if answer not in ("y", "yes"):
        return False

    if profile.modelfile:
        mf_path = root_dir / profile.modelfile
        if not mf_path.is_file():
            print_fn(f"[!!] Modelfile not found: {mf_path}")
            return False

    for cmd in build_ollama_commands(profile):
        print_fn(f"[RUN] {' '.join(cmd)}")
        proc = run_fn(cmd, cwd=str(root_dir), check=False)
        if getattr(proc, "returncode", 1) != 0:
            print_fn(f"[!!] Command failed (exit {getattr(proc, 'returncode', 1)}): {' '.join(cmd)}")
            return False
    return True


async def main() -> None:
    print("=== Pachinko Local Doctor ===\n")

    hw = probe_hardware(ROOT_DIR)
    profile = recommend_profile(hw)
    print(format_doctor_report(hw, profile))
    print()

    ffmpeg_ok = shutil.which("ffmpeg") is not None
    ffmpeg_hint = "winget install Gyan.FFmpeg" if sys.platform == "win32" else "sudo apt install ffmpeg"
    print(f"[{'OK' if ffmpeg_ok else '!!'}] FFmpeg on PATH: {'Found' if ffmpeg_ok else f'NOT INSTALLED ({ffmpeg_hint})'}")

    # 1. Download local offline Indonesian Piper voice
    tts = TTSEngine()
    try:
        p = await tts.ensure_piper_model()
        print(f"[OK] Offline Piper TTS model ready: {p}")
    except Exception as e:
        print(f"[!!] Failed to download Piper model: {e}")
    finally:
        await tts.close()

    # 2. Check local Ollama connection
    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            r = await client.get(f"{config.ollama_base_url.rstrip('/')}/api/tags")
            if r.status_code == 200:
                models = [m["name"] for m in r.json().get("models", [])]
                print(f"[OK] Local Ollama active ({config.ollama_base_url}). Installed models: {models or 'None yet'}")
            else:
                print(f"[!!] Ollama responded with status {r.status_code}")
    except Exception:
        print(f"[INFO] Ollama is not running at {config.ollama_base_url}.")

    print()
    maybe_install_model(profile, root_dir=ROOT_DIR)
    next_step = "double-click Pachinko.lnk (or Pachinko.pyw)." if sys.platform == "win32" else "run ./run.sh (or start the systemd service)."
    print(f"\nDone! Fill in DISCORD_TOKEN in .env, then {next_step}")


if __name__ == "__main__":
    asyncio.run(main())
