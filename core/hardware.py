"""GPU hardware detection (Ollama log + Windows registry) and live Ollama VRAM usage."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("hardware")

_CACHE_TTL_SEC = 60.0
_LOG_TAIL_BYTES = 2 * 1024 * 1024
_DISPLAY_CLASS_SUBKEY = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

_KV_RE = re.compile(r'([A-Za-z0-9_.-]+)=("(?:[^"\\]|\\.)*"|\S+)')
_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT]?i?B)\s*$", re.IGNORECASE)

_UNIT_DIVISOR_GB: dict[str, float] = {
    "tib": 1.0 / 1024.0,
    "tb": 1.0 / 1000.0,
    "gib": 1.0,
    "gb": 1.0,
    "mib": 1024.0,
    "mb": 1000.0,
    "kib": 1024.0 * 1024.0,
    "kb": 1000.0 * 1000.0,
    "b": 1024.0 * 1024.0 * 1024.0,
}

_BACKEND_MAP: dict[str, str] = {
    "rocm": "ROCm",
    "hip": "ROCm",
    "cuda": "CUDA",
    "vulkan": "Vulkan",
    "cpu": "CPU",
}


@dataclass(frozen=True)
class GpuInfo:
    name: str
    vram_total_gb: float | None
    backend: str  # "ROCm" | "CUDA" | "Vulkan" | "CPU" | "unknown"
    source: str   # "ollama-log" | "windows" | "remote" | "none"
    gpu_count: int = 1


@dataclass(frozen=True)
class OllamaPsInfo:
    running: bool
    model: str | None = None
    size: int | None = None
    size_vram: int | None = None
    gpu_pct: int | None = None


_cache_lock = threading.Lock()
_cache_key: tuple[str, str] | None = None
_cache_ts: float = 0.0
_cache_val: GpuInfo | None = None


def _is_local_ollama(base_url: str) -> tuple[bool, str]:
    raw = (base_url or "").strip()
    if not raw:
        return True, "127.0.0.1"
    if "://" not in raw:
        raw = f"http://{raw}"
    parts = urllib.parse.urlsplit(raw)
    host = (parts.hostname or "").strip().lower()
    if not host or host in _LOCAL_HOSTS:
        return True, host or "127.0.0.1"
    return False, parts.hostname or host


def _parse_size_gb(raw: str) -> float | None:
    m = _SIZE_RE.match(raw or "")
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    div = _UNIT_DIVISOR_GB.get(unit)
    if not div:
        return None
    return round(val / div, 1)


def _parse_kv(line: str) -> dict[str, str]:
    kv: dict[str, str] = {}
    for m in _KV_RE.finditer(line):
        k = m.group(1)
        v = m.group(2)
        if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
            v = v[1:-1].replace('\\"', '"')
        kv[k] = v
    return kv


def _parse_inference_compute_entry(line: str) -> tuple[GpuInfo, str, str] | None:
    kv = _parse_kv(line)
    if not kv:
        return None

    lib = kv.get("library", "").strip().lower()
    backend = _BACKEND_MAP.get(lib, "unknown")
    desc = kv.get("description", "").strip()
    name = kv.get("name", "").strip()
    gpu_name = desc or name or ("CPU" if backend == "CPU" else "Unknown")

    if backend == "CPU":
        vram_gb: float | None = None
    else:
        vram_gb = _parse_size_gb(kv.get("total", "")) or _parse_size_gb(kv.get("available", ""))

    gpu_type = kv.get("type", "").strip().lower()
    line_time = kv.get("time", "").strip()
    return GpuInfo(name=gpu_name, vram_total_gb=vram_gb, backend=backend, source="ollama-log"), gpu_type, line_time


def _parse_inference_compute_line(line: str) -> GpuInfo | None:
    entry = _parse_inference_compute_entry(line)
    return entry[0] if entry is not None else None


def _candidate_ollama_logs(log_path: str | Path | None = None) -> list[Path]:
    if log_path is not None and str(log_path).strip():
        return [Path(log_path)]
    env_path = os.getenv("OLLAMA_LOG_PATH", "").strip()
    if env_path:
        return [Path(env_path)]
    if sys.platform == "win32":
        local_app = os.getenv("LOCALAPPDATA", "").strip()
        if local_app:
            base = Path(local_app) / "Ollama"
            return [base / "server.log", base / "server-1.log"]
        return []
    paths: list[Path] = []
    try:
        paths.append(Path.home() / ".ollama" / "logs" / "server.log")
    except RuntimeError:
        pass
    paths.extend([Path("/var/log/ollama/server.log"), Path("/usr/share/ollama/.ollama/logs/server.log")])
    return paths


def _detect_gpu_from_ollama_log(log_path: str | Path | None = None) -> GpuInfo | None:
    for path in _candidate_ollama_logs(log_path):
        try:
            if not path.is_file():
                continue
            size = path.stat().st_size
            with path.open("rb") as f:
                if size > _LOG_TAIL_BYTES:
                    f.seek(size - _LOG_TAIL_BYTES)
                    f.readline()  # drop partial first line
                text = f.read().decode("utf-8", errors="replace")
            block: list[tuple[GpuInfo, str]] = []
            block_time: str | None = None
            for line in reversed(text.splitlines()):
                if 'msg="inference compute"' not in line.lower():
                    if block:
                        break
                    continue
                entry = _parse_inference_compute_entry(line)
                if entry is None:
                    if block:
                        break
                    continue
                info, gpu_type, line_time = entry
                if block_time is None:
                    block_time = line_time
                elif line_time != block_time:
                    break
                block.append((info, gpu_type))

            if block:
                non_cpu = [(info, t) for info, t in block if info.backend != "CPU"]
                if non_cpu:
                    def _rank(item: tuple[GpuInfo, str]) -> tuple[int, float]:
                        info, t = item
                        type_rank = 2 if t == "discrete" else (0 if t in ("igpu", "integrated") else 1)
                        return (type_rank, info.vram_total_gb if info.vram_total_gb is not None else -1.0)

                    best_info, _ = max(non_cpu, key=_rank)
                    return GpuInfo(
                        name=best_info.name,
                        vram_total_gb=best_info.vram_total_gb,
                        backend=best_info.backend,
                        source=best_info.source,
                        gpu_count=len(non_cpu),
                    )
                cpu_info = block[0][0]
                return GpuInfo(
                    name=cpu_info.name,
                    vram_total_gb=cpu_info.vram_total_gb,
                    backend=cpu_info.backend,
                    source=cpu_info.source,
                    gpu_count=0,
                )
        except Exception as exc:
            log.debug("Failed to read Ollama log %s: %s", path, exc)
    return None


def _detect_gpu_windows(winreg_mod: Any = None) -> GpuInfo | None:
    if winreg_mod is None:
        if sys.platform != "win32":
            return None
        import winreg as winreg_mod  # type: ignore[no-redef]

    best_name = ""
    best_bytes = 0
    try:
        with winreg_mod.OpenKey(winreg_mod.HKEY_LOCAL_MACHINE, _DISPLAY_CLASS_SUBKEY) as class_key:
            idx = 0
            while True:
                try:
                    sub_name = winreg_mod.EnumKey(class_key, idx)
                except OSError:
                    break
                idx += 1
                if not (len(sub_name) == 4 and sub_name.isdigit()):
                    continue
                try:
                    with winreg_mod.OpenKey(class_key, sub_name) as sub_key:
                        desc, _ = winreg_mod.QueryValueEx(sub_key, "DriverDesc")
                        raw_mem, _ = winreg_mod.QueryValueEx(sub_key, "HardwareInformation.qwMemorySize")
                except OSError:
                    continue
                if isinstance(raw_mem, int):
                    mem_bytes = raw_mem
                elif isinstance(raw_mem, (bytes, bytearray)):
                    mem_bytes = int.from_bytes(raw_mem, "little", signed=False)
                else:
                    continue
                if mem_bytes > best_bytes and str(desc).strip():
                    best_bytes = mem_bytes
                    best_name = str(desc).strip()
    except OSError as exc:
        log.debug("Windows GPU registry lookup failed: %s", exc)
        return None

    if not best_name or best_bytes <= 0:
        return None
    return GpuInfo(
        name=best_name,
        vram_total_gb=round(best_bytes / (1024**3), 1),
        backend="unknown",
        source="windows",
    )


def detect_gpu(
    base_url: str | None = None,
    *,
    log_path: str | Path | None = None,
    force: bool = False,
    winreg_mod: Any = None,
) -> GpuInfo:
    """Detect the GPU running Ollama (or local Windows GPU fallback). Never raises."""
    global _cache_key, _cache_ts, _cache_val
    try:
        eff_url = (base_url if base_url is not None else os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")).strip()
        eff_log = str(log_path) if log_path is not None else os.getenv("OLLAMA_LOG_PATH", "").strip()
        key = (eff_url, eff_log)
        now = time.monotonic()

        if not force and winreg_mod is None:
            with _cache_lock:
                if _cache_val is not None and _cache_key == key and (now - _cache_ts) < _CACHE_TTL_SEC:
                    return _cache_val

        is_local, host = _is_local_ollama(eff_url)
        if not is_local:
            info = GpuInfo(name=f"Remote Ollama ({host})", vram_total_gb=None, backend="unknown", source="remote")
        else:
            info = _detect_gpu_from_ollama_log(eff_log or None)
            if info is None:
                info = _detect_gpu_windows(winreg_mod=winreg_mod)
            if info is None:
                info = GpuInfo(name="Unknown", vram_total_gb=None, backend="unknown", source="none")

        if winreg_mod is None:
            with _cache_lock:
                _cache_key = key
                _cache_ts = now
                _cache_val = info
        return info
    except Exception as exc:
        log.debug("GPU detection failed: %s", exc)
        return GpuInfo(name="Unknown", vram_total_gb=None, backend="unknown", source="none")


def query_ollama_ps(
    base_url: str | None = None,
    *,
    timeout: float = 2.0,
    opener: Callable[..., Any] = urllib.request.urlopen,
    preferred_model: str | None = None,
) -> OllamaPsInfo:
    """Query Ollama GET /api/ps for the currently loaded model and GPU %."""
    eff_url = (base_url if base_url is not None else os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")).strip()
    url = f"{eff_url.rstrip('/')}/api/ps"
    try:
        with opener(url, timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return OllamaPsInfo(running=False)
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        models = [m for m in (data.get("models") or []) if isinstance(m, dict)]
        if not models:
            return OllamaPsInfo(running=True)
        if preferred_model is None:
            from config import config

            target = (config.ollama_model or "").strip()
        else:
            target = preferred_model.strip()
        m = models[0]
        if target:
            exact = next((x for x in models if str(x.get("name") or "").strip() == target), None)
            if exact is not None:
                m = exact
            elif ":" not in target:
                latest = next((x for x in models if str(x.get("name") or "").strip() == f"{target}:latest"), None)
                if latest is not None:
                    m = latest
        name = str(m.get("name") or "").strip() or None
        size = int(m["size"]) if m.get("size") is not None else None
        size_vram = int(m["size_vram"]) if m.get("size_vram") is not None else None
        gpu_pct: int | None = None
        if size and size > 0 and size_vram is not None:
            gpu_pct = max(0, min(100, round(100 * size_vram / size)))
        return OllamaPsInfo(running=True, model=name, size=size, size_vram=size_vram, gpu_pct=gpu_pct)
    except Exception:
        return OllamaPsInfo(running=False)


def get_gpu_snapshot(
    base_url: str | None = None,
    *,
    log_path: str | Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Return combined GPU hardware + live Ollama /api/ps snapshot."""
    info = detect_gpu(base_url, log_path=log_path, force=force)
    ps = OllamaPsInfo(running=False) if info.source == "remote" else query_ollama_ps(base_url)
    return {
        "name": info.name,
        "vram_total_gb": info.vram_total_gb,
        "backend": info.backend,
        "source": info.source,
        "gpu_count": info.gpu_count,
        "ollama_running": ps.running,
        "ollama_model_loaded": ps.model,
        "ollama_size": ps.size,
        "ollama_size_vram": ps.size_vram,
        "ollama_gpu_pct": ps.gpu_pct,
    }


async def get_gpu_snapshot_async(
    base_url: str | None = None,
    *,
    log_path: str | Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run get_gpu_snapshot off the asyncio event loop."""
    return await asyncio.to_thread(get_gpu_snapshot, base_url, log_path=log_path, force=force)


def format_gpu_line(snapshot: dict[str, Any]) -> str:
    """Format a single-line GPU summary for status.json and diagnostics."""
    name = str(snapshot.get("name") or "Unknown")
    if snapshot.get("source") == "remote":
        return name
    parts = [name]
    vram = snapshot.get("vram_total_gb")
    if vram is not None:
        parts.append(f"{vram:g} GB")
    backend = snapshot.get("backend")
    if backend and backend != "unknown":
        parts.append(str(backend))
    if not snapshot.get("ollama_running"):
        parts.append("Ollama not running")
    elif snapshot.get("ollama_model_loaded"):
        model = str(snapshot["ollama_model_loaded"])
        pct = snapshot.get("ollama_gpu_pct")
        if pct is not None:
            parts.append(f"{pct}% GPU ({model})")
        else:
            parts.append(model)
    else:
        parts.append("no model loaded")
    return " | ".join(parts)
