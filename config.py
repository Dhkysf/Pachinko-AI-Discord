"""Main Pachinko configuration (optimized for Windows + AMD RX 9070 16GB)."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger("config")

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
PROFILES_DIR = ROOT_DIR / "profiles"


_startup_warnings: list[str] = []


def _warn_config(msg: str, *args: object) -> None:
    formatted = msg % args if args else msg
    if logging.getLogger().handlers or log.handlers:
        log.warning("%s", formatted)
    else:
        _startup_warnings.append(formatted)


def pop_startup_warnings() -> list[str]:
    warnings = list(_startup_warnings)
    _startup_warnings.clear()
    return warnings


VALID_LLM_PROVIDERS: tuple[str, ...] = ("ninerouter", "ollama", "openai_compat")
VALID_LLM_FALLBACKS: tuple[str, ...] = ("ollama", "none")


def _llm_provider() -> str:
    raw = os.getenv("LLM_PROVIDER", "").strip().lower()
    if not raw:
        return "ninerouter"
    if raw not in VALID_LLM_PROVIDERS:
        _warn_config("Unsupported LLM_PROVIDER=%r; using 'ninerouter'.", raw)
        return "ninerouter"
    return raw


def _llm_fallback() -> str:
    raw = os.getenv("LLM_FALLBACK", "").strip().lower()
    if not raw:
        return "ollama"
    if raw not in VALID_LLM_FALLBACKS:
        _warn_config("Unsupported LLM_FALLBACK=%r; using 'ollama'.", raw)
        return "ollama"
    return raw


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "y", "on")


def _int(name: str, default: int) -> int:
    val = os.getenv(name, "").strip()
    return int(val) if val else default


def _float(name: str, default: float) -> float:
    val = os.getenv(name, "").strip()
    return float(val) if val else default


def _opt_float(name: str, lo: float, hi: float) -> float | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        val = float(raw)
        if lo <= val <= hi:
            return val
    except ValueError:
        pass
    log.warning("Ignoring invalid %s=%r (expected number in %s..%s); using model default.", name, raw, lo, hi)
    return None


def _csv(name: str, default: str = "") -> tuple[str, ...]:
    raw = os.getenv(name, default)
    return tuple(x.strip() for x in raw.split(",") if x.strip())


def _gpu_vram_gb() -> int:
    raw = os.getenv("GPU_VRAM_GB", "auto").strip().lower()
    if raw not in ("", "auto"):
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
        _warn_config("Ignoring invalid GPU_VRAM_GB=%r (expected positive integer or 'auto'); using auto.", raw)
    from core.hardware import detect_gpu

    info = detect_gpu(
        os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip(),
        log_path=os.getenv("OLLAMA_LOG_PATH", "").strip() or None,
    )
    if info.vram_total_gb is not None:
        return max(1, round(info.vram_total_gb))
    return 8


@dataclass
class AppConfig:
    # --- Discord ---
    discord_token: str = field(default_factory=lambda: os.getenv("DISCORD_TOKEN", "").strip())
    guild_id: int | None = field(
        default_factory=lambda: int(os.getenv("GUILD_ID")) if os.getenv("GUILD_ID", "").strip() else None
    )
    owner_ids: tuple[int, ...] = field(
        default_factory=lambda: tuple(int(x) for x in _csv("OWNER_IDS") if x.isdigit())
    )

    # --- Character & Database ---
    profile_id: str = field(default_factory=lambda: os.getenv("PROFILE_ID", "default"))
    db_path: Path = field(
        default_factory=lambda: Path(os.getenv("DB_PATH", "").strip() or str(DATA_DIR / "pachinko.db"))
    )

    # --- LLM (Default: 9router, with local Ollama automatic fallback) ---
    # Options: "ninerouter" | "ollama" | "openai_compat"
    llm_provider: str = field(default_factory=_llm_provider)
    # Automatic fallback when primary fails: "ollama" (default) | "none"
    llm_fallback: str = field(default_factory=_llm_fallback)
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip())
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen3:8b").strip())
    ollama_keep_alive: str = field(default_factory=lambda: os.getenv("OLLAMA_KEEP_ALIVE", "15m").strip())
    ollama_log_path: str = field(default_factory=lambda: os.getenv("OLLAMA_LOG_PATH", "").strip())
    llm_temperature: float | None = field(default_factory=lambda: _opt_float("LLM_TEMPERATURE", 0.0, 2.0))
    llm_compact_prompt: bool = field(default_factory=lambda: _bool("LLM_COMPACT_PROMPT", True))

    ninerouter_base_url: str = field(
        default_factory=lambda: os.getenv("NINEROUTER_BASE_URL", "http://127.0.0.1:20128/v1").strip()
    )
    ninerouter_api_key: str = field(default_factory=lambda: os.getenv("NINEROUTER_API_KEY", "").strip())
    ninerouter_model: str = field(default_factory=lambda: os.getenv("NINEROUTER_MODEL", "").strip())

    # --- Web Search ---
    # Options: "ddgs" | "ninerouter"
    web_search_provider: str = field(
        default_factory=lambda: os.getenv("WEB_SEARCH_PROVIDER", "ddgs").strip().lower()
    )
    web_search_ninerouter_provider: str = field(
        default_factory=lambda: os.getenv("WEB_SEARCH_NINEROUTER_PROVIDER", "").strip()
    )

    openai_base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1").strip())
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "lm-studio").strip())
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "qwen3-8b").strip())

    # --- STT / ASR (Default: Local Faster-Whisper, optional Groq) ---
    # Options: "local_whisper" | "groq"
    stt_provider: str = field(default_factory=lambda: os.getenv("STT_PROVIDER", "local_whisper").lower())
    whisper_model: str = field(default_factory=lambda: os.getenv("WHISPER_MODEL", "small"))
    whisper_device: str = field(default_factory=lambda: os.getenv("WHISPER_DEVICE", "auto"))
    whisper_compute_type: str = field(default_factory=lambda: os.getenv("WHISPER_COMPUTE_TYPE", "int8"))
    stt_language: str = field(default_factory=lambda: os.getenv("STT_LANGUAGE", "id"))
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip())
    groq_stt_model: str = field(default_factory=lambda: os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo"))

    # --- TTS (Default: "piper" 100% offline ONNX or "edge" free Indonesian neural, + optional RVC clone) ---
    # Options: "piper" | "edge" | "elevenlabs"
    tts_provider: str = field(default_factory=lambda: os.getenv("TTS_PROVIDER", "edge").strip().lower())
    tts_fallback: tuple[str, ...] = field(
        default_factory=lambda: tuple(x.lower() for x in _csv("TTS_FALLBACK", "edge,piper"))
    )
    piper_model_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("PIPER_MODEL_PATH", str(MODELS_DIR / "piper" / "id_ID-news_tts-medium.onnx"))
        )
    )
    edge_tts_voice: str = field(default_factory=lambda: os.getenv("EDGE_TTS_VOICE", "id-ID-GadisNeural"))
    edge_tts_rate: str = field(default_factory=lambda: os.getenv("EDGE_TTS_RATE", "+6%"))
    edge_tts_pitch: str = field(default_factory=lambda: os.getenv("EDGE_TTS_PITCH", "+8Hz"))
    elevenlabs_api_key: str = field(default_factory=lambda: os.getenv("ELEVENLABS_API_KEY", "").strip())
    elevenlabs_voice_id: str = field(default_factory=lambda: os.getenv("ELEVENLABS_VOICE_ID", "").strip())
    elevenlabs_model: str = field(default_factory=lambda: os.getenv("ELEVENLABS_MODEL", "eleven_flash_v2_5"))

    # Optional local character voice conversion (Applio / RVC HTTP or CLI)
    rvc_enabled: bool = field(default_factory=lambda: _bool("RVC_ENABLED", False))
    rvc_api_url: str = field(default_factory=lambda: os.getenv("RVC_API_URL", "http://127.0.0.1:7897"))
    rvc_model_path: str = field(default_factory=lambda: os.getenv("RVC_MODEL_PATH", ""))
    rvc_pitch_shift: int = field(default_factory=lambda: _int("RVC_PITCH_SHIFT", 0))

    # --- Voice & Smart Turn-Taking ---
    vad_rms_threshold: int = field(default_factory=lambda: _int("VAD_RMS_THRESHOLD", 420))
    turn_fast_silence_ms: int = field(default_factory=lambda: _int("TURN_FAST_SILENCE_MS", 550))
    turn_max_silence_ms: int = field(default_factory=lambda: _int("TURN_MAX_SILENCE_MS", 1350))
    min_speech_ms: int = field(default_factory=lambda: _int("MIN_SPEECH_MS", 320))
    filler_enabled: bool = field(default_factory=lambda: _bool("FILLER_ENABLED", True))
    filler_delay_ms: int = field(default_factory=lambda: _int("FILLER_DELAY_MS", 1300))
    allow_barge_in: bool = field(default_factory=lambda: _bool("ALLOW_BARGE_IN", True))
    log_voice_to_text: bool = field(default_factory=lambda: _bool("LOG_VOICE_TO_TEXT", True))

    # --- Autonomy & Brain ---
    default_channel_mode: str = field(default_factory=lambda: os.getenv("DEFAULT_CHANNEL_MODE", "quiet"))
    autonomy_enabled: bool = field(default_factory=lambda: _bool("AUTONOMY_ENABLED", True))
    max_history_turns: int = field(default_factory=lambda: _int("MAX_HISTORY_TURNS", 18))

    # --- Web Admin Panel ---
    panel_host: str = field(default_factory=lambda: os.getenv("PANEL_HOST", "127.0.0.1"))
    panel_port: int = field(default_factory=lambda: _int("PANEL_PORT", 7878))
    panel_token: str = field(default_factory=lambda: os.getenv("PANEL_TOKEN", "").strip())

    # --- GPU VRAM Budget ---
    gpu_vram_auto: bool = field(
        default_factory=lambda: os.getenv("GPU_VRAM_GB", "auto").strip().lower() in ("", "auto")
    )
    gpu_vram_gb: int = field(default_factory=_gpu_vram_gb)
    vram_offload_for_singing: bool = field(default_factory=lambda: _bool("VRAM_OFFLOAD_FOR_SINGING", True))

    def active_model(self) -> str:
        if self.llm_provider == "ninerouter":
            return self.ninerouter_model
        if self.llm_provider == "openai_compat":
            return self.openai_model
        return self.ollama_model


config = AppConfig()


def active_model() -> str:
    return config.active_model()
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
