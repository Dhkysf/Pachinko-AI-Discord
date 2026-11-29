#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")"

echo "=============================================================="
echo "  Pachinko Setup (Linux headless)"
echo "=============================================================="
echo

# Verified apt packages for Debian 12 / Ubuntu 24.04:
#   git ffmpeg libopus0 python3.12-venv
# Prebuilt manylinux cp312 wheels cover davey, PyNaCl, faster-whisper/ctranslate2,
# and piper-tts/onnxruntime (no extra apt build deps needed on x86_64/aarch64).

if ! command -v python3.12 >/dev/null 2>&1; then
  echo "[!] python3.12 is not installed."
  echo "    Ubuntu 24.04 : sudo apt update && sudo apt install -y python3.12 python3.12-venv"
  echo "    Ubuntu 22.04 : sudo add-apt-repository ppa:deadsnakes/ppa && sudo apt update && sudo apt install -y python3.12 python3.12-venv"
  echo "    Debian 12    : ships Python 3.11 (deadsnakes PPA is Ubuntu-only)."
  echo "                   Install Python 3.12 via uv (uv python install 3.12), pyenv, or source."
  exit 1
fi

if ! command -v git >/dev/null 2>&1; then
  echo "[!] git is not installed. Run: sudo apt update && sudo apt install -y git"
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[!] ffmpeg is not installed. Run: sudo apt update && sudo apt install -y ffmpeg"
  exit 1
fi

if ! python3.12 -c 'import ctypes.util, sys; sys.exit(0 if ctypes.util.find_library("opus") else 1)' >/dev/null 2>&1; then
  echo "[WARN] libopus0 not found (required for Discord voice via py-cord[voice])."
  echo "       Install: sudo apt update && sudo apt install -y libopus0"
fi

if ! command -v ollama >/dev/null 2>&1; then
  echo "[INFO] Ollama not found on PATH (optional for local fallback; see https://ollama.com/download/linux)."
fi

if [ ! -x .venv/bin/python ]; then
  echo "[1/3] Creating Python 3.12 virtual environment..."
  if ! python3.12 -m venv .venv; then
    rm -rf .venv
    echo "[!] Failed to create .venv. On Debian/Ubuntu, install: sudo apt install -y python3.12-venv"
    exit 1
  fi
fi

echo "[2/3] Installing Python packages (Core + DAVE Voice + Local STT/TTS + Web Panel)..."
.venv/bin/python -m pip install --upgrade pip -q
if ! .venv/bin/python -m pip install -r requirements.txt; then
  echo "[WARN] requirements.txt failed; falling back to requirements-lock.txt..."
  .venv/bin/python -m pip install -r requirements-lock.txt
fi

if [ ! -f .env ]; then
  cp .env.example .env
  chmod 600 .env
  echo "[INFO] Created .env from .env.example (chmod 600)."
  echo "       Edit .env and set DISCORD_TOKEN, GUILD_ID, and the doctor recommendations below."
fi

echo "[3/3] Running hardware doctor & downloading offline Piper voice model..."
.venv/bin/python setup_models.py

echo
echo "Setup complete! Start with ./run.sh or install deploy/pachinko.service."
