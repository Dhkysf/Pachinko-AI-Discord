# Pachinko — Autonomous Discord Voice & Chat Companion

A pure-Python Discord voice & chat companion bot (inspired by the architecture of owenliu0924/Miyoria, no code copied)—tailored for easy editing in VS Code on **Windows 11** and 100% safe for Discord accounts (using **Official Bot Token + DAVE E2EE**).

---

## ✨ Included Subsystems

1. **Brain + 7-Block Prompt + Triage (`brain/`)**
   - One unified mind for **Voice** & **Text Chat** (replies in casual Indonesian).
   - Per-channel autonomy modes (`/mode`): `off`, `mention-only`, `quiet` (2x/hr), `normal` (6x/hr), `lively` (14x/hr).
   - Quoted `<data>` prompt-injection defense (`core/safety.py`) + **Action Gate** (`brain/gate.py`).
   - Built-in tools: Web Search (`ddgs` or optional 9router `/v1/search`), Living Notebook, Timed Reminders, & Song Queue.

2. **Heart Engine & 9-Axis Relationship (`heart/`)**
   - Simulates **12 emotions** with half-life decay, valence, arousal, & energy.
   - Hidden `<emo:...>` & `<feel>...</feel>` tags update character mood and a **10-Tier Bond Ladder** (`-100..1000`) per member with daily geometric damping.

3. **Layered SQLite WAL Memory (`core/store.py`, `memory/`)**
   - **L0 Event Log**, **L1 Persistent Transcripts** (records partial spoken text when interrupted by barge-in), **L2 Hybrid Recall** (SQLite FTS5 + local n-gram vector `<1ms`), and automatic **L3 Living Notebook**.

4. **Natural Voice Pipeline (`speech/`, `voice/`)**
   - **Smart Prosodic Turn-Taking + Parked Stream**: Doesn't cut you off when you pause to think mid-sentence, yet responds snappily when your intonation finishes.
   - **Sentence Streaming + `LinePrefetch`**: Sentence 1 is spoken as soon as it leaves the LLM *while* sentence 2 is synthesized in the background.
   - **Cached Filler** (*"Hmm?"*, *"Eh, bentar..."*) + **SelfEchoGuard** (prevents speaker-to-mic feedback).
   - **Two-Stage Smart Barge-In**: Distinguishes short backchannels (*"hmm"*, *"iya"*, *"oke"*) from real interruptions (supports 28% volume ducking, pause, and seamless resume!).

5. **Web Admin Panel (`web/`)**
   - **Admin Studio (`http://127.0.0.1:7878`)**: Live emotion monitor, WebSocket event stream, hot-reload Persona & Lorebook editor, Sandbox Playground chat, Member Bond explorer, Notebook, & AI engine controls.

6. **AI Singing / Karaoke + GPU VRAM Coordinator (`sing/`, `core/vram.py`)**
   - Request songs from YouTube (`/sing`), temporarily unloads Ollama VRAM (`keep_alive: 0`) when RVC AI Cover mode is active, and plays music in the Discord voice channel.

7. **Play & Economy (`play/`)**
   - Coin wallet (`/daily` streak + fortune, `/gift` to boost Bond, `/card` SVG collectible gacha, & `/trivia` mini-game).

---

## 🚀 Running on Windows

### 1. Set Up Ollama for the Local LLM Brain
In Windows PowerShell:
```powershell
winget install Ollama.Ollama
```
Then run `setup_models.py` (or `setup.bat`) to see the recommended model profile for your GPU/RAM and pull/create the matching model from `ollama/`.

### 2. Enable Intent in Discord Developer Portal
Open https://discord.com/developers/applications → select your bot application → **Bot** menu → enable **Message Content Intent** → Save Changes. *(If disabled, the bot still runs safely in Voice + Slash Command mode.)*

### 3. Run Setup & Start
1. Extract the `pachinko` folder (e.g. to `C:\pachinko`).
2. Double-click **`setup.bat`** → fill in `DISCORD_TOKEN` and `GUILD_ID` when Notepad opens → save.
   - **Reproducible fallback:** If a fresh `setup.bat` install breaks due to a newer transitive dependency, install the known-good snapshot instead: `.venv\Scripts\python.exe -m pip install -r requirements-lock.txt`.
3. Double-click **`Pachinko.lnk`** (or **`Pachinko.pyw`**) to open **Pachinko Control**, then click **Start bot** (if the control app will not open, run `.venv\Scripts\python.exe main.py` from the project folder to see errors in a console).
4. Open **`http://127.0.0.1:7878`** in your browser to open **Pachinko Studio**!
   - **Panel Auth (`.env`, optional):** If `PANEL_TOKEN` is set, open `http://127.0.0.1:7878/?token=<PANEL_TOKEN>` (the token is saved in `sessionStorage` and stripped from the URL).
   - **Configuration (`.env`):** Set `LLM_TEMPERATURE` (`0.0`–`2.0`; leave empty to use the model/Ollama Modelfile default).

### LLM sources
- **9router (`ninerouter`, default):** Local OpenAI-compatible gateway (`NINEROUTER_BASE_URL`, `NINEROUTER_API_KEY`, `NINEROUTER_MODEL` from `GET /v1/models`). Run 9router with `--host 127.0.0.1`.
- **Ollama (`ollama`):** 100% local on your GPU (`OLLAMA_BASE_URL`, `OLLAMA_MODEL`), also used as the automatic fallback when `LLM_FALLBACK=ollama` (default).
- **OpenAI-compatible (`openai_compat`):** LM Studio / llama.cpp / vLLM (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL`).
- **Automatic fallback (`LLM_FALLBACK`):** `ollama` (default) | `none`. When `ninerouter` or `openai_compat` fails with a connection error, timeout, HTTP 5xx, 429, or 401/403, Pachinko retries once on Ollama and uses Ollama directly for a 2-minute cooldown before trying the primary again.
- **Switching:** Set `LLM_PROVIDER` in `.env`, or override per run with process env vars (e.g. `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=qwen3:8b`) without editing `.env`.
- **Privacy note:** With `ollama` (and local `openai_compat`), chat text stays on this PC. With `ninerouter`, chat text may leave this PC depending on the routed provider.
- **Out of scope:** STT (Groq stays) and 9router combos.

### Web search
- **Default (`ddgs`):** Free DuckDuckGo search (`WEB_SEARCH_PROVIDER=ddgs`).
- **9router (`ninerouter`):** Optional Google-backed search via 9router's `/v1/search` endpoint (reuses `NINEROUTER_BASE_URL` and `NINEROUTER_API_KEY`). Connect Serper or Google PSE in the 9router dashboard, then set `WEB_SEARCH_PROVIDER=ninerouter` and `WEB_SEARCH_NINEROUTER_PROVIDER=serper` (or your configured provider ID). On any 9router error or empty result, `web_search` logs a warning and falls back to `ddgs` for that query.
- **Privacy note:** Search queries leave this PC.
- **Out of scope:** Control App UI for this setting, and full web page fetching.

### Voice / TTS
- **Options & fallback:** Choose `TTS_PROVIDER` in `.env` between `edge` (default, free Indonesian neural voice), `elevenlabs` (optional API with `ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID`, `ELEVENLABS_MODEL`), or `piper` (100% local offline ONNX). When the main provider fails, `TTS_FALLBACK` (default `edge,piper`) controls the fallback order, with `piper` always kept as the last resort; ElevenLabs quota/key errors (401/402/429) trigger a 10-minute cooldown straight to the fallback.
- **Privacy note:** `edge` sends Pachinko's spoken replies (text) to Microsoft and `elevenlabs` sends them to ElevenLabs. `STT_PROVIDER=groq`, or the automatic Groq fallback (local Whisper fails and `GROQ_API_KEY` is set), sends members' voice audio to Groq. `piper` and local Whisper keep everything on this PC.
- **Out of scope:** Control App UI for TTS settings, and RVC.

### Control App (`Pachinko.lnk` / `Pachinko.pyw`)

<p align="center">
  <img width="500" alt="Pachinko Control" src="https://github.com/user-attachments/assets/701dec4b-587e-43f1-b21c-fb7bb79dec31" />
</p>

- **System tray & status:** Shows live bot state (`Stopped`, `Starting`, `Running`, `Stopping`, `Crashed`, `Already running`), uptime, Discord readiness, active LLM provider health (9router / Ollama / OpenAI-compatible), and voice session count. Closing with **X** minimizes to the tray when enabled, and tray notifications alert you if the bot crashes or the active LLM provider's health turns to error.
- **Pre-flight & LLM picker:** **Check setup** (also run before **Start bot**) checks `.env` + `DISCORD_TOKEN` presence, `ffmpeg` on `PATH`, the selected LLM source (9router or Ollama, plus optional Ollama fallback status when 9router is selected), and `PANEL_PORT`. The **LLM source** and **Model** dropdowns let you switch between `(use .env)`, 9router, and Ollama (saved per source in `data/app_settings.json`, passed via process env vars without touching `.env`).
- **Backups & diagnostics:** **Backup now** uses SQLite's online backup API to copy `data/pachinko.db` into `data/backups/pachinko-YYYYMMDD-HHMMSS.db` safely while the bot runs (keeping the newest 14). **Copy diagnostics** copies status, versions, pre-flight results, and the last 60 redacted log lines to the clipboard.
- **Restoring a backup:** Stop the bot, copy the chosen `data/backups/pachinko-*.db` file over `data/pachinko.db`, delete any stale `data/pachinko.db-wal` and `data/pachinko.db-shm` files, then start the bot again.
- **Quick actions:** Start / Stop / Restart bot, Open web panel, Run checks, Update `yt-dlp`, Repair install (`setup.bat`), Edit settings (`.env` in Notepad), and open logs/backups/project folders.
- **Emergency fallbacks:** If the control app will not open, run `.venv\Scripts\python.exe main.py` from the project folder to see errors in a console. `check.bat` remains in the root folder for syntax and test checks.
### Out of scope for the Control App
Single-file `.exe` packaging (PyInstaller), editing `.env` or API keys directly from the app, starting 9router itself from the app, and automatic bot code self-updates.

---

## 💻 Running on another PC

1. **Install prerequisites** in Windows PowerShell:
   ```powershell
   winget install Python.Python.3.12
   winget install Git.Git
   winget install Gyan.FFmpeg
   winget install Ollama.Ollama
   ```
2. **Clone the repository** with `git clone` into a fresh folder.
   - **Never copy the owner's folder:** `.venv/` contains absolute paths from the original PC, and `.env` / `data/` contain private tokens and members' memories.
3. **Run `setup.bat`** and follow the hardware doctor's recommended profile (copy the printed `.env` lines into `.env`, and accept the prompt or run the printed `ollama` commands).
   - If the doctor recommends `LLM_PROVIDER=ninerouter` (low-VRAM/RAM PCs), install and run [9router](https://github.com/decolua/9router) first — otherwise the bot falls back to the small local Ollama model.
4. **Discord bot token:** Each PC needs its **own** Discord bot application and token. Running two copies with the same token makes the bot answer twice.
5. **Ollama GPU support:** NVIDIA and supported AMD GPUs are used automatically; other GPUs may fall back to CPU. See [Ollama's official GPU documentation](https://github.com/ollama/ollama/blob/main/docs/gpu.mdx).
6. **Cloud privacy note:** `ninerouter`, `edge` TTS, and `groq` STT send data to the cloud. Local `ollama`, local Whisper, and `piper` keep everything on this PC.
7. **Out of scope:** macOS installer, CUDA `faster-whisper` (Whisper stays on CPU), and a portable `.exe`.

---

## 🐧 Running on Linux / Proxmox (headless)

1. **Recommended layout:** One unprivileged **Ubuntu 24.04** LXC on Proxmox (Python 3.12 built in) with **2–4 CPU cores**, **4–6 GB RAM**, and **20 GB disk** (add more RAM if Ollama runs in the same container). **Debian 12** also works, but is harder because Python 3.12 must be installed manually.
2. **Install apt prerequisites:**
   - **Ubuntu 24.04 (recommended — Python 3.12 built in):**
     ```bash
     sudo apt update && sudo apt install -y python3.12 python3.12-venv git ffmpeg libopus0
     ```
   - **Debian 12 (harder — needs manual Python 3.12):**
     ```bash
     sudo apt update && sudo apt install -y git ffmpeg libopus0
     ```
     Debian 12 ships Python 3.11 and Ubuntu's `deadsnakes` PPA is Ubuntu-only (Ubuntu 22.04 can use `ppa:deadsnakes/ppa`). On Debian 12, install Python 3.12 via [`uv`](https://docs.astral.sh/uv/) (`uv python install 3.12`), `pyenv`, or from source.
   - `libopus0` is required by `py-cord[voice]` on Linux. `davey`, `PyNaCl`, `faster-whisper`/`ctranslate2`, and `piper-tts`/`onnxruntime` install via prebuilt `manylinux` wheels (no extra build/apt packages needed on x86_64/aarch64). `pystray` and `Pillow` are Windows-only and skipped automatically on Linux.
3. **Clone & run setup:**
   ```bash
   git clone <your-repo-url> /opt/pachinko
   cd /opt/pachinko
   ./setup.sh
   ```
   `setup.sh` creates `.venv`, installs dependencies (falling back to `requirements-lock.txt` on failure), creates `.env` with `chmod 600`, and runs `setup_models.py` (hardware doctor).
4. **Edit `.env` & test-run:**
   - Set `DISCORD_TOKEN` and `GUILD_ID`, plus the doctor's recommended lines (on CPU-only boxes with `<6` cores, it suggests `LLM_PROVIDER=ninerouter`, `LLM_FALLBACK=ollama`, `OLLAMA_MODEL=qwen3:1.7b`, `WHISPER_MODEL=base`, and `STT_PROVIDER=groq`).
   - Test interactively with `./run.sh` (Ctrl+C to stop).
5. **Run as a systemd service:**
   ```bash
   sudo useradd -r -s /usr/sbin/nologin -d /opt/pachinko pachinko
   sudo chown -R pachinko:pachinko /opt/pachinko
   sudo cp deploy/pachinko.service /etc/systemd/system/pachinko.service
   sudo systemctl daemon-reload
   sudo systemctl enable --now pachinko
   ```
   - View logs: `journalctl -u pachinko -f`
   - Stop cleanly (`SIGTERM`): `sudo systemctl stop pachinko`
   - Optional: if Ollama runs on the same host, add `ollama.service` to `After=` in `pachinko.service`.
6. **Web Admin Panel:** Stays bound to `127.0.0.1:7878` by default. Reach it via SSH port forwarding (`ssh -L 7878:127.0.0.1:7878 user@host`) or Tailscale. If you set `PANEL_HOST=0.0.0.0`, **`PANEL_TOKEN` is required**.
7. **9router:** Run 9router in the same container bound to `127.0.0.1`, or point `NINEROUTER_BASE_URL` at another machine.
8. **Discord token:** Never run two copies of Pachinko with the same Discord token.
9. **Out of scope:** Docker image, GPU passthrough, and a Linux tray/desktop app.

---

## 🎮 Discord Slash Commands (17 Commands)

| Command | Description |
|---|---|
| `/join` / `/leave` | Join / leave voice channel (DAVE E2EE + Smart Turn) |
| `/say <pesan>` | Chat via text (also spoken in voice if connected) |
| `/mode <level>` | Set autonomous reply frequency in this channel (`off`, `mention-only`, `quiet`, `normal`, `lively`) |
| `/mood` | View character's emotion spectrum, valence, & energy |
| `/bond` | View closeness tier (9-Axis Bond) & character notes about you |
| `/sing <lagu>` / `/skip` / `/queue` | Request a YouTube song / karaoke, skip track, view queue |
| `/daily` / `/card` / `/gift` | Claim daily coins + fortune, draw SVG collectible card, gift coins |
| `/trivia` | Start a quick coin-reward trivia mini-game in chat |
| `/remind <menit> <catatan>` | Set a reminder (delivered in chat & voice!) |
| `/privacy` / `/reset` / `/reload` | Toggle auto-greeting privacy, clear short-term chat history, reload persona |

---

## 🛠️ Development

Double-click **`check.bat`** (or run `.venv\Scripts\python.exe -m compileall -q ...` and `.venv\Scripts\python.exe -m unittest discover tests -v`) to syntax-check all modules and run the offline unit test suite.

### Runtime Files & Exit Codes
- **Logs:** `data/logs/pachinko.log` (UTF-8, rotated at 5 MB × 3 backups).
- **Single-instance lock:** `data/run/bot.lock` (`pid`, `started`). Removed on clean exit; stale locks are replaced.
- **Status file:** `data/run/status.json` (updated on start and every 10 s with `state`, `pid`, `started`, `discord_ready`, `voice_sessions`, `llm_ok`, `llm_provider`, `llm_model`, `ollama_model`, `llm_last_provider`, `llm_last_model`, `llm_fallback_active`). Removed on clean exit.
- **Stop request:** Create `data/run/stop.request` to trigger a clean shutdown (deleted automatically).
- **Exit codes:** `0` clean stop, `3` already running, `78` login/config error (check `DISCORD_TOKEN`), `1` crash.
