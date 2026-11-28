"""Tests for core.hardware GPU detection, /api/ps, config GPU_VRAM_GB, panel escaping, and diagnostics."""
from __future__ import annotations

import json
import os
import tempfile
import types
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.extras import build_diagnostics
from app.process import BotStatus, STATE_RUNNING
from config import AppConfig, config
from core.bus import EventBus
from core.runtime import write_status
from web.server import create_web_app


class _FakeHTTPResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False


class _FakeRegKey:
    def __init__(self, values: dict[str, object] | None = None, subkeys: dict[str, _FakeRegKey] | None = None) -> None:
        self.values = values or {}
        self.subkeys = subkeys or {}

    def __enter__(self) -> _FakeRegKey:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False


class _FakeWinReg:
    HKEY_LOCAL_MACHINE = object()

    def __init__(self, root: _FakeRegKey) -> None:
        self._root = root

    def OpenKey(self, key: object, sub_key: str) -> _FakeRegKey:
        if key is self.HKEY_LOCAL_MACHINE:
            if sub_key in self._root.subkeys:
                return self._root.subkeys[sub_key]
            raise FileNotFoundError(sub_key)
        assert isinstance(key, _FakeRegKey)
        if sub_key in key.subkeys:
            return key.subkeys[sub_key]
        raise FileNotFoundError(sub_key)

    def EnumKey(self, key: _FakeRegKey, index: int) -> str:
        names = list(key.subkeys.keys())
        if index >= len(names):
            raise OSError("No more data")
        return names[index]

    def QueryValueEx(self, key: _FakeRegKey, name: str) -> tuple[object, int]:
        if name not in key.values:
            raise FileNotFoundError(name)
        return key.values[name], 0


def _make_test_app():
    bus = EventBus()
    prof = SimpleNamespace(
        profile_id="default",
        display_name="Pachinko",
        temperament="tsundere",
        default_channel_mode="quiet",
        identity_md="",
        style_md="",
        examples_md="",
        lore_entries=[],
    )

    async def _noop(*_args, **_kwargs):
        return 1

    return create_web_app(
        store=SimpleNamespace(),
        bus=bus,
        profiles=SimpleNamespace(current=prof),
        heart=SimpleNamespace(state_summary=lambda _t: {"dominant": "neutral", "valence": 0.0, "energy": 0.8, "active_emotions": {}}),
        memory=SimpleNamespace(upsert_note=_noop, remember=_noop, delete_notes=_noop, delete_memories=_noop),
        gate=SimpleNamespace(paused=False),
        brain=SimpleNamespace(),
        singing=SimpleNamespace(snapshot=lambda: {"current": None, "queue": []}, skip_current=lambda: True),
    )


class TestHardwareDetection(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_parse_ollama_log_three_formats_and_last_line_wins(self) -> None:
        from core.hardware import detect_gpu

        log_rocm = self.tmp_dir / "rocm.log"
        log_rocm.write_text(
            'time=2026-11-29T01:00:00Z level=INFO source=gpu.go:100 msg="inference compute" id=GPU-0 library=rocm compute=gfx1201 driver=6.2 name=ROCm0 description="AMD Radeon RX 9070" total="15.9 GiB" available="15.5 GiB"\n',
            encoding="utf-8",
        )
        info = detect_gpu("http://127.0.0.1:11434", log_path=log_rocm, force=True)
        self.assertEqual(info.name, "AMD Radeon RX 9070")
        self.assertEqual(info.vram_total_gb, 15.9)
        self.assertEqual(info.backend, "ROCm")
        self.assertEqual(info.source, "ollama-log")

        log_cuda = self.tmp_dir / "cuda.log"
        log_cuda.write_text(
            'time=2026-11-29T01:00:00Z level=INFO msg="inference compute" library=cuda name=CUDA0 description="NVIDIA GeForce RTX 4060 Laptop GPU" total="8192 MiB"\n',
            encoding="utf-8",
        )
        info_cuda = detect_gpu("http://localhost:11434", log_path=log_cuda, force=True)
        self.assertEqual(info_cuda.name, "NVIDIA GeForce RTX 4060 Laptop GPU")
        self.assertEqual(info_cuda.vram_total_gb, 8.0)
        self.assertEqual(info_cuda.backend, "CUDA")
        self.assertEqual(info_cuda.source, "ollama-log")

        log_cpu = self.tmp_dir / "cpu.log"
        log_cpu.write_text(
            'time=2026-11-29T01:00:00Z level=INFO msg="inference compute" id=cpu library=cpu compute="" name=cpu description="" total="32.0 GiB"\n',
            encoding="utf-8",
        )
        info_cpu = detect_gpu("http://[::1]:11434", log_path=log_cpu, force=True)
        self.assertEqual(info_cpu.backend, "CPU")
        self.assertIsNone(info_cpu.vram_total_gb)
        self.assertEqual(info_cpu.source, "ollama-log")

        # Last matching line wins
        log_multi = self.tmp_dir / "multi.log"
        log_multi.write_text(
            'msg="inference compute" library=cpu name=cpu total="32.0 GiB"\n'
            'msg="other" foo=bar\n'
            'msg="inference compute" library=rocm name=ROCm0 description="AMD Radeon RX 9070" total="15.9 GiB"\n',
            encoding="utf-8",
        )
        info_multi = detect_gpu("http://127.0.0.1:11434", log_path=log_multi, force=True)
        self.assertEqual(info_multi.name, "AMD Radeon RX 9070")
        self.assertEqual(info_multi.backend, "ROCm")

    def test_multi_gpu_ollama_log_selection_and_start_blocks(self) -> None:
        from core.hardware import detect_gpu, get_gpu_snapshot

        # discrete then iGPU in same start block -> discrete wins
        log_disc_first = self.tmp_dir / "disc_first.log"
        log_disc_first.write_text(
            'time=2026-11-29T01:00:00Z level=INFO msg="inference compute" library=rocm type=discrete description="AMD Radeon RX 9070" total="15.9 GiB"\n'
            'time=2026-11-29T01:00:00Z level=INFO msg="inference compute" library=vulkan type=iGPU description="AMD Radeon(TM) Graphics" total="2.0 GiB"\n',
            encoding="utf-8",
        )
        info = detect_gpu("http://127.0.0.1:11434", log_path=log_disc_first, force=True)
        self.assertEqual(info.name, "AMD Radeon RX 9070")
        self.assertEqual(info.backend, "ROCm")
        self.assertEqual(info.gpu_count, 2)

        # iGPU then discrete in same start block -> discrete wins even if iGPU has more VRAM
        log_igpu_first = self.tmp_dir / "igpu_first.log"
        log_igpu_first.write_text(
            'time=2026-11-29T01:00:00Z level=INFO msg="inference compute" library=vulkan type=integrated description="AMD Radeon(TM) Graphics" total="16.0 GiB"\n'
            'time=2026-11-29T01:00:00Z level=INFO msg="inference compute" library=cuda type=discrete description="NVIDIA GeForce RTX 4060" total="8.0 GiB"\n',
            encoding="utf-8",
        )
        info2 = detect_gpu("http://127.0.0.1:11434", log_path=log_igpu_first, force=True)
        self.assertEqual(info2.name, "NVIDIA GeForce RTX 4060")
        self.assertEqual(info2.backend, "CUDA")
        self.assertEqual(info2.gpu_count, 2)

        # two discrete GPUs -> larger VRAM wins
        log_two_disc = self.tmp_dir / "two_disc.log"
        log_two_disc.write_text(
            'time=2026-11-29T01:00:00Z level=INFO msg="inference compute" library=cuda type=discrete description="RTX 4060" total="8.0 GiB"\n'
            'time=2026-11-29T01:00:00Z level=INFO msg="inference compute" library=cuda type=discrete description="RTX 4090" total="24.0 GiB"\n',
            encoding="utf-8",
        )
        info3 = detect_gpu("http://127.0.0.1:11434", log_path=log_two_disc, force=True)
        self.assertEqual(info3.name, "RTX 4090")
        self.assertEqual(info3.vram_total_gb, 24.0)
        self.assertEqual(info3.gpu_count, 2)

        # older start block with bigger GPU followed by newer start block (gap of other lines) -> newer wins
        log_gap = self.tmp_dir / "gap.log"
        log_gap.write_text(
            'time=2026-11-29T01:00:00Z level=INFO msg="inference compute" library=cuda type=discrete description="RTX 4090" total="24.0 GiB"\n'
            'time=2026-11-29T02:00:00Z level=INFO msg="starting server"\n'
            'time=2026-11-29T02:00:01Z level=INFO msg="inference compute" library=rocm type=discrete description="RX 9070" total="15.9 GiB"\n',
            encoding="utf-8",
        )
        info4 = detect_gpu("http://127.0.0.1:11434", log_path=log_gap, force=True)
        self.assertEqual(info4.name, "RX 9070")
        self.assertEqual(info4.gpu_count, 1)

        # older start block with bigger GPU followed by newer start block (different time= on adjacent lines) -> newer wins
        log_time = self.tmp_dir / "time_split.log"
        log_time.write_text(
            'time=2026-11-29T01:00:00Z level=INFO msg="inference compute" library=cuda type=discrete description="RTX 4090" total="24.0 GiB"\n'
            'time=2026-11-29T02:00:00Z level=INFO msg="inference compute" library=rocm type=discrete description="RX 9070" total="15.9 GiB"\n',
            encoding="utf-8",
        )
        info5 = detect_gpu("http://127.0.0.1:11434", log_path=log_time, force=True)
        self.assertEqual(info5.name, "RX 9070")
        self.assertEqual(info5.gpu_count, 1)

        # cpu-only block -> CPU, gpu_count == 0
        log_cpu_only = self.tmp_dir / "cpu_only.log"
        log_cpu_only.write_text(
            'time=2026-11-29T01:00:00Z level=INFO msg="inference compute" library=cpu name=cpu description="" total="32.0 GiB"\n',
            encoding="utf-8",
        )
        info6 = detect_gpu("http://127.0.0.1:11434", log_path=log_cpu_only, force=True)
        self.assertEqual(info6.backend, "CPU")
        self.assertIsNone(info6.vram_total_gb)
        self.assertEqual(info6.gpu_count, 0)

        # cpu line alongside GPU line in same block -> GPU wins, gpu_count == 1
        log_gpu_and_cpu = self.tmp_dir / "gpu_and_cpu.log"
        log_gpu_and_cpu.write_text(
            'time=2026-11-29T01:00:00Z level=INFO msg="inference compute" library=rocm type=discrete description="RX 9070" total="15.9 GiB"\n'
            'time=2026-11-29T01:00:00Z level=INFO msg="inference compute" library=cpu name=cpu description="" total="32.0 GiB"\n',
            encoding="utf-8",
        )
        info7 = detect_gpu("http://127.0.0.1:11434", log_path=log_gpu_and_cpu, force=True)
        self.assertEqual(info7.name, "RX 9070")
        self.assertEqual(info7.gpu_count, 1)

        snap = get_gpu_snapshot("http://127.0.0.1:11434", log_path=log_disc_first, force=True)
        self.assertEqual(snap["gpu_count"], 2)

    def test_missing_log_falls_back_to_windows_registry_largest_adapter(self) -> None:
        from core.hardware import detect_gpu

        class_path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        class_key = _FakeRegKey(
            subkeys={
                "0000": _FakeRegKey(
                    values={
                        "DriverDesc": "AMD Radeon(TM) Graphics",
                        "HardwareInformation.qwMemorySize": 512 * 1024 * 1024,
                    }
                ),
                "0001": _FakeRegKey(
                    values={
                        "DriverDesc": "AMD Radeon RX 9070",
                        "HardwareInformation.qwMemorySize": (16 * (1024**3)).to_bytes(8, "little"),
                    }
                ),
            }
        )
        fake_winreg = _FakeWinReg(_FakeRegKey(subkeys={class_path: class_key}))
        missing_log = self.tmp_dir / "does-not-exist.log"
        info = detect_gpu("http://127.0.0.1:11434", log_path=missing_log, force=True, winreg_mod=fake_winreg)
        self.assertEqual(info.name, "AMD Radeon RX 9070")
        self.assertEqual(info.vram_total_gb, 16.0)
        self.assertEqual(info.backend, "unknown")
        self.assertEqual(info.source, "windows")

    def test_remote_url_does_not_read_local_log(self) -> None:
        from core.hardware import detect_gpu

        log_file = self.tmp_dir / "server.log"
        log_file.write_text('msg="inference compute" library=rocm description="Local GPU" total="16.0 GiB"\n', encoding="utf-8")
        with patch("core.hardware._detect_gpu_from_ollama_log") as log_mock:
            info = detect_gpu("http://192.168.1.50:11434", log_path=log_file, force=True)
        log_mock.assert_not_called()
        self.assertEqual(info.source, "remote")
        self.assertEqual(info.name, "Remote Ollama (192.168.1.50)")
        self.assertIsNone(info.vram_total_gb)

    def test_query_ollama_ps_parses_gpu_pct_and_handles_not_running(self) -> None:
        from core.hardware import query_ollama_ps

        payload = json.dumps(
            {"models": [{"name": "qwen3-8k", "size": 6_000_000_000, "size_vram": 3_700_000_000}]}
        ).encode("utf-8")
        ps = query_ollama_ps("http://127.0.0.1:11434", opener=lambda *_a, **_kw: _FakeHTTPResponse(payload))
        self.assertTrue(ps.running)
        self.assertEqual(ps.model, "qwen3-8k")
        self.assertEqual(ps.gpu_pct, 62)

        def fail_opener(*_a, **_kw):
            raise urllib.error.URLError("connection refused")

        ps_down = query_ollama_ps("http://127.0.0.1:11434", opener=fail_opener)
        self.assertFalse(ps_down.running)
        self.assertIsNone(ps_down.model)
        self.assertIsNone(ps_down.gpu_pct)

    def test_query_ollama_ps_prefers_configured_model(self) -> None:
        from core.hardware import query_ollama_ps

        payload = json.dumps(
            {
                "models": [
                    {"name": "nomic-embed-text:latest", "size": 300_000_000, "size_vram": 300_000_000},
                    {"name": "qwen3-8k:latest", "size": 6_000_000_000, "size_vram": 6_000_000_000},
                ]
            }
        ).encode("utf-8")

        with patch.object(config, "ollama_model", "qwen3-8k:latest"):
            ps = query_ollama_ps("http://127.0.0.1:11434", opener=lambda *_a, **_kw: _FakeHTTPResponse(payload))
        self.assertEqual(ps.model, "qwen3-8k:latest")
        self.assertEqual(ps.gpu_pct, 100)

        with patch.object(config, "ollama_model", "qwen3-8k"):
            ps_tag = query_ollama_ps("http://127.0.0.1:11434", opener=lambda *_a, **_kw: _FakeHTTPResponse(payload))
        self.assertEqual(ps_tag.model, "qwen3-8k:latest")

        with patch.object(config, "ollama_model", "other-model"):
            ps_fallback = query_ollama_ps("http://127.0.0.1:11434", opener=lambda *_a, **_kw: _FakeHTTPResponse(payload))
        self.assertEqual(ps_fallback.model, "nomic-embed-text:latest")

    def test_gpu_vram_gb_config_auto_explicit_and_garbage(self) -> None:
        from core.hardware import GpuInfo

        with (
            patch.dict(os.environ, {"GPU_VRAM_GB": "auto"}, clear=True),
            patch("core.hardware.detect_gpu", return_value=GpuInfo("RX 9070", 15.9, "ROCm", "ollama-log")),
        ):
            cfg = AppConfig()
            self.assertEqual(cfg.gpu_vram_gb, 16)
            self.assertTrue(cfg.gpu_vram_auto)

        with (
            patch.dict(os.environ, {"GPU_VRAM_GB": "auto"}, clear=True),
            patch("core.hardware.detect_gpu", return_value=GpuInfo("Unknown", None, "unknown", "none")),
        ):
            cfg_fallback = AppConfig()
            self.assertEqual(cfg_fallback.gpu_vram_gb, 8)
            self.assertTrue(cfg_fallback.gpu_vram_auto)

        with (
            patch.dict(os.environ, {"GPU_VRAM_GB": "12"}, clear=True),
            patch("core.hardware.detect_gpu", return_value=GpuInfo("RX 9070", 15.9, "ROCm", "ollama-log")),
        ):
            cfg_explicit = AppConfig()
            self.assertEqual(cfg_explicit.gpu_vram_gb, 12)
            self.assertFalse(cfg_explicit.gpu_vram_auto)

        with (
            patch.dict(os.environ, {"GPU_VRAM_GB": "garbage"}, clear=True),
            patch("core.hardware.detect_gpu", return_value=GpuInfo("Unknown", None, "unknown", "none")),
        ):
            cfg_bad = AppConfig()
            self.assertEqual(cfg_bad.gpu_vram_gb, 8)

    def test_api_status_and_panel_escaping(self) -> None:
        fake_snap = {
            "name": "<b>Evil GPU</b>",
            "vram_total_gb": 16.0,
            "backend": "ROCm",
            "source": "ollama-log",
            "ollama_running": True,
            "ollama_model_loaded": "qwen3-8k",
            "ollama_size": 6_000_000_000,
            "ollama_size_vram": 6_000_000_000,
            "ollama_gpu_pct": 100,
        }
        with (
            patch.object(config, "panel_token", ""),
            patch.object(config, "panel_host", "127.0.0.1"),
            patch.object(config, "panel_port", 7878),
            patch("web.server.get_gpu_snapshot_async", new=AsyncMock(return_value=fake_snap)),
        ):
            client = TestClient(_make_test_app(), base_url="http://127.0.0.1:7878")
            res = client.get("/api/status", headers={"Host": "127.0.0.1:7878"})
        self.assertEqual(res.status_code, 200)
        rt = res.json()["runtime"]
        self.assertEqual(rt["gpu"]["name"], "<b>Evil GPU</b>")
        self.assertEqual(rt["gpu"]["ollama_gpu_pct"], 100)

        root = Path(__file__).resolve().parent.parent
        html = (root / "web" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("RX 9070", html)
        self.assertIn("Detecting...", html)

        js = (root / "web" / "static" / "panel.js").read_text(encoding="utf-8")
        self.assertIn("renderGpu", js)
        self.assertIn("esc(", js)
        self.assertIn("gpu_count", js)
        self.assertIn("more GPU", js)

    def test_status_json_and_diagnostics_include_gpu_line(self) -> None:
        status_path = self.tmp_dir / "status.json"
        gpu_line = "AMD Radeon RX 9070 | 16 GB | ROCm | 100% GPU (qwen3-8k)"
        write_status(
            status_path,
            state="running",
            started=1700000000,
            discord_ready=True,
            voice_sessions=0,
            llm_ok=True,
            gpu=gpu_line,
        )
        data = json.loads(status_path.read_text(encoding="utf-8"))
        self.assertEqual(data["gpu"], gpu_line)

        log_path = self.tmp_dir / "pachinko.log"
        log_path.write_text("", encoding="utf-8")
        diag = build_diagnostics(
            status=BotStatus(state=STATE_RUNNING, pid=1, uptime=10, gpu=gpu_line),
            preflight=[],
            log_path=log_path,
        )
        self.assertIn(f"GPU: {gpu_line}", diag)


if __name__ == "__main__":
    unittest.main()
