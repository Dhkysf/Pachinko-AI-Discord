"""Offline unit tests for headless Linux support (paths, cores, RAM, GPU unknown + /api/ps, SIGTERM, markers)."""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from packaging.requirements import Requirement

import main as main_mod
from core.hardware import GpuInfo, _candidate_ollama_logs, get_gpu_snapshot, query_ollama_ps
from core.runtime import _process_info
from setup_models import (
    HardwareInfo,
    get_physical_cpu_cores,
    get_total_ram_gb,
    maybe_install_model,
    recommend_profile,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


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


class TestLinuxHardwareAndRuntime(unittest.TestCase):
    def test_candidate_ollama_logs_linux_and_missing_home(self) -> None:
        with (
            mock.patch("core.hardware.sys.platform", "linux"),
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch("core.hardware.Path.home", return_value=Path("/home/pachinko")),
        ):
            paths = _candidate_ollama_logs()
            self.assertEqual(
                paths,
                [
                    Path("/home/pachinko/.ollama/logs/server.log"),
                    Path("/var/log/ollama/server.log"),
                    Path("/usr/share/ollama/.ollama/logs/server.log"),
                ],
            )

        with (
            mock.patch("core.hardware.sys.platform", "linux"),
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch("core.hardware.Path.home", side_effect=RuntimeError("no HOME")),
        ):
            paths_no_home = _candidate_ollama_logs()
            self.assertEqual(
                paths_no_home,
                [
                    Path("/var/log/ollama/server.log"),
                    Path("/usr/share/ollama/.ollama/logs/server.log"),
                ],
            )

    def test_linux_unknown_gpu_still_reads_api_ps(self) -> None:
        ps_payload = json.dumps(
            {"models": [{"name": "qwen3:1.7b", "size": 1_500_000_000, "size_vram": 0}]}
        ).encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            missing_log = Path(tmp) / "missing.log"
            with (
                mock.patch("core.hardware.sys.platform", "linux"),
                mock.patch(
                    "core.hardware.query_ollama_ps",
                    side_effect=lambda base_url=None, **_kw: query_ollama_ps(
                        base_url, opener=lambda *_a, **_kw2: _FakeHTTPResponse(ps_payload)
                    ),
                ),
            ):
                snap = get_gpu_snapshot("http://127.0.0.1:11434", log_path=missing_log, force=True)

        self.assertEqual(snap["name"], "Unknown")
        self.assertEqual(snap["backend"], "unknown")
        self.assertEqual(snap["source"], "none")
        self.assertTrue(snap["ollama_running"])
        self.assertEqual(snap["ollama_model_loaded"], "qwen3:1.7b")
        self.assertEqual(snap["ollama_gpu_pct"], 0)

    def test_linux_proc_process_info(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp)
            (proc_root / "101").mkdir()
            (proc_root / "101" / "comm").write_text("python3.12\n", encoding="utf-8")
            (proc_root / "102").mkdir()
            (proc_root / "102" / "comm").write_text("systemd\n", encoding="utf-8")

            with (
                mock.patch("core.runtime.sys.platform", "linux"),
                mock.patch("core.runtime.os.kill", return_value=None),
            ):
                self.assertEqual(_process_info(101, proc_root=proc_root), (True, None))
                self.assertEqual(_process_info(102, proc_root=proc_root), (False, None))

            with (
                mock.patch("core.runtime.sys.platform", "linux"),
                mock.patch("core.runtime.os.kill", side_effect=ProcessLookupError),
            ):
                self.assertEqual(_process_info(101, proc_root=proc_root), (False, None))


class TestLinuxDoctorAndScripts(unittest.TestCase):
    def test_linux_ram_from_proc_meminfo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            meminfo = Path(tmp) / "meminfo"
            meminfo.write_text("MemTotal:        4194304 kB\nMemFree:         1000000 kB\n", encoding="utf-8")
            with mock.patch("setup_models.sys.platform", "linux"):
                self.assertEqual(get_total_ram_gb(meminfo_path=meminfo), 4.0)
                self.assertIsNone(get_total_ram_gb(meminfo_path=Path(tmp) / "missing"))
                meminfo.write_text("MemTotal:        unknown\n", encoding="utf-8")
                self.assertIsNone(get_total_ram_gb(meminfo_path=meminfo))

    def test_linux_physical_cpu_cores_cpuinfo_and_affinity(self) -> None:
        ht_cpuinfo = "\n\n".join(
            f"processor\t: {i}\nphysical id\t: 0\ncore id\t\t: {i % 4}"
            for i in range(8)
        )
        vm_cpuinfo = "\n\n".join(f"processor\t: {i}\nmodel name\t: QEMU" for i in range(4))

        with tempfile.TemporaryDirectory() as tmp:
            cpuinfo = Path(tmp) / "cpuinfo"
            cpuinfo.write_text(ht_cpuinfo, encoding="utf-8")
            with mock.patch("setup_models.sys.platform", "linux"):
                # 4 cores / 8 threads all allowed -> 4 physical cores
                self.assertEqual(
                    get_physical_cpu_cores(8, cpuinfo_path=cpuinfo, getaffinity=lambda _pid: set(range(8))),
                    4,
                )
                # LXC cpuset pinned to {0, 4} (two HT siblings of core 0) -> 1 physical core
                self.assertEqual(
                    get_physical_cpu_cores(8, cpuinfo_path=cpuinfo, getaffinity=lambda _pid: {0, 4}),
                    1,
                )

                # VM / LXC without physical id / core id -> affinity count
                cpuinfo.write_text(vm_cpuinfo, encoding="utf-8")
                self.assertEqual(
                    get_physical_cpu_cores(8, cpuinfo_path=cpuinfo, getaffinity=lambda _pid: {0, 1, 2, 3}),
                    4,
                )

    def test_cpu_only_doctor_profile_suggests_whisper_base_and_groq(self) -> None:
        prof_small = recommend_profile(
            HardwareInfo(
                gpu=GpuInfo("Unknown", None, "unknown", "none", gpu_count=0),
                ram_gb=4.0,
                cpu_cores=4,
                disk_free_gb=20.0,
            )
        )
        self.assertEqual(prof_small.tier, "low")
        self.assertEqual(prof_small.ollama_model, "qwen3:1.7b")
        self.assertTrue(prof_small.suggest_groq_stt)
        self.assertIn("WHISPER_MODEL=base", prof_small.env_lines)
        self.assertIn("STT_PROVIDER=groq", prof_small.env_lines)

        prof_big = recommend_profile(
            HardwareInfo(
                gpu=GpuInfo("Unknown", None, "unknown", "none", gpu_count=0),
                ram_gb=16.0,
                cpu_cores=8,
                disk_free_gb=20.0,
            )
        )
        self.assertFalse(prof_big.suggest_groq_stt)
        self.assertNotIn("WHISPER_MODEL=base", prof_big.env_lines)
        self.assertNotIn("STT_PROVIDER=groq", prof_big.env_lines)

    def test_linux_ollama_hint(self) -> None:
        prof = recommend_profile(HardwareInfo(GpuInfo("Unknown", None, "unknown", "none", 0), 4.0, 2, 20.0))
        msgs: list[str] = []
        with mock.patch("setup_models.sys.platform", "linux"):
            maybe_install_model(prof, root_dir=REPO_ROOT, which=lambda _n: None, print_fn=msgs.append)
        self.assertTrue(any("https://ollama.com/download/linux" in m for m in msgs))

    def test_requirements_markers_keep_windows_unchanged_and_skip_tray_on_linux(self) -> None:
        for fname in ("requirements.txt", "requirements-lock.txt"):
            lines = (REPO_ROOT / fname).read_text(encoding="utf-8").splitlines()
            reqs = [Requirement(line.strip()) for line in lines if line.strip() and not line.strip().startswith("#")]
            win_env = {"sys_platform": "win32"}
            linux_env = {"sys_platform": "linux"}
            for req in reqs:
                self.assertTrue(
                    req.marker is None or req.marker.evaluate(win_env),
                    f"{fname}: {req} unexpectedly skipped on win32",
                )
            skipped_linux = {req.name.lower() for req in reqs if req.marker and not req.marker.evaluate(linux_env)}
            self.assertEqual(skipped_linux, {"pystray", "pillow"}, f"{fname} skipped unexpected packages: {skipped_linux}")

    def test_linux_scripts_and_service_use_lf_line_endings(self) -> None:
        for rel in ("setup.sh", "run.sh", "deploy/pachinko.service"):
            raw = (REPO_ROOT / rel).read_bytes()
            self.assertNotIn(b"\r", raw, f"{rel} contains CRLF")


class TestSigtermShutdown(unittest.IsolatedAsyncioTestCase):
    def test_install_sigterm_handler_registers_and_cleans_up(self) -> None:
        registered: dict[int, object] = {}

        class _FakeLoop:
            def add_signal_handler(self, sig, cb):
                registered[sig] = cb

            def remove_signal_handler(self, sig):
                registered.pop(sig, None)

        called = 0

        def _on_stop() -> None:
            nonlocal called
            called += 1

        cleanup = main_mod.install_sigterm_handler(_FakeLoop(), _on_stop)  # type: ignore[arg-type]
        self.assertIn(signal.SIGTERM, registered)
        registered[signal.SIGTERM]()  # type: ignore[operator]
        self.assertEqual(called, 1)
        cleanup()
        self.assertNotIn(signal.SIGTERM, registered)

        class _WinLoop:
            def add_signal_handler(self, _sig, _cb):
                raise NotImplementedError

        noop_cleanup = main_mod.install_sigterm_handler(_WinLoop(), _on_stop)  # type: ignore[arg-type]
        noop_cleanup()

    async def test_run_all_exits_cleanly_on_sigterm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            captured_cb: list[object] = []
            cleanup_calls = 0

            def _fake_install_sigterm(_loop, on_stop):
                captured_cb.append(on_stop)

                def _cleanup() -> None:
                    nonlocal cleanup_calls
                    cleanup_calls += 1

                return _cleanup

            class _FakeStore:
                def __init__(self, *_a, **_kw) -> None:
                    self.closed = False

                async def init(self) -> None:
                    return None

                async def close(self) -> None:
                    self.closed = True

            class _FakeUviServer:
                def __init__(self, _cfg) -> None:
                    self.should_exit = False

                async def serve(self) -> None:
                    while not self.should_exit:
                        await asyncio.sleep(0.02)

            async def _noop_async(*_a, **_kw) -> None:
                return None

            fake_llm = SimpleNamespace(
                check_health=mock.AsyncMock(return_value=True),
                status_snapshot=lambda: ("ninerouter", "m", False),
                last_ok=True,
                close=mock.AsyncMock(),
            )

            async def _trigger_soon() -> None:
                await asyncio.sleep(0.05)
                self.assertEqual(len(captured_cb), 1)
                captured_cb[0]()  # type: ignore[operator]

            async def _fake_bot_start(_token: str) -> None:
                await asyncio.get_running_loop().create_future()

            fake_bot = SimpleNamespace(
                start=_fake_bot_start,
                close=mock.AsyncMock(),
                is_closed=lambda: False,
                voice_sessions={},
            )

            patches = [
                mock.patch.object(main_mod.config, "discord_token", "fake-token"),
                mock.patch.object(main_mod.config, "db_path", Path(tmp) / "test.db"),
                mock.patch("main.install_sigterm_handler", side_effect=_fake_install_sigterm),
                mock.patch("main.build_discord_bot", return_value=fake_bot),
                mock.patch("main.migrate_legacy_db"),
                mock.patch("main.migrate_person_topic_notes", new=_noop_async),
                mock.patch("main.migrate_fact_duplicates", new=_noop_async),
                mock.patch("main.Store", _FakeStore),
                mock.patch("main.ProfileManager", return_value=SimpleNamespace(reload=mock.AsyncMock(return_value=SimpleNamespace(half_life_mins=45.0)))),
                mock.patch("main.HeartEngine", return_value=SimpleNamespace(load=mock.AsyncMock())),
                mock.patch("main.MemoryManager", return_value=SimpleNamespace()),
                mock.patch("main.ActionGate", return_value=SimpleNamespace(load=mock.AsyncMock())),
                mock.patch("main.SingingEngine", return_value=SimpleNamespace(start=lambda: None, stop=mock.AsyncMock(), enqueue=mock.AsyncMock())),
                mock.patch("main.ToolBox", return_value=SimpleNamespace()),
                mock.patch("main.LLMClient", return_value=fake_llm),
                mock.patch("main.TriageEngine", return_value=SimpleNamespace()),
                mock.patch("main.BrainRunner", return_value=SimpleNamespace()),
                mock.patch("main.STTEngine", return_value=SimpleNamespace(close=mock.AsyncMock())),
                mock.patch("main.TTSEngine", return_value=SimpleNamespace(close=mock.AsyncMock())),
                mock.patch("main.EconomyAndPlay", return_value=SimpleNamespace()),
                mock.patch("main.create_web_app", return_value=SimpleNamespace()),
                mock.patch("main.uvicorn.Config", return_value=SimpleNamespace()),
                mock.patch("main.uvicorn.Server", _FakeUviServer),
            ]
            with contextlib.ExitStack() as stack:
                for p in patches:
                    stack.enter_context(p)
                trigger_task = asyncio.create_task(_trigger_soon())
                await asyncio.wait_for(main_mod.run_all(run_dir=run_dir, started=1000), timeout=3.0)
                await trigger_task

            self.assertEqual(cleanup_calls, 1)
            self.assertFalse((run_dir / "status.json").exists())


class TestDiscordLoginFailure(unittest.TestCase):
    def test_main_login_failure_exits_78_logs_one_line_without_token_and_cleans_up(self) -> None:
        import discord

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            secret_token = "SUPER_SECRET_FAKE_TOKEN_12345"

            class _FakeStore:
                def __init__(self, *_a, **_kw) -> None:
                    pass

                async def init(self) -> None:
                    return None

                async def close(self) -> None:
                    return None

            class _FakeUviServer:
                def __init__(self, _cfg) -> None:
                    self.should_exit = False

                async def serve(self) -> None:
                    while not self.should_exit:
                        await asyncio.sleep(0.02)

            async def _noop_async(*_a, **_kw) -> None:
                return None

            fake_llm = SimpleNamespace(
                check_health=mock.AsyncMock(return_value=True),
                status_snapshot=lambda: ("ninerouter", "m", False),
                last_ok=True,
                close=mock.AsyncMock(),
            )
            fake_bot = SimpleNamespace(
                start=mock.AsyncMock(side_effect=discord.LoginFailure("Improper token has been passed.")),
                close=mock.AsyncMock(),
                is_closed=lambda: False,
                voice_sessions={},
            )

            patches = [
                mock.patch("main.DATA_DIR", data_dir),
                mock.patch("main.setup_logging"),
                mock.patch("main.pop_startup_warnings", return_value=[]),
                mock.patch.object(main_mod.config, "discord_token", secret_token),
                mock.patch.object(main_mod.config, "db_path", data_dir / "test.db"),
                mock.patch("main.migrate_legacy_db"),
                mock.patch("main.migrate_person_topic_notes", new=_noop_async),
                mock.patch("main.migrate_fact_duplicates", new=_noop_async),
                mock.patch("main.Store", _FakeStore),
                mock.patch("main.ProfileManager", return_value=SimpleNamespace(reload=mock.AsyncMock(return_value=SimpleNamespace(half_life_mins=45.0)))),
                mock.patch("main.HeartEngine", return_value=SimpleNamespace(load=mock.AsyncMock())),
                mock.patch("main.MemoryManager", return_value=SimpleNamespace()),
                mock.patch("main.ActionGate", return_value=SimpleNamespace(load=mock.AsyncMock())),
                mock.patch("main.SingingEngine", return_value=SimpleNamespace(start=lambda: None, stop=mock.AsyncMock(), enqueue=mock.AsyncMock())),
                mock.patch("main.ToolBox", return_value=SimpleNamespace()),
                mock.patch("main.LLMClient", return_value=fake_llm),
                mock.patch("main.TriageEngine", return_value=SimpleNamespace()),
                mock.patch("main.BrainRunner", return_value=SimpleNamespace()),
                mock.patch("main.STTEngine", return_value=SimpleNamespace(close=mock.AsyncMock())),
                mock.patch("main.TTSEngine", return_value=SimpleNamespace(close=mock.AsyncMock())),
                mock.patch("main.EconomyAndPlay", return_value=SimpleNamespace()),
                mock.patch("main.create_web_app", return_value=SimpleNamespace()),
                mock.patch("main.uvicorn.Config", return_value=SimpleNamespace()),
                mock.patch("main.uvicorn.Server", _FakeUviServer),
                mock.patch("main.build_discord_bot", return_value=fake_bot),
            ]
            with contextlib.ExitStack() as stack:
                for p in patches:
                    stack.enter_context(p)
                with self.assertLogs("pachinko", level="ERROR") as cm:
                    rc = main_mod.main()

            self.assertEqual(rc, 78)
            self.assertEqual(len(cm.records), 1)
            self.assertEqual(cm.records[0].getMessage(), "Discord login failed: check DISCORD_TOKEN in .env")
            self.assertIsNone(cm.records[0].exc_info)
            self.assertNotIn(secret_token, "\n".join(cm.output))
            self.assertFalse((data_dir / "run" / "bot.lock").exists())
            self.assertFalse((data_dir / "run" / "status.json").exists())

    def test_main_missing_token_exits_78_without_starting_bot_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            mock_build_bot = mock.MagicMock()
            patches = [
                mock.patch("main.DATA_DIR", data_dir),
                mock.patch("main.setup_logging"),
                mock.patch("main.pop_startup_warnings", return_value=[]),
                mock.patch.object(main_mod.config, "discord_token", "   "),
                mock.patch("main.build_discord_bot", mock_build_bot),
            ]
            with contextlib.ExitStack() as stack:
                for p in patches:
                    stack.enter_context(p)
                with self.assertLogs("pachinko", level="ERROR") as cm:
                    rc = main_mod.main()

            self.assertEqual(rc, 78)
            mock_build_bot.assert_not_called()
            self.assertEqual(len(cm.records), 1)
            self.assertEqual(cm.records[0].getMessage(), "Discord login failed: check DISCORD_TOKEN in .env")
            self.assertIsNone(cm.records[0].exc_info)
            self.assertFalse((data_dir / "run" / "bot.lock").exists())
            self.assertFalse((data_dir / "run" / "status.json").exists())

    def test_service_prevents_restart_on_exit_78(self) -> None:
        service_text = (REPO_ROOT / "deploy/pachinko.service").read_text(encoding="utf-8")
        self.assertIn("RestartPreventExitStatus=78", service_text)


if __name__ == "__main__":
    unittest.main()
