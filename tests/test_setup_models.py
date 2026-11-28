"""Offline unit tests for setup_models.py hardware doctor, profiles, and Modelfiles."""
from __future__ import annotations

import ctypes
import re
import struct
import subprocess
import unittest
from pathlib import Path
from unittest import mock

from core.hardware import GpuInfo
from setup_models import (
    HardwareInfo,
    build_ollama_commands,
    format_doctor_report,
    get_physical_cpu_cores,
    maybe_install_model,
    probe_hardware,
    recommend_profile,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestSetupModels(unittest.TestCase):
    def test_recommend_profile_tiers(self) -> None:
        p16 = recommend_profile(
            HardwareInfo(
                gpu=GpuInfo("GPU A", 16.0, "ROCm", "ollama-log", gpu_count=1),
                ram_gb=32.0,
                cpu_cores=8,
                disk_free_gb=100.0,
            )
        )
        self.assertEqual(p16.tier, "high")
        self.assertEqual(p16.llm_provider, "ollama")
        self.assertEqual(p16.ollama_model, "qwen3-8k")
        self.assertIn("LLM_PROVIDER=ollama", p16.env_lines)
        self.assertIn("OLLAMA_MODEL=qwen3-8k", p16.env_lines)
        self.assertNotIn("STT_PROVIDER=groq", p16.env_lines)

        p6 = recommend_profile(
            HardwareInfo(
                gpu=GpuInfo("GPU B", 6.0, "CUDA", "ollama-log", gpu_count=1),
                ram_gb=16.0,
                cpu_cores=8,
                disk_free_gb=50.0,
            )
        )
        self.assertEqual(p6.tier, "mid")
        self.assertEqual(p6.llm_provider, "ollama")
        self.assertEqual(p6.ollama_model, "qwen3-4b-8k")
        self.assertIn("OLLAMA_MODEL=qwen3-4b-8k", p6.env_lines)

        p2 = recommend_profile(
            HardwareInfo(
                gpu=GpuInfo("GPU C", 2.0, "Vulkan", "ollama-log", gpu_count=1),
                ram_gb=16.0,
                cpu_cores=8,
                disk_free_gb=50.0,
            )
        )
        self.assertEqual(p2.tier, "low")
        self.assertEqual(p2.llm_provider, "ninerouter")
        self.assertEqual(p2.ollama_model, "qwen3:1.7b")
        self.assertIn("LLM_PROVIDER=ninerouter", p2.env_lines)
        self.assertIn("LLM_FALLBACK=ollama", p2.env_lines)
        self.assertIn("OLLAMA_MODEL=qwen3:1.7b", p2.env_lines)

        p_cpu = recommend_profile(
            HardwareInfo(
                gpu=GpuInfo("CPU", None, "CPU", "ollama-log", gpu_count=0),
                ram_gb=16.0,
                cpu_cores=4,
                disk_free_gb=50.0,
            )
        )
        self.assertEqual(p_cpu.tier, "low")
        self.assertTrue(p_cpu.suggest_groq_stt)
        self.assertIn("STT_PROVIDER=groq", p_cpu.env_lines)

        p_nogpu = recommend_profile(
            HardwareInfo(
                gpu=GpuInfo("Unknown", None, "unknown", "none", gpu_count=0),
                ram_gb=16.0,
                cpu_cores=8,
                disk_free_gb=50.0,
            )
        )
        self.assertEqual(p_nogpu.tier, "low")
        self.assertFalse(p_nogpu.suggest_groq_stt)

        p_lowram = recommend_profile(
            HardwareInfo(
                gpu=GpuInfo("GPU A", 16.0, "CUDA", "ollama-log", gpu_count=1),
                ram_gb=8.0,
                cpu_cores=8,
                disk_free_gb=50.0,
            )
        )
        self.assertEqual(p_lowram.tier, "low")
        self.assertEqual(p_lowram.llm_provider, "ninerouter")

        # 8 GB cards often report 7.9 GiB; 4 GB cards often report 3.6 GiB
        p_79 = recommend_profile(
            HardwareInfo(
                gpu=GpuInfo("GPU 8G", 7.9, "CUDA", "ollama-log", gpu_count=1),
                ram_gb=16.0,
                cpu_cores=8,
                disk_free_gb=50.0,
            )
        )
        self.assertEqual(p_79.tier, "high")
        self.assertEqual(p_79.ollama_model, "qwen3-8k")

        p_36 = recommend_profile(
            HardwareInfo(
                gpu=GpuInfo("GPU 4G", 3.6, "CUDA", "ollama-log", gpu_count=1),
                ram_gb=16.0,
                cpu_cores=8,
                disk_free_gb=50.0,
            )
        )
        self.assertEqual(p_36.tier, "mid")
        self.assertEqual(p_36.ollama_model, "qwen3-4b-8k")

        p_34 = recommend_profile(
            HardwareInfo(
                gpu=GpuInfo("GPU 3G", 3.4, "CUDA", "ollama-log", gpu_count=1),
                ram_gb=16.0,
                cpu_cores=8,
                disk_free_gb=50.0,
            )
        )
        self.assertEqual(p_34.tier, "low")
        self.assertEqual(p_34.ollama_model, "qwen3:1.7b")

    def test_printed_env_lines_match_env_example_and_config(self) -> None:
        env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        config_src = (REPO_ROOT / "config.py").read_text(encoding="utf-8")
        env_keys = set(re.findall(r"^#?\s*([A-Z0-9_]+)=", env_example, flags=re.MULTILINE))

        profiles = [
            recommend_profile(HardwareInfo(GpuInfo("G", 16.0, "CUDA", "ollama-log"), 32.0, 4, 50.0)),
            recommend_profile(HardwareInfo(GpuInfo("G", 6.0, "CUDA", "ollama-log"), 16.0, 8, 50.0)),
            recommend_profile(HardwareInfo(GpuInfo("CPU", None, "CPU", "none", 0), 8.0, 4, 50.0)),
        ]
        for prof in profiles:
            for line in prof.env_lines:
                key = line.split("=", 1)[0]
                self.assertIn(key, env_keys, f"{key} missing from .env.example")
                self.assertIn(key, config_src, f"{key} missing from config.py")

    def test_build_ollama_commands_and_modelfiles(self) -> None:
        p_high = recommend_profile(HardwareInfo(GpuInfo("G", 16.0, "CUDA", "ollama-log"), 32.0, 8, 50.0))
        self.assertEqual(
            build_ollama_commands(p_high),
            [
                ["ollama", "pull", "qwen3:8b"],
                ["ollama", "create", "qwen3-8k", "-f", str(Path("ollama/Modelfile.qwen3-8k"))],
            ],
        )
        p_mid = recommend_profile(HardwareInfo(GpuInfo("G", 6.0, "CUDA", "ollama-log"), 16.0, 8, 50.0))
        self.assertEqual(
            build_ollama_commands(p_mid),
            [
                ["ollama", "pull", "qwen3:4b"],
                ["ollama", "create", "qwen3-4b-8k", "-f", str(Path("ollama/Modelfile.qwen3-4b-8k"))],
            ],
        )
        p_low = recommend_profile(HardwareInfo(GpuInfo("CPU", None, "CPU", "none", 0), 8.0, 8, 50.0))
        self.assertEqual(build_ollama_commands(p_low), [["ollama", "pull", "qwen3:1.7b"]])

        mf8 = (REPO_ROOT / "ollama" / "Modelfile.qwen3-8k").read_text(encoding="utf-8")
        self.assertIn("FROM qwen3:8b", mf8)
        self.assertIn("PARAMETER num_ctx 8192", mf8)

        mf4 = (REPO_ROOT / "ollama" / "Modelfile.qwen3-4b-8k").read_text(encoding="utf-8")
        self.assertIn("FROM qwen3:4b", mf4)
        self.assertIn("PARAMETER num_ctx 8192", mf4)

    def test_maybe_install_model_skips_without_ollama_and_runs_with_args(self) -> None:
        p_high = recommend_profile(HardwareInfo(GpuInfo("G", 16.0, "CUDA", "ollama-log"), 32.0, 8, 50.0))

        # No ollama installed -> no prompt, no subprocess
        msgs: list[str] = []
        ran = maybe_install_model(
            p_high,
            root_dir=REPO_ROOT,
            which=lambda _n: None,
            input_fn=lambda _p: (_ for _ in ()).throw(AssertionError("should not prompt")),
            run_fn=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not run")),
            print_fn=msgs.append,
        )
        self.assertFalse(ran)
        self.assertTrue(any("winget install Ollama.Ollama" in m for m in msgs))

        # User answers N -> no subprocess
        ran_no = maybe_install_model(
            p_high,
            root_dir=REPO_ROOT,
            which=lambda _n: "ollama.exe",
            input_fn=lambda _p: "n",
            run_fn=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not run")),
            print_fn=lambda _m: None,
        )
        self.assertFalse(ran_no)

        # User answers y -> runs pull then create with argument lists
        calls: list[list[str]] = []

        def fake_run(cmd, **_kw):
            calls.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0)

        ran_yes = maybe_install_model(
            p_high,
            root_dir=REPO_ROOT,
            which=lambda _n: "ollama.exe",
            input_fn=lambda _p: "y",
            run_fn=fake_run,
            print_fn=lambda _m: None,
        )
        self.assertTrue(ran_yes)
        self.assertEqual(calls, build_ollama_commands(p_high))

        # Report contains hardware summary
        report = format_doctor_report(
            HardwareInfo(GpuInfo("Test GPU", 16.0, "CUDA", "ollama-log"), 32.0, 8, 50.0),
            p_high,
        )
        self.assertIn("Test GPU", report)
        self.assertIn("OLLAMA_MODEL=qwen3-8k", report)

    def test_physical_cpu_cores_and_report_formatting(self) -> None:
        fake_records = (struct.pack("<II", 0, 48) + b"\x00" * 40) * 6

        def fake_get_proc_info(_rel, buf, length_ptr):
            length_obj = ctypes.cast(length_ptr, ctypes.POINTER(ctypes.c_ulong)).contents
            if buf is None:
                length_obj.value = len(fake_records)
                return 0
            ctypes.memmove(buf, fake_records, len(fake_records))
            length_obj.value = len(fake_records)
            return 1

        with mock.patch("setup_models.sys.platform", "win32"):
            fake_fn = mock.MagicMock(side_effect=fake_get_proc_info)
            with mock.patch.object(ctypes.windll.kernel32, "GetLogicalProcessorInformationEx", fake_fn):
                self.assertEqual(get_physical_cpu_cores(12), 6)

        # Fallback to logical // 2 when not on win32
        with mock.patch("setup_models.sys.platform", "linux"):
            self.assertEqual(get_physical_cpu_cores(12), 6)
            self.assertEqual(get_physical_cpu_cores(8), 4)
            self.assertEqual(get_physical_cpu_cores(1), 1)
            self.assertEqual(get_physical_cpu_cores(0), 0)

        # probe_hardware + format_doctor_report with fake core/thread count & 9router note
        with (
            mock.patch("setup_models.detect_gpu", return_value=GpuInfo("CPU", None, "CPU", "none", 0)),
            mock.patch("setup_models.get_total_ram_gb", return_value=16.0),
            mock.patch("setup_models.get_free_disk_gb", return_value=50.0),
            mock.patch("setup_models.os.cpu_count", return_value=8),
            mock.patch("setup_models.get_physical_cpu_cores", return_value=4),
        ):
            hw = probe_hardware(REPO_ROOT)

        self.assertEqual(hw.cpu_cores, 4)
        self.assertEqual(hw.cpu_threads, 8)
        prof = recommend_profile(hw)
        self.assertTrue(prof.suggest_groq_stt)
        report = format_doctor_report(hw, prof)
        self.assertIn("4/8 cores/threads", report)
        self.assertIn("https://github.com/decolua/9router", report)
        self.assertIn("falls back", report)


if __name__ == "__main__":
    unittest.main()
