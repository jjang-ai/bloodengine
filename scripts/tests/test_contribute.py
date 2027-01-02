#!/usr/bin/env python3
"""Tests for scripts/contribute.py Windows RAM/GPU probing and sanitization."""

from __future__ import annotations

import platform
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import contribute  # noqa: E402


class ContributeWindowsTests(unittest.TestCase):
    def test_windows_probe_detects_ram_and_nvidia_rtx50(self) -> None:
        def fake_which(name: str) -> str | None:
            return f"C:\\Tools\\{name}.exe" if name in ("nvidia-smi", "vulkaninfo", "git") else None

        def fake_run_cmd(cmd: list[str], timeout: int = 20) -> tuple[int, str]:
            if cmd[0] == "git":
                return 0, "abc1234"
            if cmd[0] == "nvidia-smi" and "--query-gpu=name,memory.total,driver_version" in cmd:
                return 0, "NVIDIA GeForce RTX 5090, 32607 MiB, 572.16"
            if cmd == ["nvidia-smi"]:
                return 0, "| NVIDIA-SMI 572.16  Driver Version: 572.16  CUDA Version: 13.0 |"
            if cmd[0] == "vulkaninfo":
                return 0, "\tdeviceName = NVIDIA GeForce RTX 5090\n\tdeviceName = AMD Radeon(TM) Graphics"
            return 1, ""

        with mock.patch("platform.system", return_value="Windows"), \
             mock.patch("platform.machine", return_value="AMD64"), \
             mock.patch("shutil.which", side_effect=fake_which), \
             mock.patch.object(contribute, "run_cmd", side_effect=fake_run_cmd), \
             mock.patch.object(contribute, "probe_windows_ram_gb", return_value=64, create=True):
            info = contribute.probe_machine(REPO_ROOT)

        self.assertEqual(info["ram_gb"], 64)
        self.assertTrue(any("RTX 5090" in g for g in info["gpus"]), f"gpus={info['gpus']}")
        self.assertIn("AMD Radeon(TM) Graphics", info["vulkan_devices"])
        self.assertEqual(info["cuda_version"], "13.0")
        self.assertEqual(info["recommended_backend"], "cuda-blackwell")

    def test_windows_probe_falls_back_to_cim_for_amd_gpu_without_nvidia_smi(self) -> None:
        def fake_which(name: str) -> str | None:
            return "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" if name == "powershell" else None

        def fake_run_cmd(cmd: list[str], timeout: int = 20) -> tuple[int, str]:
            if cmd[0] == "git":
                return 0, "abc1234"
            if cmd[0] == "powershell":
                return 0, "AMD Radeon RX 7900 XTX"
            return 127, "not found"

        with mock.patch("platform.system", return_value="Windows"), \
             mock.patch("platform.machine", return_value="AMD64"), \
             mock.patch("shutil.which", side_effect=fake_which), \
             mock.patch.object(contribute, "run_cmd", side_effect=fake_run_cmd), \
             mock.patch.object(contribute, "probe_windows_ram_gb", return_value=32, create=True):
            info = contribute.probe_machine(REPO_ROOT)

        self.assertEqual(info["ram_gb"], 32)
        self.assertIn("AMD Radeon RX 7900 XTX", info["gpus"])
        self.assertEqual(info["recommended_backend"], "vulkan")

    @unittest.skipIf(platform.system() != "Windows", "Live Windows host RAM/GPU probe runs on Windows")
    def test_live_windows_host_reports_ram_and_gpu(self) -> None:
        info = contribute.probe_machine(REPO_ROOT)
        self.assertIsInstance(info["ram_gb"], int)
        self.assertGreater(info["ram_gb"], 0)
        self.assertTrue(len(info["gpus"]) > 0 or len(info["vulkan_devices"]) > 0, "No GPU detected on Windows host")


if __name__ == "__main__":
    unittest.main()
