#!/usr/bin/env python3
"""Host-only tests for scripts/contribute.py. No model or GPU."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import contribute as c  # noqa: E402

SCRIPT = Path(c.__file__).resolve()


@unittest.skipIf(os.name == "nt", "the fake engine is a shell script")
class Engine(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        self.engine = self.dir / "bloodengine"
        self.engine.write_text("#!/bin/sh\necho fake discover output\n")
        self.engine.chmod(0o755)

    def run_script(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=self.dir,
                              capture_output=True, text=True, timeout=120)

    def test_find_binary_returns_an_absolute_path(self):
        cwd = os.getcwd()
        os.chdir(self.dir)
        try:
            self.assertEqual(c.find_binary(self.dir, "./bloodengine"), self.engine)
        finally:
            os.chdir(cwd)

    def test_relative_engine_path_runs(self):
        res = self.run_script("--engine", "./bloodengine", "--json")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(json.loads(res.stdout)["discover"], "fake discover output")

    def test_missing_engine_fails(self):
        for extra in ([], ["--json"]):
            res = self.run_script("--engine", "./no-such-engine", *extra)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("no-such-engine", res.stderr)

    def test_engine_that_cannot_start_fails(self):
        self.engine.chmod(0o644)
        for extra in ([], ["--json"]):
            res = self.run_script("--engine", str(self.engine), *extra)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("could not start", res.stderr)

    def test_failing_discover_fails(self):
        self.engine.write_text("#!/bin/sh\necho broken >&2\nexit 3\n")
        res = self.run_script("--engine", str(self.engine))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("broken", res.stderr)


def discover(*devices):
    lines = ["BloodEngine Hardware Discovery", "==============================",
             "[1] Metal Engine:          unavailable on this host",
             "[2] CUDA Spark (GB10):     unavailable on this host",
             "[3] CUDA Blackwell:        unavailable on this host"]
    if not devices:
        lines.append("[4] Vulkan:                unavailable on this host")
    for i, (name, kind) in enumerate(devices):
        lines.append(f"[4] Vulkan [dev{i}]:         FOUND  | {name} ({kind}, Vulkan 1.4, mem=66.6 GiB)")
    lines.append("[5] Hexagon NPU:           unavailable on this host")
    return "\n".join(lines)


RADEON = ("AMD Radeon 8060S Graphics (RADV STRIX_HALO)", "integrated GPU")
LLVMPIPE = ("llvmpipe (LLVM 19.1.1, 256 bits)", "software driver, runs on the CPU")


class Discovery(unittest.TestCase):
    """Run main() on a pretended machine."""

    def probe(self, found, tools=None, system="Linux", machine="x86_64"):
        tools = tools or {}
        calls = []

        def run_cmd(cmd, timeout=20):
            calls.append(cmd)
            if cmd[1:] == ["discover"]:
                return 0, found
            return (0, tools[cmd[0]]) if cmd[0] in tools else (127, "")

        out = io.StringIO()
        env = {k: v for k, v in os.environ.items() if k != "ANDROID_ROOT"}
        with mock.patch.object(c, "run_cmd", run_cmd), \
                mock.patch.object(c, "find_binary", lambda root, explicit: Path("/opt/bloodengine")), \
                mock.patch.object(c.shutil, "which", lambda tool: f"/usr/bin/{tool}" if tool in tools else None), \
                mock.patch.object(c.platform, "system", lambda: system), \
                mock.patch.object(c.platform, "machine", lambda: machine), \
                mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(sys, "argv", ["contribute.py", "--json"]), \
                contextlib.redirect_stdout(out):
            self.assertEqual(c.main(), 0)
        self.assertEqual(sum(cmd[1:] == ["discover"] for cmd in calls), 1)
        return json.loads(out.getvalue())["machine"]

    def test_discover_finds_the_gpu_without_vulkaninfo(self):
        info = self.probe(discover(RADEON))
        self.assertEqual(info["vulkan_devices"], [RADEON[0]])
        self.assertEqual((info["hardware_class"], info["recommended_backend"]), ("amd-vulkan", "vulkan"))

    def test_software_devices_are_skipped(self):
        info = self.probe(discover(LLVMPIPE, RADEON))
        self.assertEqual(info["vulkan_devices"], [RADEON[0]])
        for device in (LLVMPIPE, ("AMD-like renderer", "software driver, runs on the CPU"),
                       ("SwiftShader Device (Subzero)", "other device")):
            info = self.probe(discover(device))
            self.assertEqual(info["vulkan_devices"], [])
            self.assertEqual((info["hardware_class"], info["recommended_backend"]), ("no-gpu", "cpu"))

    def test_no_device_stays_no_gpu(self):
        self.assertEqual(self.probe(discover())["hardware_class"], "no-gpu")

    def test_vulkaninfo_is_still_preferred(self):
        info = self.probe(discover(RADEON), {"vulkaninfo": "deviceName = Intel(R) Arc(tm) B580 Graphics (BMG G21)"})
        self.assertEqual(info["vulkan_devices"], ["Intel(R) Arc(tm) B580 Graphics (BMG G21)"])
        self.assertEqual(info["hardware_class"], "intel-vulkan")

    def test_nvidia_and_apple_are_unchanged(self):
        info = self.probe(discover(RADEON), {"nvidia-smi": "NVIDIA GeForce RTX 4090, 24564 MiB, 580.95.05"})
        self.assertEqual(info["vulkan_devices"], [])
        self.assertEqual(info["hardware_class"], "older-nvidia-vulkan")
        info = self.probe(discover(RADEON), {"sysctl": "Apple M4 Max"}, "Darwin", "arm64")
        self.assertEqual(info["vulkan_devices"], [])
        self.assertEqual(info["hardware_class"], "apple-m4")


if __name__ == "__main__":
    unittest.main()
