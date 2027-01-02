#!/usr/bin/env python3
"""Host-only tests for scripts/contribute.py. No model or GPU."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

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


if __name__ == "__main__":
    unittest.main()
