#!/usr/bin/env python3
"""Tests for scripts/run_host_tests.py with small stand-in tests. No compiler, CUDA headers or GPU."""
import contextlib
import io
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_host_tests as t  # noqa: E402

HAVE_ALL = dict.fromkeys([*t.COMPILERS, "CUDA headers", "liburing.h", "GPU for nvcc"], "found")


class Needs(unittest.TestCase):
    def test_headers_come_with_the_loader(self):
        self.assertEqual(t.needs("from host_loader import dense\n"), ["CUDA headers"])

    def test_a_compiler_that_is_called(self):
        self.assertEqual(t.needs('subprocess.run(["g++", "a.cpp"])'), ["g++"])

    def test_a_compiler_with_a_second_choice_is_no_need(self):
        self.assertEqual(t.needs('cxx = shutil.which("clang++") or shutil.which("g++")'), [])


class Judge(unittest.TestCase):
    def test_exit_code(self):
        self.assertEqual(t.judge(0, "all good\n"), ("passed", ""))
        self.assertEqual(t.judge(1, "skipped: x\n"), ("failed", "exit code 1"))
        self.assertEqual(t.judge(-11, "")[0], "failed")

    def test_only_a_skip_is_not_a_pass(self):
        self.assertEqual(t.judge(0, "skipped: liburing is not installed\n")[0], "not run")

    def test_a_skipped_part_is_shown(self):
        for line in ("[SKIP] Test 4: No nvcc", "x_test: [3/3] SKIP LIVE CUDA GPU TEST", "OK (skipped=1)", "CUDA_SKIP_NO_GPU"):
            state, reason = t.judge(0, "part 1 PASS\n" + line + "\n")
            self.assertEqual(state, "passed")
            self.assertIn(line, reason)

    def test_a_check_named_skip_is_no_skip(self):
        for line in ("thinking-strip and media skip: PASS", "Spark: skipping optional draft, no memory"):
            self.assertEqual(t.judge(0, line + "\n"), ("passed", ""))


class Headers(unittest.TestCase):
    def test_cuda_home_decides(self):
        with tempfile.TemporaryDirectory() as tmp:
            include = Path(tmp) / "include"
            include.mkdir()
            with mock.patch.dict(os.environ, {"CUDA_HOME": tmp}):
                self.assertIsNone(t.find_cuda_include())
                for name in t.CUDA_HEADERS:
                    (include / name).touch()
                self.assertEqual(t.find_cuda_include(), include)


class Run(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.write("host_loader", "raise SystemExit(1)")
        self.write("spark_good", "print('fine')")

    def write(self, name, text):
        (self.folder / f"{name}.py").write_text(text + "\n")

    def run_main(self, *args, have=HAVE_ALL):
        out = io.StringIO()
        with mock.patch.object(t, "TESTS", self.folder), mock.patch.object(t, "look_around", lambda: have), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = t.main(list(args))
        return code, out.getvalue()

    def test_pass_and_helpers_left_out(self):
        code, out = self.run_main()
        self.assertEqual(code, 0)
        self.assertIn("1 passed, 0 failed, 0 not run", out)

    def test_a_failure_shows_its_output(self):
        self.write("spark_bad", "print('the reason'); raise SystemExit(4)")
        code, out = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("the reason", out)
        self.assertIn("spark_bad: exit code 4", out)

    def test_missing_headers_are_not_a_pass(self):
        self.write("spark_needs", "import host_loader")
        have = dict(HAVE_ALL, **{"CUDA headers": None})
        code, out = self.run_main(have=have)
        self.assertEqual(code, 0)
        self.assertIn("missing CUDA headers", out)
        self.assertIn("1 passed, 0 failed, 1 not run", out)
        self.assertEqual(self.run_main("--strict", have=have)[0], 1)
        self.assertEqual(self.run_main("spark_needs", have=have)[0], 3)

    def test_nvcc_without_a_gpu(self):
        name = min(t.GPU_WITH_NVCC)
        self.write(name, "raise SystemExit(1)")
        code, out = self.run_main(have=dict(HAVE_ALL, **{"GPU for nvcc": None}))
        self.assertEqual(code, 0)
        self.assertIn("1 passed, 0 failed, 1 not run", out)
        self.assertEqual(self.run_main()[0], 1)

    def test_time_limit_also_ends_what_the_test_started(self):
        mark = self.folder / "mark"
        child = f"import time, pathlib; time.sleep(3); pathlib.Path({str(mark)!r}).touch()"
        self.write("spark_slow", f"import subprocess, sys\nsubprocess.run([sys.executable, '-c', {child!r}])")
        code, out = self.run_main("spark_slow", "--timeout", "1")
        self.assertEqual(code, 1)
        self.assertIn("no end after 1 s", out)
        time.sleep(3)
        self.assertFalse(mark.exists())

    def test_names_and_patterns(self):
        self.write("spark_bad", "raise SystemExit(1)")
        self.assertEqual(self.run_main("spark_g*")[0], 0)
        self.assertEqual(self.run_main("native/cuda/tests/spark_good.py")[0], 0)
        code, out = self.run_main("spark_good", "nothing_like_it")
        self.assertEqual(code, 2)
        self.assertIn("nothing_like_it", out)

    def test_list_runs_nothing(self):
        self.write("spark_bad", "import host_loader\nraise SystemExit(1)")
        code, out = self.run_main("--list")
        self.assertEqual(code, 0)
        self.assertIn("spark_bad: CUDA headers", out)


class RealTests(unittest.TestCase):
    def test_every_name_in_the_script_exists(self):
        for name in [*t.HELPERS, *t.MANUAL, *t.ARGS, *t.GPU_WITH_NVCC]:
            self.assertTrue((t.TESTS / f"{name}.py").is_file(), name)


if __name__ == "__main__":
    unittest.main()
