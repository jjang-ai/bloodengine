#!/usr/bin/env python3
"""Which library `selftest` loads, checked on Linux with small stand-in libraries. No GPU or CUDA needed.

  python3 native/cuda/tests/spark_library_lookup.py
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

BRIDGE = Path(__file__).resolve().parents[3] / "pkg/cuda_spark/native/spark_bridge.c"
CC = os.environ.get("CC") or shutil.which("clang") or "cc"
NAME = "libbloodengine_cuda_spark.so"
# Fixed places the bridge also looks in. A library there would answer instead of "not found".
INSTALLED = [p for p in ("/tmp/be_gate_build/" + NAME, "/usr/local/lib/" + NAME) if os.path.exists(p)]

# Asks twice, so a message that is printed on every call shows up twice.
MAIN = """
#include <stdio.h>
#include "spark_bridge.h"
int main(void) {
    be_kernel_probe_t p = {0};
    be_spark_verify_op(0, &p);
    printf("%d\\n", be_spark_verify_op(0, &p));
    return 0;
}
"""
LIBRARY = "int be_cuda_spark_verify_op(unsigned op, void *probe) { (void)op; (void)probe; return %d; }\n"
ENGINE_LOAD = "int be_engine_load(void) { return 0; }\n"
SPARK, OTHER_SPARK, NOT_SPARK, UNAVAILABLE = 41, 42, 43, -1


class LibraryLookup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.root = Path(cls.folder.name)
        (cls.root / "empty").mkdir()
        (cls.root / "main.c").write_text(MAIN)
        cls.cc("-std=c11", "-Wall", "-Wextra", "-Werror", "-I", BRIDGE.parent, cls.root / "main.c", BRIDGE,
               "-o", cls.root / "main", "-ldl", "-lm", "-lpthread")
        cls.spark = cls.library("spark", LIBRARY % SPARK + ENGINE_LOAD)
        cls.other_spark = cls.library("other_spark", LIBRARY % OTHER_SPARK + ENGINE_LOAD)
        cls.not_spark = cls.library("not_spark", LIBRARY % NOT_SPARK)

    @classmethod
    def cc(cls, *args):
        subprocess.run([CC, *map(str, args)], check=True)

    @classmethod
    def library(cls, name, source):
        (cls.root / (name + ".c")).write_text(source)
        cls.cc("-shared", "-fPIC", cls.root / (name + ".c"), "-o", cls.root / (name + ".so"))
        return str(cls.root / (name + ".so"))

    def lookup(self, **variables):
        empty = str(self.root / "empty")
        done = subprocess.run([str(self.root / "main")], env={"HOME": empty, **variables}, cwd=empty,
                              capture_output=True, text=True, check=True)
        return int(done.stdout), done.stderr

    def assert_not_found(self, **variables):
        if INSTALLED:
            self.skipTest("a real library is installed: " + INSTALLED[0])
        result, message = self.lookup(**variables)
        self.assertEqual(result, UNAVAILABLE)
        self.assertEqual(len(message.splitlines()), 1, message)
        self.assertIn("BLOODENGINE_SPARK_SO", message)
        self.assertIn("BLOODENGINE_ENGINE_LIB", message)

    def test_engine_lib_is_used(self):
        self.assertEqual(self.lookup(BLOODENGINE_ENGINE_LIB=self.spark), (SPARK, ""))

    def test_spark_so_comes_first(self):
        self.assertEqual(self.lookup(BLOODENGINE_SPARK_SO=self.other_spark, BLOODENGINE_ENGINE_LIB=self.spark),
                         (OTHER_SPARK, ""))

    def test_broken_spark_so_falls_back_to_engine_lib(self):
        self.assertEqual(self.lookup(BLOODENGINE_SPARK_SO="/nope.so", BLOODENGINE_ENGINE_LIB=self.spark), (SPARK, ""))

    def test_engine_lib_without_be_engine_load_is_not_kept(self):
        self.assert_not_found(BLOODENGINE_ENGINE_LIB=self.not_spark)

    def test_nothing_found_is_said_once(self):
        self.assert_not_found()


if __name__ == "__main__":
    unittest.main()
