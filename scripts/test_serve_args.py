#!/usr/bin/env python3
"""Host-only regressions for --serve-args parsing. No server is started."""
import os
import shlex
import signal
import sys
import tempfile
import unittest
from unittest import mock

import benchmark
import server_test


class Captured(Exception):
    pass


class PlatformOS:
    def __init__(self, name):
        self.name = name

    def __getattr__(self, attr):
        return getattr(os, attr)


WINDOWS_BACKSLASHES = (
    r"--engine-lib D:\BloodEngine\repo\native\vulkan\build\bloodengine_vulkan.dll --max-batch 1",
    ["--engine-lib", r"D:\BloodEngine\repo\native\vulkan\build\bloodengine_vulkan.dll",
     "--max-batch", "1"],
)
WINDOWS_QUOTED = (
    r'--engine-lib "D:\Some Folder\bloodengine_vulkan.dll"',
    ["--engine-lib", r"D:\Some Folder\bloodengine_vulkan.dll"],
)


def server_args(module, text, platform=None):
    """Return the server arguments that the script builds, without starting it."""
    captured = []

    def capture(*args, **kwargs):
        if module is benchmark:
            # engine serve --model M --port P --max-context C --max-batch 1
            captured.append(args[0][10:])
        else:
            captured.append(args[2])
        raise Captured()

    with tempfile.TemporaryDirectory() as temp:
        logs = []
        original_tempfile = tempfile.NamedTemporaryFile

        def track_tempfile(*args, **kwargs):
            kwargs["dir"] = temp
            f = original_tempfile(*args, **kwargs)
            logs.append(f.name)
            return f

        argv = [module.__file__, "--model", temp, "--engine", sys.executable,
                "--serve-args=" + text]
        with mock.patch.object(module, "os", PlatformOS(platform or os.name)), \
                mock.patch.object(module, "Server", side_effect=capture), \
                mock.patch.object(signal, "signal"), \
                mock.patch.object(tempfile, "NamedTemporaryFile", side_effect=track_tempfile), \
                mock.patch.object(sys, "argv", argv):
            try:
                module.main()
            except Captured:
                pass
        for name in logs:
            if os.path.exists(name):
                os.remove(name)
    if not captured:
        raise AssertionError("%s did not build a server command" % module.__name__)
    return captured[0]


class ServeArgsTest(unittest.TestCase):
    def check(self, case, platform):
        text, expected = case
        for module in (benchmark, server_test):
            with self.subTest(script=module.__name__, args=text):
                self.assertEqual(server_args(module, text, platform), expected)

    def test_windows_backslashes(self):
        self.check(WINDOWS_BACKSLASHES, "nt")

    def test_windows_quoted_path_with_space(self):
        self.check(WINDOWS_QUOTED, "nt")

    def test_windows_single_quotes(self):
        self.check((r"--engine-lib 'D:\Some Folder\bloodengine_vulkan.dll' --empty ''",
                    ["--engine-lib", r"D:\Some Folder\bloodengine_vulkan.dll", "--empty", ""]), "nt")

    def test_posix_unchanged(self):
        text = r'--engine-lib "/tmp/some folder/lib.so" --x a\ b ""'
        self.check((text, shlex.split(text)), "posix")


if __name__ == "__main__":
    unittest.main()
