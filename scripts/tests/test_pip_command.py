"""The command pip installs: Windows launchers, pretended on any system, and what it says without a download."""
import contextlib
import io
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packaging" / "pypi"))
from bloodengine import cli


class WindowsLaunchers(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.launchers = [self.exe("a"), self.exe("b")]
        self.starts = []

    def exe(self, folder):
        path = self.root / folder / "bloodengine.exe"
        path.parent.mkdir()
        path.write_bytes(b"MZ\0\0")
        path.chmod(0o755)
        return path

    def call(self, command, env):
        """Stands in for subprocess.call: a launcher runs cli.main again, the engine ends with 7."""
        self.starts.append(Path(command[0]).parent.name)
        self.assertLess(len(self.starts), 10, "the launchers start each other without end")
        return self.launch(Path(command[0]), env) if Path(command[0]) in self.launchers else 7

    def launch(self, launcher, env, command="discover"):
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(sys, "argv", [str(launcher.with_suffix("")), command]):
            return cli.main()

    def run_from(self, launcher, *folders, command="discover"):
        env = {"BLOODENGINE_HOME": str(self.root / "none"), "USERPROFILE": str(self.root), "PATH": os.pathsep.join(str(self.root / f) for f in folders)}
        # cli's own os.name only: pathlib must keep the real one.
        fake_os = mock.Mock(wraps=os, environ=os.environ, pathsep=os.pathsep, path=os.path, X_OK=os.X_OK)
        fake_os.name = "nt"
        with mock.patch.object(cli, "os", fake_os), mock.patch.object(cli.platform, "system", lambda: "Windows"), \
                mock.patch.object(cli.subprocess, "call", self.call):
            return self.launch(launcher, env, command)

    def test_one_launcher_and_no_engine(self):
        self.assertEqual(self.run_from(self.launchers[0], "a"), 1)
        self.assertEqual(self.starts, [])

    def test_two_launchers_and_no_engine(self):
        self.assertEqual(self.run_from(self.launchers[0], "a", "b"), 1)
        self.assertEqual(self.starts, ["b"])

    def test_engine_behind_the_own_launcher(self):
        self.exe("engine")
        self.assertEqual(self.run_from(self.launchers[0], "a", "engine"), 7)
        self.assertEqual(self.starts, ["engine"])

    def test_engine_behind_two_launchers(self):
        self.exe("engine")
        self.assertEqual(self.run_from(self.launchers[0], "a", "b", "engine"), 7)
        self.assertEqual(self.starts, ["b", "engine"])

    def test_doctor_with_two_launchers(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.run_from(self.launchers[0], "a", "b", command="doctor"), 1)
        self.assertEqual(self.starts, ["b"])



@unittest.skipIf(os.name == "nt", "an empty PATH entry is a Linux and macOS form")
class EmptyPathEntry(unittest.TestCase):
    def test_engine_in_the_current_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp).resolve() / "bloodengine"
            engine.write_bytes(b"\x7fELF\0\0\0\0")
            engine.chmod(0o755)
            self.addCleanup(os.chdir, os.getcwd())
            os.chdir(tmp)
            for path, found in ((":/none", engine), ("/none:", engine), ("/none", None), ("", None)):
                env = {"BLOODENGINE_HOME": str(engine.parent / "none"), "HOME": tmp, "PATH": path}
                with self.subTest(path=path), mock.patch.dict(os.environ, env, clear=True), \
                        mock.patch.object(cli.platform, "system", lambda: "Linux"):
                    self.assertEqual(cli.find_binary(), found)

class InstallBackend(unittest.TestCase):
    def test_help_downloads_nothing(self):
        out = io.StringIO()
        with mock.patch.object(cli, "install_backend", side_effect=AssertionError), contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["install-backend", "--help"]), 0)
        self.assertIn("Usage: bloodengine install-backend", out.getvalue())

    def test_no_download_for_this_system(self):
        for system, command in (("Windows", "install.ps1 | iex"), ("Linux", "install.sh | sh -s -- --from-source")):
            missing = urllib.error.HTTPError("https://example.invalid", 404, "Not Found", None, None)
            with self.subTest(system), tempfile.TemporaryDirectory() as home, \
                    mock.patch.dict(os.environ, BLOODENGINE_HOME=home), \
                    mock.patch.object(cli.platform, "system", lambda: system), \
                    mock.patch.object(cli.urllib.request, "urlretrieve", side_effect=missing), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError) as caught:
                cli.install_backend("vulkan", "v1")
            self.assertIn(command, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
