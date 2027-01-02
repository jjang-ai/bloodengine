"""install.sh against a stand-in for the network: what it can't verify or look up, it must not install."""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

INSTALL_SH = Path(__file__).resolve().parents[2] / "scripts" / "install.sh"
TAG = "v9.9.9-beta.1"

# Serves files from $FAKE_NET by the last part of the URL; the release list is the file `releases`.
FAKE_CURL = """#!/bin/sh
out=-; head=0; url=
while [ $# -gt 0 ]; do
    case "$1" in
        -o) out="$2"; shift ;;
        -H) shift ;;
        -*I*) head=1 ;;
        -*) ;;
        *) url="$1" ;;
    esac
    shift
done
f="$FAKE_NET/${url##*/}"
case "$url" in *api.github.com*) f="$FAKE_NET/releases" ;; esac
[ -f "$f" ] || exit 22
[ "$head" = 1 ] && exit 0
if [ "$out" = - ]; then cat "$f"; else cp "$f" "$out"; fi
"""


@unittest.skipIf(os.name == "nt" or shutil.which("sh") is None, "needs a POSIX sh")
class InstallChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        root = Path(self.dir.name)
        self.net, self.home, tools = root / "net", root / "home", root / "tools"
        self.net.mkdir()
        tools.mkdir()
        self.program(tools / "curl", FAKE_CURL)
        self.program(tools / "uname", '#!/bin/sh\n[ "$1" = -m ] && echo x86_64 || echo Linux\n')
        for name in ("git", "blood", "cmake"):
            self.program(tools / name, "#!/bin/sh\necho 'started a source build' >&2\nexit 99\n")
        self.env = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}", "FAKE_NET": str(self.net)}
        self.env.pop("BLOODENGINE_VERSION", None)

        self.archive = f"bloodengine-{TAG}-linux-x86_64-vulkan.tar.gz"
        body = b"#!/bin/sh\necho discovered\n"
        with tarfile.open(self.net / self.archive, "w:gz") as tar:
            info = tarfile.TarInfo("bloodengine/bloodengine")
            info.size, info.mode = len(body), 0o755
            tar.addfile(info, io.BytesIO(body))
        self.digest = hashlib.sha256((self.net / self.archive).read_bytes()).hexdigest()
        self.sums(f"{self.digest}  {self.archive}\n")
        (self.net / "releases").write_text(f'[{{"tag_name": "{TAG}"}}]')

    def program(self, path: Path, text: str) -> None:
        path.write_text(text)
        path.chmod(0o755)

    def sums(self, text: str) -> None:
        (self.net / "SHA256SUMS.txt").write_text(text)

    def install(self, *args: str) -> subprocess.CompletedProcess[str]:
        cmd = ["sh", str(INSTALL_SH), "--backend", "vulkan", "--prefix", str(self.home), *args]
        return subprocess.run(cmd, env=self.env, capture_output=True, text=True, timeout=60, check=False)

    def refused(self, reason: str, *args: str) -> None:
        done = self.install(*args)
        self.assertNotEqual(done.returncode, 0, done.stdout)
        self.assertIn(reason, done.stderr)
        self.assertNotIn("source build", done.stderr)
        self.assertFalse((self.home / "bin" / "bloodengine").exists())

    def test_a_verified_archive_is_installed(self) -> None:
        done = self.install()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("SHA-256 verified.", done.stdout)
        self.assertTrue((self.home / "bin" / "bloodengine").exists())

    def test_no_checksum_file(self) -> None:
        (self.net / "SHA256SUMS.txt").unlink()
        self.refused("can't be verified")

    def test_checksum_file_without_this_archive(self) -> None:
        self.sums(f"{self.digest}  another.tar.gz\n")
        self.refused("has no entry")

    def test_wrong_checksum(self) -> None:
        self.sums(f"{'0' * 64}  {self.archive}\n")
        self.refused("SHA-256 mismatch")

    def test_no_release_list(self) -> None:
        for text in (None, '{"message": "API rate limit exceeded"}'):
            with self.subTest(text=text):
                if text is None:
                    (self.net / "releases").unlink()
                else:
                    (self.net / "releases").write_text(text)
                self.refused("--version")

    def test_a_named_version_needs_no_release_list(self) -> None:
        (self.net / "releases").unlink()
        done = self.install("--version", TAG)
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
