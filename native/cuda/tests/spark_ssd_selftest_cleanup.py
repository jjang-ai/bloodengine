"""The SSD eviction selftest removes its whole temporary folder and leaves its neighbours alone (#375)."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

native = Path(__file__).resolve().parents[2]
backend = (native / "cuda/spark/spark_backend.cu").read_text()
start = backend.index("static int32_t verify_op_ssd_evict_dio(")
selftest = backend[start:backend.index("\n}", start) + 2]
# Keep the folder inside the test's own directory.
assert '"/tmp/be_spark_ssd_ev_%d"' in selftest
selftest = selftest.replace('"/tmp/be_spark_ssd_ev_%d"', '"./be_spark_ssd_ev_%d"')

SOURCE = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "bloodengine_abi.h"
#include "be_ssd_cache.h"
""" + selftest + r"""
int main(void) {
    be_kernel_probe_t p;
    memset(&p, 0, sizeof(p));
    return verify_op_ssd_evict_dio(&p) == BE_OK && p.status == BE_OK ? 0 : 1;
}
"""

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    (tmp / "selftest.cpp").write_text(SOURCE)
    subprocess.run(["c++", "-std=c++17", "-D_GNU_SOURCE",
                    f"-I{native / 'include'}", tmp / "selftest.cpp", "-pthread", "-o", tmp / "selftest"], check=True)
    work = tmp / "work"
    work.mkdir()
    # A folder of another run, which this run must not touch.
    other = work / "be_spark_ssd_ev_other"
    for name in ("blocks", ".evict.rm"):
        (other / name).mkdir(parents=True)
    (other / "manifest.bin").write_bytes(b"keep")

    for _ in range(3):
        subprocess.run([tmp / "selftest"], cwd=work, check=True, timeout=60)
        left = sorted(str(p.relative_to(work)) for p in work.rglob("*") if p != other and other not in p.parents)
        assert not left, f"left behind: {left}"
    assert sorted(p.name for p in other.iterdir()) == [".evict.rm", "blocks", "manifest.bin"]
print("ssd selftest: temporary folder removed")
