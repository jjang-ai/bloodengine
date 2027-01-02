"""GGUF multi-file / sidecar metadata merge on the Metal loader: verifies that a
sibling mmproj or PLE GGUF sidecar (fi > 0) cannot overwrite primary model
string/float/int keys (such as general.architecture) while still contributing
its own keys and honoring its own per-file general.alignment. Runs on any
machine by compiling the loader's own C++ code directly."""
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
source = (ROOT / "native/metal/metal_engine.mm").read_text()

skip_fn = source[
    source.index("static bool mtl_gguf_skip_val("):
    source.index("\nstruct MetalHcBlock {")
]
kv_loop = source[
    source.index("            std::unordered_map<std::string, std::string> gstr;"):
    source.index("                struct RT { std::string name;")
]

PROGRAM = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

SKIP_FN

int main(int argc, char** argv) {
    std::vector<std::string> gguf_files;
    for (int i = 1; i < argc; ++i) gguf_files.emplace_back(argv[i]);
    std::vector<uint64_t> aligns;
KV_LOOP
        aligns.push_back(align);
        fclose(f);
    }
    int wrong = 0;
    auto check = [&](bool ok, const char* msg) {
        if (!ok) { fprintf(stderr, "FAIL: %s\n", msg); ++wrong; }
    };
    check(gstr["general.architecture"] == "qwen4exp", "primary general.architecture overwritten by sidecar");
    check(gstr["clip.projector_type"] == "mlp", "sidecar-only string key missing");
    check(std::fabs(gf64["qwen4exp.rope.freq_base"] - 1000000.0) < 1e-3, "primary float key overwritten by sidecar");
    check(std::fabs(gf64["clip.vision.image_mean"] - 0.5) < 1e-6, "sidecar-only float key missing");
    check(gu64["qwen4exp.block_count"] == 40ULL, "primary uint key overwritten by sidecar");
    check(gu64["clip.vision.block_count"] == 24ULL, "sidecar-only uint key missing");
    check(aligns.size() == 2 && aligns[0] == 32ULL && aligns[1] == 64ULL, "per-file general.alignment not honored");
    printf("%d wrong\n", wrong);
    return wrong ? 1 : 0;
}
""".replace("SKIP_FN", skip_fn).replace("KV_LOOP", kv_loop)


def write_gguf(path: Path, kvs: list) -> None:
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, len(kvs))
    for key, vt, val in kvs:
        kb = key.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vt)
        if vt == 4:
            buf += struct.pack("<I", val)
        elif vt == 6:
            buf += struct.pack("<f", val)
        elif vt == 8:
            vb = val.encode("utf-8")
            buf += struct.pack("<Q", len(vb)) + vb
        else:
            raise ValueError(f"unsupported vt={vt}")
    path.write_bytes(buf)


def main() -> int:
    with TemporaryDirectory() as td:
        tmp = Path(td)
        cpp = tmp / "test.cpp"
        exe = tmp / "test"
        cpp.write_text(PROGRAM)
        subprocess.run(["c++", "-O2", "-std=c++17", str(cpp), "-o", str(exe)], check=True)

        primary = tmp / "Qwen4-35B-A3B-IQ4_NL.gguf"
        mmproj = tmp / "mmproj-Qwen4-35B-A3B-f16.gguf"
        write_gguf(primary, [
            ("general.architecture", 8, "qwen4exp"),
            ("general.alignment", 4, 32),
            ("qwen4exp.block_count", 4, 40),
            ("qwen4exp.rope.freq_base", 6, 1000000.0),
        ])
        write_gguf(mmproj, [
            ("general.architecture", 8, "clip"),
            ("general.alignment", 4, 64),
            ("clip.projector_type", 8, "mlp"),
            ("clip.vision.block_count", 4, 24),
            ("clip.vision.image_mean", 6, 0.5),
            ("qwen4exp.block_count", 4, 24),
            ("qwen4exp.rope.freq_base", 6, 999.0),
        ])
        r = subprocess.run([str(exe), str(primary), str(mmproj)], text=True)
        return r.returncode


if __name__ == "__main__":
    sys.exit(main())
