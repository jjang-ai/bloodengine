"""Run python3 spark_diffusion_cli_test.py to check be_diffusion_cli model-dir expansion,
pipeline detection, CSV token parsing, and PNG output (needs only g++)."""
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import zlib

SOURCE = (Path(__file__).resolve().parents[1] / "spark/spark_diffusion.cu").read_text(encoding="utf-8")


def function(name):
    start = SOURCE.index(f"static {name}(")
    return SOURCE[start:SOURCE.index("\n}\n", start) + 3]


MAIN = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>
@CODE@
int main() {
    namespace fs = std::filesystem;
    // 1. --model directory expansion respects explicit overrides and trims trailing slashes
    {
        std::string dit, te, vae;
        expand_spark_model_dir("/models/flux2/", dit, te, vae);
        assert(dit == "/models/flux2/transformer");
        assert(te  == "/models/flux2/text_encoder");
        assert(vae == "/models/flux2/vae");

        std::string dit2 = "/custom/dit", te2, vae2 = "/custom/vae";
        expand_spark_model_dir("/models/flux2", dit2, te2, vae2);
        assert(dit2 == "/custom/dit" && te2 == "/models/flux2/text_encoder" && vae2 == "/custom/vae");
    }

    // 2. Pipeline auto-detection from model_index.json / transformer/config.json / mode fallback
    {
        fs::create_directories("m_flux/transformer");
        FILE* f = std::fopen("m_flux/model_index.json", "wb");
        std::fputs("{\"_class_name\": \"Flux2KleinPipeline\"}", f);
        std::fclose(f);
        assert(detect_spark_diffusion_pipeline("m_flux/transformer", "txt2img") == "flux2");

        fs::create_directories("m_wan/transformer");
        f = std::fopen("m_wan/transformer/config.json", "wb");
        std::fputs("{\"_class_name\": \"WanTransformer3DModel\"}", f);
        std::fclose(f);
        assert(detect_spark_diffusion_pipeline("m_wan/transformer", "txt2img") == "wan");

        fs::create_directories("m_magi/transformer");
        f = std::fopen("m_magi/model_index.json", "wb");
        std::fputs("{\"_class_name\": \"Magi2Pipeline\"}", f);
        std::fclose(f);
        assert(detect_spark_diffusion_pipeline("m_magi/transformer", "txt2vid") == "magi2");

        assert(detect_spark_diffusion_pipeline("missing/transformer", "txt2vid") == "wan");
        assert(detect_spark_diffusion_pipeline("missing/transformer", "txt2img") == "flux2");
    }

    // 3. CSV token parsing
    {
        auto ids = parse_csv_ids("151644,872,198,42,151645");
        assert(ids.size() == 5u && ids[0] == 151644 && ids[3] == 42 && ids[4] == 151645);
        assert(parse_csv_ids("").empty());
    }

    // 4. PNG extension matching and RFC 1950 PNG writer (odd 37x29 image with edge values)
    {
        assert(ends_with_png("out.png") && ends_with_png("OUT.PNG") && !ends_with_png("out.ppm"));
        const uint32_t H = 29u, W = 37u;
        std::vector<float> rgb(size_t(H) * W * 3u, 0.0f);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                float* p = rgb.data() + (size_t(y) * W + x) * 3u;
                p[0] = float(x) / float(W - 1u);
                p[1] = float(y) / float(H - 1u);
                p[2] = ((x + y) & 1u) ? 1.5f : -0.5f;
            }
        }
        rgb[0] = NAN;
        assert(write_rgb_png("test_out.png", rgb, H, W));
    }
    return 0;
}
"""

# Verify unified CLI flags are present in spark_diffusion.cu
for flag in (
    '"--model"', '"--arch"', '"--selftest"', '"--guidance"', '"--cfg"',
    '"--fps"', '"--tokens-2"', '"--neg-ids"', '"--neg-tokens"',
    '"--prompt"', '"--negative-prompt"', '"--format"',
):
    assert flag in SOURCE, f"missing CLI flag {flag} in spark_diffusion.cu"

code = (
    function("bool ends_with_png")
    + function("bool write_rgb_png")
    + function("std::vector<int32_t> parse_csv_ids")
    + function("void expand_spark_model_dir")
    + function("std::string detect_spark_diffusion_pipeline")
)

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    (tmp / "main.cpp").write_text(MAIN.replace("@CODE@", code), encoding="utf-8")
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined",
                    tmp / "main.cpp", "-o", tmp / "main"], check=True)
    subprocess.run([tmp / "main"], cwd=tmp, check=True)

    # Independently parse and CRC/zlib-verify the PNG written by C++
    raw = (tmp / "test_out.png").read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    ihdr = None
    idat = bytearray()
    saw_iend = False
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos:pos + 4])[0]
        ctype = raw[pos + 4:pos + 8]
        data = raw[pos + 8:pos + 8 + length]
        crc = struct.unpack(">I", raw[pos + 8 + length:pos + 12 + length])[0]
        assert (zlib.crc32(ctype + data) & 0xFFFFFFFF) == crc, f"CRC mismatch in {ctype}"
        if ctype == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", data)
        elif ctype == b"IDAT":
            idat.extend(data)
        elif ctype == b"IEND":
            saw_iend = True
        pos += 12 + length
    assert saw_iend and ihdr == (37, 29, 8, 2, 0, 0, 0), ihdr
    pixels = zlib.decompress(bytes(idat))
    row_bytes = 1 + 37 * 3
    assert len(pixels) == 29 * row_bytes
    assert pixels[0] == 0 and pixels[1] == 0  # NaN clamped to 0
    assert pixels[3] == 0  # -0.5 clamped to 0
    assert pixels[4 + 2] == 255  # 1.5 clamped to 255
print("spark diffusion CLI parity and PNG output: ok")
