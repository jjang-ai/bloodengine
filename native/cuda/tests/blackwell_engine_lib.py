"""CPU test: `--engine-lib` finds the engine from either CUDA library, whatever the build folder is called."""
import ctypes
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
# Same rule for the backend kind as be_engine_v2_create_configured in spark_engine_abi_v2.cpp.
ENGINE = """
#include "bloodengine_engine_abi.h"
uint32_t be_engine_v2_abi_version(void) { return BLOODENGINE_ABI_V2; }
int32_t be_engine_v2_create_configured(uint32_t kind, const be_runtime_config_v2_t *cfg, be_engine_v2_t **out) {
    (void)cfg;
    if (kind != BE_BACKEND_CUDA_SPARK) return BE_ERR_INVALID_ARG;
    *out = (be_engine_v2_t *)8;
    return BE_OK;
}
void be_engine_v2_destroy(be_engine_v2_t *e) { (void)e; }
"""
KERNELS = "int be_bw_probe_device(void) { return 0; }\n"
DRIVER = """
#include "metal_bridge.h"
int try_path(const char *path) {
    int32_t rc = be_metal_v2_load(path);
    if (rc != BE_OK) return rc;
    be_runtime_config_v2_t cfg = {0};
    cfg.abi_version = BLOODENGINE_ABI_V2;
    uint64_t h = be_metal_v2_create(&cfg, "/model", "", "", "", "");
    be_metal_v2_destroy(h);
    return h != 0u;
}
"""
INC = [f"-I{ROOT / d}" for d in ("pkg/metal/native", "native/include", "native/common")]
SPARK, BLACKWELL = "libbloodengine_cuda_spark.so", "libbloodengine_cuda_blackwell.so"


def main():
    # The engine the test stands in for really has this rule; if it goes, this test needs a new look.
    abi = (ROOT / "native/cuda/spark/spark_engine_abi_v2.cpp").read_text()
    assert "backend_kind != static_cast<uint32_t>(BE_BACKEND_CUDA_SPARK)" in abi

    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def build(out, text, *extra):
            src = tmp / "src.c"
            src.write_text(text)
            out.parent.mkdir(exist_ok=True)
            subprocess.run(["cc", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", *INC, str(src), *extra, "-o", str(out)], check=True)

        build(tmp / "driver.so", DRIVER, str(ROOT / "pkg/metal/native/metal_stub.c"), "-ldl", "-lpthread", "-lm")
        for folder in ("build", "build-blackwell"):
            build(tmp / folder / SPARK, ENGINE)
            build(tmp / folder / BLACKWELL, KERNELS)
        build(tmp / "kernels-only" / BLACKWELL, KERNELS)

        try_path = ctypes.CDLL(str(tmp / "driver.so")).try_path
        assert try_path(str(tmp / "kernels-only" / BLACKWELL).encode()) < 0, "kernels alone are no engine"
        for folder in ("build", "build-blackwell"):
            for name in (SPARK, BLACKWELL, BLACKWELL):
                got = try_path(str(tmp / folder / name).encode())
                assert got == 1, f"{folder}/{name}: {got}"
    print("PASS")


if __name__ == "__main__":
    main()
