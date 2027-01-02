#!/usr/bin/env bash
# build_metal_lib.sh — Build libbloodengine_metal.dylib (and optional AOT .metallib bundles) on macOS.
#
# Usage:
#   ./scripts/build_metal_lib.sh [--out native/metal/build/libbloodengine_metal.dylib] [--with-aot]
#
# Licensed under the MIT License.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_PATH="${REPO_ROOT}/native/metal/build/libbloodengine_metal.dylib"
WITH_AOT=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out)
            [[ $# -ge 2 ]] || { echo "error: --out requires a value" >&2; exit 2; }
            OUT_PATH="$2"
            shift 2
            ;;
        --out=*)
            OUT_PATH="${1#*=}"
            shift
            ;;
        --with-aot)
            WITH_AOT=1
            shift
            ;;
        -h|--help)
            cat <<'EOF'
Usage: build_metal_lib.sh [--out <path>] [--with-aot]

Builds the native Apple Silicon Metal C ABI v2 shared library (libbloodengine_metal.dylib).
Pass --with-aot to also precompile dual-target AOT .metallib shader bundles via build_metal_aot.sh.
EOF
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "error: build_metal_lib.sh requires macOS (Apple Silicon)." >&2
    exit 1
fi

mkdir -p "$(dirname "${OUT_PATH}")"

echo "[be-metal-lib] Compiling ${OUT_PATH}..."
clang++ -std=c++17 -O3 -fobjc-arc -DBLOODENGINE_METAL_LIB -dynamiclib \
    -framework Metal -framework Foundation -framework Accelerate \
    "${REPO_ROOT}/native/metal/metal_engine.mm" \
    -o "${OUT_PATH}"

echo "[be-metal-lib] Built ${OUT_PATH} ($(du -h "${OUT_PATH}" | awk '{print $1}'))"

if [[ "${WITH_AOT}" -eq 1 ]]; then
    AOT_DIR="$(dirname "${OUT_PATH}")/metallib"
    echo "[be-metal-lib] Building AOT .metallib bundles into ${AOT_DIR}..."
    bash "${SCRIPT_DIR}/build_metal_aot.sh" --out-dir "${AOT_DIR}" --no-per-target --allow-no-nax
fi
