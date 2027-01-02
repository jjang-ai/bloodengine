#!/usr/bin/env bash
# build_metal_ios_lib.sh — Build the native Metal engine as an iOS arm64 static library.
#
# Usage:
#   ./scripts/build_metal_ios_lib.sh [--out native/metal/build/libbloodengine_metal_ios.a]
#
# Produces a static library from native/metal/metal_engine.mm that exposes the
# C ABI v2 (be_engine_v2_*). Requires Xcode with the iPhoneOS SDK.
# Build with -O2: at -O0 the engine worker thread overflows the 512 KB default
# iOS secondary-thread stack ("Thread stack size exceeded", SIGBUS).
#
# Licensed under the MIT License.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_PATH="${REPO_ROOT}/native/metal/build/libbloodengine_metal_ios.a"
TARGET="arm64-apple-ios17.4"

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
        -h|--help)
            cat <<'EOF'
Usage: build_metal_ios_lib.sh [--out <path>]

Builds the native Metal C ABI v2 static library for iOS arm64
(arm64-apple-ios17.4) from native/metal/metal_engine.mm.
Run `xcrun --sdk iphoneos --show-sdk-path` first if Xcode is not selected.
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
    echo "error: build_metal_ios_lib.sh requires macOS with Xcode (iPhoneOS SDK)." >&2
    exit 1
fi

if ! SDK="$(xcrun --sdk iphoneos --show-sdk-path)" || [[ ! -d "${SDK}" ]]; then
    echo "error: iPhoneOS SDK not found (select Xcode with xcode-select)." >&2
    exit 1
fi

mkdir -p "$(dirname "${OUT_PATH}")"
TMP_BUILD_DIR="$(mktemp -d -t be_metal_ios)"
trap 'rm -rf -- "${TMP_BUILD_DIR}"' EXIT
OBJ="${TMP_BUILD_DIR}/metal_engine_ios.o"

echo "[be-metal-ios] Compiling ${TARGET}..."
xcrun --sdk iphoneos clang++ -std=c++17 -O2 -fobjc-arc -DBLOODENGINE_METAL_LIB \
    -target "${TARGET}" -isysroot "${SDK}" \
    -c "${REPO_ROOT}/native/metal/metal_engine.mm" -o "${OBJ}"

libtool -static -o "${OUT_PATH}" "${OBJ}"
echo "[be-metal-ios] Built ${OUT_PATH} ($(du -h "${OUT_PATH}" | awk '{print $1}'))"
