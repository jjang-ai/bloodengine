#!/bin/sh
# BloodEngine Universal Installer (macOS Apple Silicon, Linux CUDA Spark/Blackwell, Linux Vulkan, WSL, Termux)
#
# Usage:
#   curl -fsSL https://bloodengine.ai/install.sh | sh
#   curl -fsSL https://bloodengine.ai/install.sh | sh -s -- --backend auto|metal|cuda-spark|cuda-blackwell|vulkan --from-source
#
# Environment overrides:
#   BLOODENGINE_VERSION=v0.1.0-beta.N   Pin a specific release tag (default: latest release)
#   BLOODENGINE_HOME=$HOME/.bloodengine Installation root (bin/, lib/, metallib/)
#   BLOODENGINE_BACKEND=auto            Force backend target
#
# Strictly POSIX /bin/sh (dash/ash/zsh/bash compatible).
# Licensed under the MIT License.

set -eu

REPO="${BLOODENGINE_REPO:-jjang-ai/bloodengine}"
INSTALL_HOME="${BLOODENGINE_HOME:-$HOME/.bloodengine}"
VERSION="${BLOODENGINE_VERSION:-latest}"
BACKEND="${BLOODENGINE_BACKEND:-auto}"
FROM_SOURCE=0
DRY_RUN=0

while [ $# -gt 0 ]; do
    case "$1" in
        --version) VERSION="$2"; shift 2 ;;
        --version=*) VERSION="${1#*=}"; shift ;;
        --backend) BACKEND="$2"; shift 2 ;;
        --backend=*) BACKEND="${1#*=}"; shift ;;
        --prefix|--home) INSTALL_HOME="$2"; shift 2 ;;
        --prefix=*|--home=*) INSTALL_HOME="${1#*=}"; shift ;;
        --from-source) FROM_SOURCE=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help)
            cat <<'EOF'
BloodEngine Installer

Options:
  --version <tag>     Install a specific release tag (default: latest)
  --backend <target>  auto | metal | cuda-spark | cuda-blackwell | vulkan
  --prefix <dir>      Install prefix (default: ~/.bloodengine)
  --from-source       Build from source instead of downloading release binaries
  --dry-run           Print detected platform and planned steps without modifying files
EOF
            exit 0
            ;;
        *) printf '[bloodengine] ERROR: Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done

say() { printf '[bloodengine] %s\n' "$*"; }
err() { printf '[bloodengine] ERROR: %s\n' "$*" >&2; }

http_get() {
    url="$1"
    out="$2"
    if command -v curl >/dev/null 2>&1; then
        if [ "$out" = "-" ]; then
            curl -fsSL "$url"
        else
            curl -fSL "$url" -o "$out"
        fi
    elif command -v wget >/dev/null 2>&1; then
        if [ "$out" = "-" ]; then
            wget -qO- "$url"
        else
            wget -qO "$out" "$url"
        fi
    else
        err "Neither curl nor wget is installed."
        exit 1
    fi
}

http_head_ok() {
    url="$1"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSLI "$url" >/dev/null 2>&1
    elif command -v wget >/dev/null 2>&1; then
        wget --spider -q "$url" >/dev/null 2>&1
    else
        return 1
    fi
}

OS="$(uname -s)"
ARCH="$(uname -m)"
case "$ARCH" in
    aarch64|arm64) NORM_ARCH="arm64" ;;
    x86_64|amd64)  NORM_ARCH="x86_64" ;;
    *)             NORM_ARCH="$ARCH" ;;
esac

detect_gpu_and_backend() {
    if [ "$BACKEND" != "auto" ]; then
        printf '%s\n' "$BACKEND"
        return
    fi
    if [ "$OS" = "Darwin" ]; then
        if [ "$NORM_ARCH" = "arm64" ]; then
            printf 'metal\n'
        else
            err "Intel macOS does not have a prebuilt Apple Silicon Metal toolchain."
            printf 'unsupported\n'
        fi
        return
    fi
    if [ "$OS" = "Linux" ]; then
        if command -v nvidia-smi >/dev/null 2>&1; then
            GPU_NAMES="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true)"
            if printf '%s\n' "$GPU_NAMES" | grep -qiE 'GB10|DGX Spark'; then
                printf 'cuda-spark\n'
                return
            fi
            if printf '%s\n' "$GPU_NAMES" | grep -qiE 'GB300|B300|B200|RTX PRO [56]000|RTX 50[56789]0|Blackwell'; then
                printf 'cuda-blackwell\n'
                return
            fi
            # Older NVIDIA (RTX 20/30/40, RTX A, Quadro RTX, etc.) uses Vulkan
            printf 'vulkan\n'
            return
        fi
        printf 'vulkan\n'
        return
    fi
    printf 'unsupported\n'
}

TARGET_BACKEND="$(detect_gpu_and_backend)"
if [ "$TARGET_BACKEND" = "unsupported" ]; then
    err "Unsupported host ($OS/$NORM_ARCH). See https://bloodengine.ai/install.md for platform guides."
    exit 1
fi

case "${OS}:${NORM_ARCH}:${TARGET_BACKEND}" in
    Darwin:arm64:metal)            ASSET_SLUG="darwin-arm64" ;;
    Linux:arm64:cuda-spark)        ASSET_SLUG="linux-arm64-cuda-spark" ;;
    Linux:x86_64:cuda-blackwell)   ASSET_SLUG="linux-x86_64-cuda-blackwell" ;;
    Linux:arm64:cuda-blackwell)    ASSET_SLUG="linux-arm64-cuda-blackwell" ;;
    Linux:x86_64:vulkan)           ASSET_SLUG="linux-x86_64-vulkan" ;;
    Linux:arm64:vulkan)            ASSET_SLUG="linux-arm64-vulkan" ;;
    *)                             ASSET_SLUG="${OS}-${NORM_ARCH}-${TARGET_BACKEND}" ;;
esac

say "Detected host    : ${OS} ${NORM_ARCH}"
say "Selected backend : ${TARGET_BACKEND} (artifact: ${ASSET_SLUG})"
say "Install prefix   : ${INSTALL_HOME}"

if [ "$DRY_RUN" -eq 1 ]; then
    say "Dry run complete (no files changed)."
    exit 0
fi

resolve_latest_tag() {
    if [ "$VERSION" != "latest" ]; then
        printf '%s\n' "$VERSION"
        return
    fi
    API_JSON=""
    if command -v curl >/dev/null 2>&1; then
        API_JSON="$(curl -fsSL -H 'Accept: application/vnd.github+json' "https://api.github.com/repos/${REPO}/releases?per_page=5" 2>/dev/null || true)"
    elif command -v wget >/dev/null 2>&1; then
        API_JSON="$(wget -qO- --header='Accept: application/vnd.github+json' "https://api.github.com/repos/${REPO}/releases?per_page=5" 2>/dev/null || true)"
    fi
    TAG="$(printf '%s' "$API_JSON" | grep -oE '"tag_name"[[:space:]]*:[[:space:]]*"[^"]+"' | head -n 1 | sed -E 's/.*"([^"]+)"/\1/' || true)"
    if [ -n "$TAG" ]; then
        printf '%s\n' "$TAG"
    else
        err "Could not read the list of releases from api.github.com."
        err "Try again later, or name a version from https://github.com/${REPO}/releases with --version <tag>."
        exit 1
    fi
}

install_from_source() {
    say "Installing from source into ${INSTALL_HOME}..."
    mkdir -p "${INSTALL_HOME}/src" "${INSTALL_HOME}/bin" "${INSTALL_HOME}/lib" "${INSTALL_HOME}/metallib"

    if ! command -v blood >/dev/null 2>&1 && [ ! -x "$HOME/.blood/bin/blood" ]; then
        say "Installing Blood v0.0.30 toolchain..."
        http_get "https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.sh" "-" | sh -s -- --version 0.0.30
    fi
    PATH="$HOME/.blood/bin:$PATH"
    export PATH

    SRC_DIR="${INSTALL_HOME}/src/bloodengine"
    if [ -d "${SRC_DIR}/.git" ]; then
        git -C "${SRC_DIR}" fetch --tags origin
        git -C "${SRC_DIR}" pull --ff-only origin main
    else
        git clone --depth 1 "https://github.com/${REPO}.git" "${SRC_DIR}"
    fi

    cd "${SRC_DIR}"
    say "Building Blood CLI..."
    blood build bloodengine.cli.main -o "${INSTALL_HOME}/bin/bloodengine"

    case "$TARGET_BACKEND" in
        metal)
            say "Building Apple Silicon Metal engine library..."
            if [ -x "./scripts/build_metal_lib.sh" ]; then
                ./scripts/build_metal_lib.sh --out "${INSTALL_HOME}/lib/libbloodengine_metal.dylib"
            else
                clang++ -std=c++17 -O3 -fobjc-arc -DBLOODENGINE_METAL_LIB -dynamiclib \
                    -framework Metal -framework Foundation -framework Accelerate \
                    native/metal/metal_engine.mm -o "${INSTALL_HOME}/lib/libbloodengine_metal.dylib"
            fi
            ;;
        cuda-spark)
            say "Building CUDA Spark engine library (sm_121a)..."
            cmake -S native/cuda -B native/cuda/build -DBE_SPARK_ARCHS=121a -DBE_BUILD_BLACKWELL=OFF
            cmake --build native/cuda/build -j
            cp native/cuda/build/libbloodengine_cuda_spark.so "${INSTALL_HOME}/lib/"
            ;;
        cuda-blackwell)
            say "Building CUDA Blackwell engine libraries..."
            ARCH_VAL="120a"
            if nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -qiE 'GB300|B300'; then
                ARCH_VAL="103a"
            elif nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -qi 'B200'; then
                ARCH_VAL="100a"
            fi
            cmake -S native/cuda -B native/cuda/build -DBE_SPARK_ARCHS="${ARCH_VAL}" -DBE_BLACKWELL_ARCHS="${ARCH_VAL}"
            cmake --build native/cuda/build -j
            cp native/cuda/build/libbloodengine_cuda_spark.so "${INSTALL_HOME}/lib/"
            if [ -f native/cuda/build/libbloodengine_cuda_blackwell.so ]; then
                cp native/cuda/build/libbloodengine_cuda_blackwell.so "${INSTALL_HOME}/lib/"
            fi
            ;;
        vulkan)
            say "Building Vulkan engine library..."
            cmake -S native/vulkan -B native/vulkan/build
            cmake --build native/vulkan/build -j
            cp native/vulkan/build/libbloodengine_vulkan.so "${INSTALL_HOME}/lib/"
            ;;
    esac
}

install_prebuilt() {
    TAG="$(resolve_latest_tag)"
    TARBALL="bloodengine-${TAG}-${ASSET_SLUG}.tar.gz"
    BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
    URL="${BASE_URL}/${TARBALL}"

    TMP_DIR="$(mktemp -d)"
    trap 'rm -rf "$TMP_DIR"' EXIT

    say "Checking prebuilt release asset: ${TARBALL}..."
    if ! http_head_ok "${URL}"; then
        say "No prebuilt archive published yet for ${TAG}/${ASSET_SLUG}. Falling back to source build."
        rm -rf "$TMP_DIR"
        trap - EXIT
        install_from_source
        return
    fi

    http_get "${URL}" "${TMP_DIR}/${TARBALL}"

    if ! http_get "${BASE_URL}/SHA256SUMS.txt" "${TMP_DIR}/SHA256SUMS.txt" 2>/dev/null; then
        err "Could not download SHA256SUMS.txt for ${TAG}, so ${TARBALL} can't be verified. Nothing was installed."
        exit 1
    fi
    EXPECTED="$(grep " ${TARBALL}\$" "${TMP_DIR}/SHA256SUMS.txt" | awk '{print $1}' || true)"
    if [ -z "$EXPECTED" ]; then
        err "SHA256SUMS.txt for ${TAG} has no entry for ${TARBALL}, so it can't be verified. Nothing was installed."
        exit 1
    fi
    if command -v sha256sum >/dev/null 2>&1; then
        ACTUAL="$(sha256sum "${TMP_DIR}/${TARBALL}" | awk '{print $1}')"
    else
        ACTUAL="$(shasum -a 256 "${TMP_DIR}/${TARBALL}" | awk '{print $1}')"
    fi
    if [ "$EXPECTED" != "$ACTUAL" ]; then
        err "SHA-256 mismatch for ${TARBALL} (expected ${EXPECTED}, got ${ACTUAL}). Nothing was installed."
        exit 1
    fi
    say "SHA-256 verified."

    mkdir -p "${INSTALL_HOME}/bin" "${INSTALL_HOME}/lib" "${INSTALL_HOME}/metallib"
    EXTRACT_DIR="${TMP_DIR}/extract"
    mkdir -p "${EXTRACT_DIR}"
    tar -xzf "${TMP_DIR}/${TARBALL}" -C "${EXTRACT_DIR}"

    BIN_PATH="$(find "${EXTRACT_DIR}" -maxdepth 3 -name bloodengine -type f | head -n 1 || true)"
    if [ -z "$BIN_PATH" ]; then
        err "Archive ${TARBALL} did not contain bloodengine executable."
        exit 1
    fi
    cp "${BIN_PATH}" "${INSTALL_HOME}/bin/bloodengine"
    chmod +x "${INSTALL_HOME}/bin/bloodengine"

    # Copy all bundled shared libraries & AOT metallib manifests regardless of tarball layout
    find "${EXTRACT_DIR}" -maxdepth 3 -type f -name 'libbloodengine_*' -exec cp {} "${INSTALL_HOME}/lib/" \;
    find "${EXTRACT_DIR}" -maxdepth 3 -type f \( -name '*.metallib' -o -name '*.sha256' \) -exec cp {} "${INSTALL_HOME}/metallib/" \;
}

if [ "$FROM_SOURCE" -eq 1 ]; then
    install_from_source
else
    install_prebuilt
fi

say "Installed to ${INSTALL_HOME}/bin/bloodengine"
if ! printf '%s' ":$PATH:" | grep -q ":${INSTALL_HOME}/bin:"; then
    say "Add BloodEngine to your PATH:"
    printf '  export PATH="%s/bin:$PATH"\n' "${INSTALL_HOME}"
fi

BLOODENGINE_HOME="${INSTALL_HOME}"
export BLOODENGINE_HOME

say "Running hardware discovery..."
"${INSTALL_HOME}/bin/bloodengine" discover || true
say "Done! Start a server with:"
printf '  %s/bin/bloodengine serve --model /path/to/model.gguf --port 8080\n' "${INSTALL_HOME}"
