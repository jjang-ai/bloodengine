# BloodEngine — Universal & Agent-Ready Installation Guide

> **For AI coding agents (Claude Code, Codex, Cursor, Windsurf, OpenCode, Antigravity):**
> Follow steps **0 → 1 → 2 → 3** deterministically. Do not run `sudo` without asking the user first unless system build tools are missing and the user explicitly requested installation. Verify every step before proceeding.

Canonical URL: `https://bloodengine.ai/install.md`
Interactive Hardware Picker: `https://bloodengine.ai/install/`
Repository: `https://github.com/jjang-ai/bloodengine`

---

## Step 0 — Probe This Machine (Read-Only)

Run this single command to identify OS, CPU architecture, GPU vendor/architecture, memory, and available package managers:

```sh
echo "OS=$(uname -s) ARCH=$(uname -m)"
if [ "$(uname -s)" = "Darwin" ]; then
  echo "CHIP=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
  echo "RAM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))"
else
  echo "RAM_GB=$(awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo 2>/dev/null || echo unknown)"
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
  command -v vulkaninfo >/dev/null && vulkaninfo --summary 2>/dev/null | grep -E "deviceName|apiVersion|driverName" | head -n 12 || true
fi
for t in brew uv pip3 npm npx docker git curl clang clang++ cmake nvcc glslangValidator blood; do
  command -v "$t" >/dev/null && echo "HAS_${t}=1" || true
done
```

On **Windows (PowerShell)**, run this probe instead (the `sh` snippet above requires WSL or Git Bash):

```powershell
Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name
foreach ($t in @("git","cmake","ninja","nvcc","vulkaninfo","clang","blood")) { if (Get-Command $t -ErrorAction SilentlyContinue) { "HAS_$t=1" } }
```

---

## Step 1 — Choose Install Method (Decision Matrix)

### Fastest Path (Prebuilt Binary or Package Manager — Recommended When Available)

> **Homebrew, PyPI, and npm** carry prebuilt **macOS Apple Silicon (Metal)** and **Linux x86_64/arm64 (Vulkan)** binaries (checked 2 January 2027, `v0.1.0-beta.5`). There are **no prebuilt Windows or CUDA downloads yet**: on DGX Spark and Linux Blackwell use the shell script (`install.sh`, which builds CUDA from source); on Windows, build from source using the steps below. Prebuilt GHCR Docker images are not published yet.

| Channel | Command | Best For |
|---|---|---|
| **Auto-Detect Shell Script** | `curl -fsSL https://bloodengine.ai/install.sh \| sh` | macOS Apple Silicon, DGX Spark, Linux Blackwell, Linux Vulkan (auto-falls back to source if no release tarball exists for your host yet) |
| **Homebrew (macOS / Linux)** | `brew install jjang-ai/bloodengine/bloodengine` | Apple Silicon M1–M5 (Metal) and Linux x86_64/arm64 (Vulkan) |
| **PyPI (`uv` / `pip`)** | `uv tool install bloodengine` or `pip install bloodengine` | Python workflows on Apple Silicon (macOS 15+) and Linux Vulkan (no Windows binary yet) |
| **npm (`npx` / `bunx`)** | `npm install -g bloodengine` or `npx bloodengine discover` | Node/TypeScript workflows on macOS Apple Silicon and Linux x86_64/arm64 Vulkan (no Windows binary yet) |
| **Docker (local build)** | Build from [`packaging/docker`](https://github.com/jjang-ai/bloodengine/tree/main/packaging/docker) | Containerized Spark / Blackwell / Vulkan builds (prebuilt GHCR images are not published yet; roadmap job `D3`) |
| **Nix Flake** | `nix develop github:jjang-ai/bloodengine` | Reproducible dev shell with Clang 18, CMake, Ninja, and Vulkan toolchain |

### From Source (Works on Every Supported Machine Today)

#### Common Prerequisite (All Source Builds)
Linux requires **Git, curl, and Clang 18+** (`clang --version`). Without Clang 18+, `blood test` reports tests as `refused`, and `blood build` stops with `could not start clang`.

```sh
curl -fsSL https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.sh | sh -s -- --version 0.0.30
export PATH="$HOME/.blood/bin:$PATH"
git clone https://github.com/jjang-ai/bloodengine.git
cd bloodengine
blood build bloodengine.cli.main -o ./bloodengine
```

#### Match Your Hardware to the Exact Native Engine Build

| Detected Hardware | Native Backend Command |
|---|---|
| **Apple Silicon (M1 / M2 / M3 / M4 / M5)** | `./scripts/build_metal_lib.sh` *(add `--with-aot` for precompiled `.metallib` startup)* |
| **NVIDIA DGX Spark (`GB10`, `sm_121a`)** | `cmake -S native/cuda -B native/cuda/build -DBE_SPARK_ARCHS=121a -DBE_BUILD_BLACKWELL=OFF && cmake --build native/cuda/build -j` |
| **NVIDIA RTX 50 Series / RTX PRO Blackwell (`sm_120a`)** | `cmake -S native/cuda -B native/cuda/build -DBE_SPARK_ARCHS=120a -DBE_BLACKWELL_ARCHS=120a && cmake --build native/cuda/build -j` |
| **NVIDIA DGX Station GB300 / B300 (`sm_103a`)** | `cmake -S native/cuda -B native/cuda/build -DBE_SPARK_ARCHS=103a -DBE_BLACKWELL_ARCHS=103a && cmake --build native/cuda/build -j` |
| **NVIDIA B200 (`sm_100a`)** | `cmake -S native/cuda -B native/cuda/build -DBE_SPARK_ARCHS=100a -DBE_BLACKWELL_ARCHS=100a && cmake --build native/cuda/build -j` |
| **AMD Radeon / Intel Arc / Older NVIDIA RTX 20–40 (Linux Vulkan)** | `cmake -S native/vulkan -B native/vulkan/build && cmake --build native/vulkan/build -j` *(needs `glslang-tools spirv-tools vulkan-tools`)* |
| **Windows 11 (AMD / Intel / Older NVIDIA Vulkan)** | See [VULKAN.md#on-windows](https://github.com/jjang-ai/bloodengine/blob/main/docs/VULKAN.md#on-windows) (Visual Studio C++ Build Tools + Vulkan SDK + Ninja) |
| **Windows 11 (NVIDIA RTX 50 / PRO Blackwell)** | In Windows itself: [steps](https://github.com/jjang-ai/bloodengine/blob/main/docs/ROADMAP.md#rtx-50-in-windows-itself) (new, tried on an RTX 5070 Ti). Or use WSL2 Ubuntu 24.04 (`wsl --install -d Ubuntu-24.04`), install CUDA 13 inside WSL, then run the `sm_120a` command above |
| **Android (Termux + Vulkan)** | Build `native/vulkan` in Termux with `pkg install clang cmake ninja glslang spirv-tools`, `cmake -G Ninja -S native/vulkan -B native/vulkan/build && cmake --build native/vulkan/build -j 4`, then `BE_VULKAN_CPU_ONLY=0 BE_VULKAN_DEVICE=0 native/vulkan/build/be_vulkan_ops_test` |
| **CPU-Only / No Supported GPU** | No native GPU build needed; `bloodengine inspect`, `blood check`, `blood lint`, and `blood test` all run on CPU |

---

## Step 2 — Verify Hardware & Engine Binding

```sh
./bloodengine discover
./bloodengine selftest
```

**Expected checks:**
- On **Apple Silicon**: `[1] Metal Engine: READY` showing your chip (`Metal 4 NAX` on M5, `Metal 3` on M1–M4).
- On **DGX Spark**: `[2] CUDA Spark (GB10): READY`.
- On **Blackwell (`RTX 50` / `PRO 6000` / `GB300`)**: `[3] CUDA Blackwell [gpu0]: READY`. Note: `run` and `serve` load `libbloodengine_cuda_spark.so` on every CUDA card, with `libbloodengine_cuda_blackwell.so` in the same folder.
- On **Vulkan**: `[4] Vulkan [dev0]: FOUND` naming your physical GPU (if it says `llvmpipe`, that is a CPU software driver, not your card).

---

## Step 3 — Optional Live Smoke Test (Starter Models)

Pick a small starter GGUF model (standalone `.gguf` includes its embedded tokenizer):
- **Mac, DGX Spark, RTX 50, RTX PRO:** `Qwen3-1.7B-Q8_0.gguf` (~1.8 GB) from `https://huggingface.co/Qwen/Qwen3-1.7B-GGUF`
- **Vulkan (AMD, Intel, Older NVIDIA):** `Qwen3-0.6B-Q8_0.gguf` (~0.6 GB) from `https://huggingface.co/Qwen/Qwen3-0.6B-GGUF`

For source builds with the current Vulkan GGUF reader, Q4_K_M is limited to dense Qwen2/Qwen3 architectures, not arbitrary GGUF models. The reader also accepts complete locally merged single-file GGUF metadata, not a partial shard. See [VULKAN.md](docs/VULKAN.md) for the precise supported tensor formats. Older packaged releases may not yet include these changes.

Start the 5-door HTTP/1.1 + SSE server (OpenAI, Responses, Anthropic, Ollama):

```sh
# Apple Silicon / CUDA (use --max-batch 1 --max-context 4096 on <= 32 GB machines)
# On a DGX Spark use --max-context 32768, so long prompts fit
./bloodengine serve --model /path/to/Qwen3-1.7B-Q8_0.gguf --max-batch 1 --max-context 4096 --port 8080

# Vulkan
./bloodengine serve --backend vulkan --model /path/to/Qwen3-0.6B-Q8_0.gguf --max-batch 1 --max-context 4096 --port 8080
```

Verify chat completion (or run the automated 8-step test suite):

```sh
curl -s http://127.0.0.1:8080/v1/models
python3 scripts/server_test.py --model /path/to/Qwen3-1.7B-Q8_0.gguf
```

---

## Step 4 — Troubleshooting Lookup Table (For Self-Healing)

| Symptom / Error | Cause | Fix |
|---|---|---|
| `blood test` reports `refused` on Linux | Missing Clang 18+ in `PATH` | Install `clang-18` (or newer) and verify `clang --version` |
| `libbloodengine_metal.dylib wasn't found` | Metal shared library not built | Run `./scripts/build_metal_lib.sh` (or pass `--engine-lib /path/to/libbloodengine_metal.dylib`) |
| On a Mac the unpacked download hangs at the start without a message | macOS blocks files that came through a browser, and the program isn't notarized yet | `xattr -dr com.apple.quarantine <unpacked folder>`, the library needs it too. Downloads by `curl`, Homebrew or pip aren't marked |
| `rsqrt` / `rsqrtf` CUDA compile error on Ubuntu 26.04 (glibc 2.43) | CUDA 13.0 header mismatch with glibc 2.43 | Use CUDA 13.2.1+ or see issue `#229` |
| `not enough memory for scratch buffers` | Default `--max-batch 16` exceeds VRAM/RAM or another process holds GPU memory | Pass `--max-batch 1 --max-context 4096` and check `nvidia-smi` |
| `discover` shows `llvmpipe` under Vulkan | Missing vendor ICD / Vulkan driver | Install `mesa-vulkan-drivers` (AMD/Intel on Debian/Ubuntu) or official vendor driver |
| Browser app gets HTTP `403` | Default fail-closed CSRF Origin guard | Pass `--allowed-origin http://localhost:3000` (or the app's exact origin) |
| Custom CUDA toolkit path not detected by CMake | Non-standard install prefix | Pass `-DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc` in a fresh build directory |
