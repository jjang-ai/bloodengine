<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-readme-hero-dark-1600x420.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-readme-hero-light-1600x420.svg">
  <img alt="BloodEngine — Native Hardware-First LLM & Omnimodal Inference in Blood (v0.0.30)" src="docs/assets/banner-readme-hero-dark-1600x420.svg" width="100%">
</picture>

<br>

<a href="https://github.com/anomalyco/blood"><img src="docs/assets/badge-written-in-blood.svg" alt="Written in Blood v0.0.30 · Zero GC" height="28"></a>
<a href="#supported-hardware"><img src="docs/assets/badge-engine-metal.svg" alt="Apple Metal M1–M5" height="28"></a>
<a href="#supported-hardware"><img src="docs/assets/badge-engine-spark.svg" alt="NVIDIA DGX Spark GB10" height="28"></a>
<a href="#supported-hardware"><img src="docs/assets/badge-engine-blackwell.svg" alt="NVIDIA Blackwell GB300 & PRO 6000" height="28"></a>
<a href="docs/RESULTS.md"><img src="docs/assets/badge-verified-0ulp.svg" alt="0-ULP Silicon Verified" height="28"></a>

<p>
  <a href="https://bloodengine.ai"><strong>Website</strong></a> ·
  <a href="https://bloodengine.ai/install/"><strong>Hardware Picker &amp; Install</strong></a> ·
  <a href="https://bloodengine.ai/contributors/"><strong>Contributors</strong></a> ·
  <a href="https://bloodengine.ai/zh/">中文</a> ·
  <a href="https://bloodengine.ai/kr/">한국어</a> ·
  <a href="https://bloodengine.ai/jp/">日本語</a> ·
  <a href="https://bloodengine.ai/ru/">Русский</a> ·
  <a href="INSTALL.md">install.md</a> ·
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="docs/RESULTS.md">Results</a>
</p>

<p>
  <strong>Native, hardware-first LLM and omnimodal inference engine written in <a href="https://github.com/anomalyco/blood">Blood</a> (<code>v0.0.30</code>)</strong> — one zero-GC runtime driving four native GPU backends (Apple Silicon Metal, NVIDIA DGX Spark, NVIDIA Blackwell, and Vulkan) behind a single CLI and 5-door HTTP/SSE server.
</p>

<p>
  <sub>Engineered by <a href="https://github.com/jjang-ai"><strong>Jinho "Eric" Jang</strong></a> (<a href="https://x.com/dealignai"><code>@dealignai</code></a>) and <a href="https://github.com/Blackwellboy"><strong>Blackwellboy</strong></a> (<a href="https://github.com/Blackwellboy"><code>@Blackwellboy</code></a>)</sub>
</p>

</div>

---

## Install & Quickstart

Pick your machine interactively at **[`bloodengine.ai/install`](https://bloodengine.ai/install/)**, or point an AI coding agent directly at **[`https://bloodengine.ai/install.md`](https://bloodengine.ai/install.md)**.

```sh
# Auto-detect installer (macOS Apple Silicon, DGX Spark, Blackwell, Linux Vulkan)
curl -fsSL https://bloodengine.ai/install.sh | sh
export PATH="$HOME/.bloodengine/bin:$PATH"   # add to ~/.bashrc or ~/.zshrc to keep it

# Or with a package manager (macOS Apple Silicon Metal & Linux Vulkan; not Windows or CUDA yet)
brew install jjang-ai/bloodengine/bloodengine        # Homebrew (macOS / Linux)
uv tool install bloodengine                          # PyPI (or: pip install bloodengine)
npm install -g bloodengine                           # npm (or: npx bloodengine discover)

# See what this machine can run, then start the 5-door API server with a small model
bloodengine discover
bloodengine serve --model /path/to/Qwen3-1.7B-Q8_0.gguf --max-batch 1 --max-context 4096 --port 8080
# On AMD, Intel, or older NVIDIA (Vulkan), add --backend vulkan and use Qwen3-0.6B-Q8_0.gguf
```

- **No ready-made build for your machine yet?** The installer then builds from source. That needs Git, plus Apple's command line tools on a Mac (`xcode-select --install`), or Clang 18+ and CMake on Linux. NVIDIA Blackwell cards and DGX Spark also need CUDA 13. Vulkan needs a C++ compiler, `glslang-tools`, `spirv-tools` and your card's Vulkan driver.
- **First model:** [`Qwen3-1.7B-Q8_0.gguf`](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF) (1.8 GB). On AMD, Intel and older NVIDIA cards, take [`Qwen3-0.6B-Q8_0.gguf`](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) (0.6 GB). Download the `.gguf` file from Hugging Face (or with `curl -L` / `hf download`) and pass its path to `--model`.
- **More room?** Raise `--max-batch` and `--max-context`. Without them the server plans for 16 chats, which can fill a Mac or a card with little memory.
- **On a DGX Spark:** use `--max-context 32768`, so long prompts fit.
- **Windows:** you build it yourself (there is no prebuilt Windows binary on PyPI, npm, or GitHub Releases yet). RTX 50 cards run [in Windows itself](docs/ROADMAP.md#rtx-50-in-windows-itself) (new, tried on an RTX 5070 Ti) or through WSL. AMD, Intel and older NVIDIA cards can [chat through Vulkan](docs/ROADMAP.md#amd-intel-and-older-nvidia-cards) with one extra flag.
- **DGX Spark, RTX 50 and RTX PRO Blackwell:** use the installer (`install.sh`). Homebrew, PyPI and npm carry the Metal and Vulkan engines, not CUDA yet.

> Want to test your GPU or pick an open task? Run `python3 scripts/contribute.py` (zero dependencies) or read [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## Supported Hardware

| Engine | Hardware | Highlights | Guide |
|---|---|---|---|
| **Apple Metal** | **Apple M1–M5 Max / Ultra** (macOS) | `0.67 ms` AOT startup, Metal 4 NAX + Metal 3 parity, `INT8` KV default, `10M` context, pure-SSD prefix cache, native image/video/audio | [`docs/METAL.md`](docs/METAL.md) |
| **CUDA Spark** | **1×–4× NVIDIA DGX Spark** (`GB10`, 128 GiB UMA) | Switchless ConnectX-7 RoCEv2 scaling (`13.8 µs`), `8,276+` zero-spill kernels, `io_uring O_DIRECT` NVMe Engram & Strata MoE offload | [`docs/CUDA-SPARK.md`](docs/CUDA-SPARK.md) |
| **CUDA Blackwell** | **GB300, B300, B200, RTX PRO 6000, RTX 50 Series** | `5,784 GB/s` HBM3e (`GB300`), `1,586 GB/s` (`88.5%`) GDDR7 (`PRO 6000`), hardware `NVFP4`/`MXFP8`, `20/20` suites verified | [`docs/CUDA-BLACKWELL.md`](docs/CUDA-BLACKWELL.md) |
| **Vulkan** | **AMD Radeon, Intel Arc, Older NVIDIA (RTX 20–40 / A / Quadro), Android** | Real-card verified on RX 7900 XTX, RX 9060 XT, BC-250, Intel Arc 140T, RTX A4500, Quadro RTX 4000 & Galaxy S23 Ultra; small models so far (safetensors + Qwen3 `Q8_0`/`Q4_K_M` GGUF), not yet tuned for speed | [`docs/VULKAN.md`](docs/VULKAN.md) |

```mermaid
flowchart LR
    CLI["CLI & 5-Door API<br/>OpenAI · Responses · Anthropic · Ollama<br/>Images · Video · Audio · Rerank"]
    CORE["BloodEngine Core (Blood v0.0.30)<br/>Auto Tokenizer · B=1..64 Batching · SpecDec<br/>SSD Prefix Cache · Strata Offload · JSON Schema"]
    M["Apple Metal<br/>M1–M5"]
    S["DGX Spark<br/>1x–4x GB10"]
    B["Blackwell<br/>GB300 / PRO / 50"]
    V["Vulkan<br/>AMD / Intel / NV / Android"]

    CLI ==> CORE
    CORE ==> M
    CORE ==> S
    CORE ==> B
    CORE ==> V
```

---

## Verified Highlights

Median of $\ge 3$ warmup-discarded runs with `0-ULP` greedy parity. See **[`docs/RESULTS.md`](docs/RESULTS.md)** for full tables, charts, and omnimodal numbers, or [`docs/BENCHMARK.md`](docs/BENCHMARK.md) to run the shared harness on your hardware.

| Backend | Signature Verified Receipt |
|---|---|
| **4× DGX Spark (`GB10`)** | `Muse-Glimmer-1.5-30B` (`JANGH2`): **`5,914 tok/s`** cold prefill · `55.7` AR · **`408.8 tok/s`** `DFlash2` (`0-ULP`) · `2× Hy4.1` `95.3 tok/s` |
| **Apple M5 Max + M1–M4** | `MiniCPM5-2B`: **`12,606 tok/s`** prefill · `Qwen4-35B-A3B`: `112.6` AR / **`202.6 tok/s`** `DFlash2` · `0.67 ms` AOT startup |
| **Blackwell (`GB300` / `PRO 6000` / `RTX 50`)** | `GB300` **`5,784 GB/s`** HBM3e · `PRO 6000` **`1,585.8 GB/s`** (`88.5%`), `144.7 TF` NVFP4 · `RTX 5080` `~84 tok/s` (`Qwen4-35B` EXL3) |
| **Vulkan (`AMD` / `Intel` / `NV` / `Android`)** | Exact output verified on RX 7900 XTX, RX 9060 XT, BC-250, Intel Arc 140T, RTX A4500, Quadro RTX 4000 & Galaxy S23 Ultra |
| **Omnimodal** | `FLUX.2` `57.6 ms/step` · `Wan 2.1` video `24.2 ms/step` · `Moonshine` `323.7×` / `Parakeet` `197.8×` STT · `Kokoro` `63.7×` TTS · `BGE` `152.8K tok/s` |

---

## Core Capabilities

- **33+ Model Families & 35+ Weight Formats:** Llama 3/4, Qwen 2.5/3/3.5/4, DeepSeek V2/V3/V4/V4.1, Gemma 2/3/4, Mistral, MiniCPM, OLMoE, Hy4.1, Ling-3.3, Kimi-K3.1, GLM-5.4, Liquid LFM2/3, Bonsai — plus all **31 GGUF v3 codecs** (with standalone `.gguf` auto-tokenizer), `JANG`/`JANGH`/`JANGT`/`JANGHT`, `EXL3`, `NVFP4`, `MXFP4/8`, `FP8`, `Compressed-Tensors`, `GPTQ`, `AWQ`, and `NF4` ([`docs/FORMATS-AND-MODELS.md`](docs/FORMATS-AND-MODELS.md)).
- **5-Door HTTP/1.1 + SSE Server (`< 10 ms` bind):** OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/embeddings`, `/v1/images/*`, `/v1/videos`, `/v1/audio/*`), Anthropic (`/v1/messages`, `count_tokens`), Ollama (`/api/chat`, `/api/generate`, `/api/ps`, `/api/embed`), plus `/v1/rerank`, `/v1/decisions`, `/metrics`, `/health`.
- **Chat reads text only for now:** a picture, sound, video or file sent with a chat message gets an error instead of a made-up answer. Making pictures, video and speech has its own endpoints.
- **Production Runtime:** `B=1..64` continuous batching, real GPU `logprobs`, tool calling & reasoning parsers, strict JSON Schema decoding, complete samplers (`DRY`, `XTC`, `min_p`, `typical_p`, `TFS`), 10M context, pure-SSD prefix caching (`0 MiB` page-cache bloat), 3-tier Strata SSD MoE offloading, and `0-ULP` adaptive SpecDec (`DFlash2`, `DFly2`, `DSpark`, `MTP`, `Eagle-3`, `SAM`).

---

## Build from Source

> **Linux prerequisite:** `blood test` and `blood build` require **Clang 18+** in `PATH` (`clang --version`).

```sh
# 1. Install Blood v0.0.30, clone the repo, and verify the workspace
curl -fsSL https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.sh | sh -s -- --version 0.0.30
export PATH="$HOME/.blood/bin:$PATH"
git clone https://github.com/jjang-ai/bloodengine.git
cd bloodengine
blood check && blood lint && blood test --show-output
blood build bloodengine.cli.main -o ./bloodengine

# 2. Build your native GPU library (pick one)
./scripts/build_metal_lib.sh                                                                       # Apple Silicon (add --with-aot for .metallib)
cmake -S native/vulkan -B native/vulkan/build && cmake --build native/vulkan/build -j              # Vulkan (AMD / Intel / Older NVIDIA / Android)
cmake -S native/cuda -B native/cuda/build -DBE_SPARK_ARCHS=121a -DBE_BUILD_BLACKWELL=OFF && cmake --build native/cuda/build -j   # DGX Spark
cmake -S native/cuda -B native/cuda/build -DBE_SPARK_ARCHS=120a -DBE_BLACKWELL_ARCHS=120a && cmake --build native/cuda/build -j  # RTX 50 / PRO 6000
```

> On every NVIDIA CUDA card, `run` and `serve` load `libbloodengine_cuda_spark.so` with `libbloodengine_cuda_blackwell.so` in the same directory. See [`INSTALL.md`](INSTALL.md) and [`docs/CLI-FLAGS.md`](docs/CLI-FLAGS.md) for all targets and flags.

---

## Documentation Map

| Guide | Covers |
|---|---|
| [`INSTALL.md`](INSTALL.md) | Deterministic install guide for humans & AI coding agents (`bloodengine.ai/install.md`) |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) & [`docs/ROADMAP.md`](docs/ROADMAP.md) | One-command hardware analyzer (`scripts/contribute.py`), open jobs, and contribution rules |
| [`CONTRIBUTORS.md`](CONTRIBUTORS.md) | Automated community attribution updated on every release tag (`bloodengine.ai/contributors/`) |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Complete live-verified hardware benchmark tables and throughput charts |
| [`docs/CLI-FLAGS.md`](docs/CLI-FLAGS.md) | Full CLI commands, server options, and environment variables |
| [`docs/SERVER-TEST.md`](docs/SERVER-TEST.md) · [`docs/BENCHMARK.md`](docs/BENCHMARK.md) · [`docs/ACCURACY-TEST.md`](docs/ACCURACY-TEST.md) | Automated 8-step server check, shared benchmark runner (`T6`), and FP32 accuracy parity (`T5`) |

---

## Authors & Community

- **Jinho "Eric" Jang** (장진호) — GitHub [`@jjang-ai`](https://github.com/jjang-ai) · X [`@dealignai`](https://x.com/dealignai)
- **Blackwellboy** — GitHub [`@Blackwellboy`](https://github.com/Blackwellboy)
- **Community Contributors** — Automatically attributed on every release tag in [`CONTRIBUTORS.md`](CONTRIBUTORS.md) and [`bloodengine.ai/contributors`](https://bloodengine.ai/contributors/).

```bibtex
@software{bloodengine2026,
  title   = {BloodEngine: Native Hardware-First LLM and Omnimodal Inference Written in Blood},
  author  = {Jang, Jinho and Blackwellboy},
  year    = {2026},
  url     = {https://github.com/jjang-ai/bloodengine},
  note    = {Apple Silicon Metal, NVIDIA DGX Spark GB10, NVIDIA Blackwell, and Vulkan}
}
```

## License

BloodEngine is released under the **MIT License** — see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md). If you use, fork, or build on BloodEngine, please credit **BloodEngine** and link back to [`https://github.com/jjang-ai/bloodengine`](https://github.com/jjang-ai/bloodengine).
