<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-readme-hero-dark-1600x420.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-readme-hero-light-1600x420.svg">
  <img alt="BloodEngine — Native Hardware-First LLM & Omnimodal Inference in Blood (v0.0.30)" src="docs/assets/banner-readme-hero-dark-1600x420.svg" width="100%">
</picture>

<br>

<a href="https://github.com/anomalyco/blood"><img src="docs/assets/badge-written-in-blood.svg" alt="Written in Blood v0.0.30 · Zero GC" height="28"></a>
<a href="#supported-hardware"><img src="docs/assets/badge-engine-metal.svg" alt="Engine 01 · Apple Metal M1–M5" height="28"></a>
<a href="#supported-hardware"><img src="docs/assets/badge-engine-spark.svg" alt="Engine 02 · NVIDIA DGX Spark GB10" height="28"></a>
<a href="#supported-hardware"><img src="docs/assets/badge-engine-blackwell.svg" alt="Engine 03 · NVIDIA Blackwell GB300 & PRO 6000" height="28"></a>
<a href="#live-benchmarks"><img src="docs/assets/badge-verified-0ulp.svg" alt="0-ULP Silicon Verified" height="28"></a>

<p>
  <a href="https://bloodengine.ai"><strong>Website</strong></a> ·
  <a href="https://bloodengine.ai/zh/">中文</a> ·
  <a href="https://bloodengine.ai/kr/">한국어</a> ·
  <a href="https://bloodengine.ai/jp/">日本語</a> ·
  <a href="https://bloodengine.ai/ru/">Русский</a> ·
  <a href="#live-benchmarks">Benchmarks</a> ·
  <a href="#model--format-compatibility">Models &amp; Formats</a> ·
  <a href="docs/CLI-FLAGS.md">CLI Flags</a> ·
  <a href="#license-attribution--provenance">License &amp; Attribution</a>
</p>

<p>
  <strong>Native, hardware-first LLM and omnimodal inference engine written in <a href="https://github.com/anomalyco/blood">Blood</a> (<code>v0.0.30</code>)</strong> — built for maximum throughput across Apple Silicon, multi-node NVIDIA DGX Spark clusters, and NVIDIA Blackwell workstations &amp; datacenter GPUs from a single zero-config CLI and API server.
</p>

<p>
  <sub>Engineered by <a href="https://github.com/jjang-ai"><strong>Jinho "Eric" Jang</strong></a> (<a href="https://x.com/dealignai"><code>@dealignai</code></a>) and <a href="https://github.com/Blackwellboy"><strong>Blackwellboy</strong></a> (<a href="https://github.com/Blackwellboy"><code>@Blackwellboy</code></a>)</sub>
</p>

</div>

---

## Supported Hardware

BloodEngine pairs one memory-safe, zero-GC Blood (`v0.0.30`) runtime (`277 / 277` tests passing) with three dedicated native GPU engines:

| Engine | Supported Hardware | Highlights |
|---|---|---|
| **01 · Apple Silicon Metal** | **Apple M1–M5 Max / Ultra** (macOS) | **`0.67 ms`** cold engine startup, full M1–M4 & M5 acceleration, `INT8` KV cache default, `10M` context support, zero OS page-cache bloat, universal SSD prefix caching & MoE offloading |
| **02 · NVIDIA DGX Spark** | **1× / 2× / 3× / 4× NVIDIA DGX Spark** (`GB10`, 128 GiB UMA per node) | Plug-and-play `1×–4×` switchless cluster scaling, `FP8` & compact `INT4`/`FP4` KV defaults, live `190+ GiB` NVMe streaming for giant models, `B=1..64` continuous batching & 3-tier SSD MoE offloading |
| **03 · NVIDIA Blackwell** | **DGX Station GB300, B300 / HGX B300, B200, RTX PRO 6000 Blackwell** (96 GB GDDR7) | **`5,784 GB/s`** sustained HBM3e (`GB300`) and **`1,585.8 GB/s` (`88.5%` peak)** sustained GDDR7 (`RTX PRO 6000`), hardware `NVFP4`/`MXFP8` acceleration, automatic heterogeneous multi-GPU isolation |

```mermaid
flowchart LR
    CLI["CLI & SDK Clients<br/>OpenAI · Responses · Anthropic · Ollama<br/>Images · Video · Audio · Rerank"]
    CORE["BloodEngine Core (Blood v0.0.30)<br/>Auto Tokenizer · Continuous Batching (B=1..64)<br/>SpecDec · Prefix Cache · SSD Offloading · JSON Schema"]
    M["Apple Silicon Metal<br/>M1–M5 Max / Ultra"]
    S["NVIDIA DGX Spark<br/>1x–4x GB10 Cluster"]
    B["NVIDIA Blackwell<br/>GB300 · B300 · PRO 6000"]

    CLI ==> CORE
    CORE ==> M
    CORE ==> S
    CORE ==> B
```

---

## Live Benchmarks

> [!NOTE]
> All numbers below are **live hardware measurements** (median of $\ge 3$ probes after warmup, greedy token-exact `0-ULP` parity verified). Work-in-progress multi-node checkpoints are explicitly labeled as kernel-verified rather than full end-to-end runs.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/chart-throughput-scaling-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/chart-throughput-scaling-light.svg">
  <img alt="Live Decode Throughput — Standard AR vs Speculative Decoding across DGX Spark and Apple M5 Max" src="docs/assets/chart-throughput-scaling-dark.svg" width="100%">
</picture>
</div>

### 1. NVIDIA DGX Spark GB10 (`1× / 2× / 3× / 4×` Switchless Cluster)

| Model | Format | Nodes | Cold Prefill | Standard Decode | SpecDec (`0-ULP`) | Notes |
|---|---|---:|---:|---:|---:|---|
| **`Muse-Glimmer-1.5-30B`** | `JANGH2` | `4×` | **`5,914 tok/s`** | `55.7 tok/s` | **`408.8 tok/s`** (`DFlash2`) | `7.3×` SpecDec speedup |
| **`Muse-Glimmer-1.5-30B`** | `JANG_4M` | `4×` | **`5,900 tok/s`** | `39.3 tok/s` | **`339.6 tok/s`** (`DFlash2`) | `B=16` `223.0 tok/s` · `4×` SSD cache `28.5 ms` |
| **`Muse-Glimmer-1.5-30B`** | `JANGH2` | `1×` | **`2,282 tok/s`** | `18.9–19.6 tok/s` | **`189.8 tok/s`** (`DFlash2`) | `11.9 GB` resident · `50L` vision tower supported |
| **`LFM2.5-8B-A1B`** (`32E` MoE) | `GGUF Q4_K_M` | `1×` | **`3,666 tok/s`** | `151.2 tok/s` | **`155.6 tok/s`** | `16.5×` prefill acceleration |
| **`Hy4.1-Flash`** (`512E` MoE) | `NVFP4` + `119 GB` Engram | `2×` | **`4,826 tok/s`** | `37.6 tok/s` | **`95.3 tok/s`** (`DFly2.1`) | `20.8 s` parallel load · `2.5×` SpecDec |
| **`Qwen4-35B-A3B`** (`256E` Hybrid) | `JANGHT2.3` / `JANG` / `GGUF` / `EXL3` | `1×` | — | `62.3 tok/s` | **`75.6 tok/s`** (`MTP`) | Native `NVFP4` original tensor names supported (`3.87×` verify boost) |
| **`Ling-3.3-Flash`** (`512E` Hybrid) | `JANGT1.5` | `3×` | **`953 tok/s`** | `20.7 tok/s` | **`56.7 tok/s`** (`DSpark`) | Switchless 3-node open chain (no switch required) |
| **`Muse-Glimmer-1.5-30B`** | `GGUF UD-Q4_K_XL` / `EXL3 4.0` | `2×` | **`3,809` / `3,588`** | `24.9` / `19.5 tok/s` | **`42.8 tok/s`** (`1×` GGUF) | `1.96×–2.01×` 2-node scaling · bit-exact across formats |
| **`DeepSeek-V4.1-Flash`** (`384E`) | `JANGHT1.4` + `190 GB` SSD | `1×` | **`1,333 tok/s`** | `22.5 tok/s` | **`38.8 tok/s`** (`DSpark`) | Live `190 GB` NVMe streaming with `0.00 MB` OS page-cache bloat |

*Additional wired frontier models (kernel-verified on live GB10 hardware; full multi-node checkpoint sweeps in progress):* **`Kimi-K3.1-Pro`** (`896E`, up to **`117.8×` Q8 / `92.1×` Q6** prefill speedup, `51/51` live tests pass) and **`GLM-5.4`** (`33/33` live tests pass).

### 2. Apple Silicon Metal (`Apple M5 Max`, 40-Core GPU · Full M1–M4 Parity · `0.67 ms` Startup)

| Model | Format | Cold Prefill | Standard Decode | SpecDec (`0-ULP`) | Highlights & M1–M4 Parity |
|---|---|---:|---:|---:|---|
| **`Qwen3-VL-2B`** (Vision-Language) | `4-bit` | — | — | **`388.2 tok/s`** | **`390.9 tok/s`** on Metal 3.2 · multimodal cache parity |
| **`OLMoE-1B-7B`** (`64E` MoE) | `GGUF Q4_K_M` | **`6,906 tok/s`** | **`342.7 tok/s`** | — | `60–140×` faster GGUF MoE prefill across all 21 block formats |
| **`MiniCPM5-2B`** | `MLX` / `GGUF Q8_0` | **`12,606 tok/s`** | `141.6–180.0 tok/s` | **`305.0 tok/s`** (`449.9` CLI) | `B=8` `748.4 tok/s` · `80,703 tok/s` warm prefix · `208.0 tok/s` M3.2 |
| **`LFM2.5-24B-A2B`** (`64E` MoE) | `JANGH2` | — | `186.4 tok/s` | **`259.6 tok/s`** | `177.2 tok/s` on Metal 3.2 |
| **`DeepSeek-V2-Lite`** (`64E` MLA) | `4-bit` | **`4,008 tok/s`** | **`216.2 tok/s`** | — | **`2.11×`** faster 32K MLA decode · `B=8` `526.8 tok/s` |
| **`Gemma-4-E2B-it`** (Audio-LM) | `MXFP4` / `4-bit` | **`8,654 tok/s`** | **`201.3 tok/s`** | — | Native speech transcription at **`164.3×` RTFx** (`21.9 ms`) |
| **`Qwen4-35B-A3B`** (`256E` Hybrid) | `JANG_6M` / `JANGHT2.3` | **`5,596 tok/s`** | `103.2 tok/s` | **`166.7 tok/s`** (`DFlash2`) | **`23.5 ms`** warm SSD TTFT · `24,806 tok/s` warm prefix |
| **`Qwen3-4B`** (I-Quants) | `GGUF IQ4_XS` | **`5,550 tok/s`** | **`135.8 tok/s`** | — | **`43.5×`** M3.2 `IQ4_XS` & **`20×`** M3.2 `IQ3_XS` speedup |
| **`Gemma-4-26B-A4B`** (`128E` MoE) | `OCP MXFP4` | **`1,419 tok/s`** | **`132.2 tok/s`** | — | **`2.3×`** faster `B=4` batching · **`132.5 tok/s`** on Metal 3.2 |
| **`Qwen3.5-4B`** / **`Qwen3-4B`** | `NVFP4` / `MXFP8` / `EXL3` | **`7,205` / `7,970` / `5,782`** | **`158.0` / `104.9` / `79.3`** | — | **`2.11×`** faster EXL3 decode (**`412 GB/s`** sustained) |
| **`Nanbeige4.3-33B`** (Looped) | `JANG_4D` | — | `22.7 tok/s` | **`41.4 tok/s`** | `1.82×` SpecDec speedup on looped attention |

*Warm 16-turn pure-SSD prefix caching achieves up to **`56,258 tok/s`** effective prefill with **`0.04 ms`** client save latency and **`9.43×`** smaller RAM prefix-cache footprint.*

### 3. NVIDIA Blackwell (`DGX Station GB300` & `RTX PRO 6000 Blackwell`)

All **`5,452`** multi-architecture Blackwell CUDA kernel builds compile cleanly with zero warnings, and **`20 / 20`** live hardware verification suites pass on both GPUs:

| Hardware Benchmark | `DGX Station GB300` (HBM3e) | `RTX PRO 6000 Blackwell` (96 GB GDDR7) |
|---|---|---|
| **Sustained BF16 Memory Bandwidth** | **`5,784 GB/s`** (`34.8 µs`) | **`1,585.8 GB/s`** (**`88.5%`** physical peak) |
| **Hardware Block-Scaled Compute** | Live `20/20` verified | **`144.7 TFLOP/s`** (`NVFP4`) · **`99.6 TFLOP/s`** (`MXFP8`) |
| **Compact 4-Bit Output Head (`M=4`)** | Live `0-ULP` verified | **`69.4 µs`** (**`2.48×`** faster than BF16) |
| **Routed MoE Prefill (`2,048` routes)** | **`119.4 µs`** | **`196.1 µs`** (**`2.71×`** speedup) |
| **Long-Context Attention (`4,097` tok)** | **`45.3 µs`** | **`41.4 µs`** |
| **Decode & MTP Parity (`256` tokens)** | **`44.1 µs`** (`0-ULP` exact) | **`38.1 µs`** (`0-ULP` exact) |

### 4. Omnimodal Benchmarks (Image, Video, Speech, TTS & Embeddings)

| Modality | Live Models & Speeds |
|---|---|
| **Image Generation & Editing** | **`FLUX.2-Klein-4B`**: **`57.6 ms/step`** (`256²`) / **`143.7 ms/step`** (`512²`, M5) / `240.2 ms/step` (Spark); **`Z-Image-Turbo`**: **`82.0 ms/step`**; **`28–39×`** faster `MFLUX-Q4` model load; `1.42×` faster quantized DiT; also supports **`FLUX.1`**, **`FLUX.3`**, **`Qwen-Image` / `Edit`**, **`Ideogram-4`**, **`ERNIE-Image`** |
| **3D Video Generation (T2V & I2V)** | **`Wan 2.1`** (`1.3B` / `14B`): **`24.2 ms/step`** (`9×128²`) / **`129.2 ms/step`** (`5×640×384`, M5) / **`49.2 ms/step`** (Spark); supports **Text-to-Video**, **Image-to-Video (I2V)**, long-video generation, and LoRA adapters |
| **Speech Recognition (STT)** | **`Moonshine-Tiny`**: **`323.7×` RTFx**; **`Parakeet-TDT 0.6B v3`**: **`197.8×` RTFx** (Metal) / **`39.0×`** (Spark); **`Gemma-4` Audio**: **`164.3×` RTFx**; **`Whisper-Small`**: **`49.4×` RTFx**; **`Whisper-Large-v3-Turbo`** (`3.92×` faster encoder) — with seamless long-form (`> 30 s`) audio transcription |
| **Streaming Text-to-Speech (TTS)** | **`Kokoro-82M`** (`24 kHz`): **`55.3–63.7×` RTFx** low-latency streaming, English & Korean speech synthesis, `< 4 ms` cold config validation |
| **Embeddings, Rerankers & Guardrails** | **`BGE-small-en-v1.5`**: **`152,759 tok/s`** (`3.75 ms` `B=1`); **`DeBERTa-v3-base`**: **`73,526 tok/s`** (`6.72 ms`); **`ModernBERT-base`**: **`39,962 tok/s`**; **`AIguard-PII`**: **`22,175 tok/s`**; **`BGE-reranker-v2-m3`**; **`Qwen3-Embedding`** & **`Qwen3-Reranker`**; **System One Decision** (`D3.1`, `Nemotron-3.5-Decision`, `Clef 2`) |

<br>

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/chart-silicon-efficiency-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/chart-silicon-efficiency-light.svg">
  <img alt="Silicon Bandwidth Utilization and Omnimodal Real-Time Speeds" src="docs/assets/chart-silicon-efficiency-dark.svg" width="100%">
</picture>
</div>

---

## Model & Format Compatibility

### 33+ Model Architecture Families (`122 / 122` Config Matrix Verified)

| Category | Supported Model Families |
|---|---|
| **Frontier MoE & Hybrid** | **Qwen 3.5 / Qwen 4** (including native `NVFP4`), **DeepSeek V2 / V3 / V4 / V4.1**, **Hy4.1**, **Ling-3.3**, **Kimi-K2 / K3.1**, **GLM-4 / GLM-5.4**, **MiniMax M2.5 / M3**, **GPT-OSS**, **MiMo-V2**, **Ergo**, **Inkling-2**, **Raptor**, **Muse-Glimmer** |
| **Dense, SSM & Looped LLMs** | **Llama 3 / 3.2 / 4**, **Qwen 2.5 / 3**, **Gemma 2 / 3 / 3n / 4**, **Mistral / Mixtral**, **Phi-3 / Phi-4**, **OLMo 2** (single & multi-node) / **OLMoE**, **Cohere Command-R / Command-A**, **Step-3 / Step-3.7**, **Jamba**, **IBM Granite 3 / 4**, **Falcon-H1**, **Nemotron-H**, **Liquid LFM2 / LFM2.5 / LFM3**, **Nanbeige 4.2 / 4.3**, **MiniCPM / MiniCPM-o 5.5**, **Bonsai / BitNet**, **SmolLM2** |
| **Vision-Language & Omnimodal** | Universal Vision-Language loader (**Qwen-VL**, **Gemma-4**, **MiniCPM-o**, **Muse-Glimmer**, **Pixtral**, **SigLIP**), 9 Diffusion/Image families (**FLUX.1/2/3**, **Z-Image**, **Qwen-Image/Edit**, **Ideogram-4**, **ERNIE-Image**), **Wan 2.1/2.2** Video (T2V & I2V), **Parakeet / Whisper / Moonshine** STT, **Kokoro** TTS, **DeBERTa / ModernBERT / BGE / AIguard / System One Decision** |

### 35+ Weight Formats & All 31 GGUF Codecs

Formats are auto-detected per tensor from model files — mixed-precision and dynamic recipes load natively with zero conversion step:

- **All 31 GGUF v3 Codecs + Unsloth Dynamic 2.0 (`UD-*`):** `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K`–`Q8_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`, `Q1_0`, `Q2_0`, `PQ2_0`, `PTQ1_0` — including **standalone `.gguf` auto-tokenizer extraction** (no external `tokenizer.json` needed).
- **`JANG` Family:** `JANG` / MLX Affine (`2/3/4/5/6/8-bit`), `JANGH` v2, `JANGT` v1, and `JANGHT` per-tensor hybrids (`1.4` / `1.5` / `2.3` / `2.4` / `3.0`).
- **ExLlamaV3 `EXL3`:** Full integer and half-integer mixed bitrates (`1.0–8.0 bpw`), bit-exact across Metal and CUDA.
- **FP4 / FP8 / Ecosystem Quants:** NVIDIA `NVFP4`, OCP `MXFP4`, `MXFP8`, `FP8 E4M3`, `Bonsai` ternary, multi-group `Compressed-Tensors` (`W8A16`, `W8A8`, `W4A16`, `FP8`, `NVFP4`), `bitsandbytes NF4/FP4`, `GPTQ-Int4`, and `AWQ-Int4`.

---

## Key User Features

- **Zero-Config `auto` Defaults:** Run `--model <path>` with no extra flags — BloodEngine automatically selects optimal KV precision (`INT8` on Metal, `FP8` / compact `INT4`/`FP4` on CUDA), bundled speculative drafters, and memory/SSD tiers.
- **Universal 5-Door HTTP/1.1 + SSE Server (`< 10 ms` bind):**
  - **OpenAI:** `/v1/chat/completions`, `/v1/completions`, stateful `/v1/responses` (`GET`/`DELETE`/`compact`), `/v1/models`, `/v1/embeddings`, `/v1/images/generations`, `/v1/images/edits`, `/v1/videos`, `/v1/audio/transcriptions`, `/v1/audio/speech`
  - **Anthropic:** `/v1/messages` (including reasoning/thinking blocks, tool use & `stop_sequence`) and `/v1/messages/count_tokens`
  - **Ollama:** `/api/chat`, `/api/generate`, `/api/embed`, `/api/tags`, `/api/ps`, `/api/show`, `/api/version`
  - **Diagnostics & Extensions:** `/v1/rerank`, `/v1/decisions`, `/tokenize`, `/detokenize`, `/metrics`, `/health`
- **Production Serving & Agent Features:**
  - **Concurrent Continuous Batching (`C=1..16` HTTP / `B=1..64` GPU)** with Keep-Alive, batched SpecDec, and multi-tenant prefix sharing.
  - **Real GPU `logprobs` & `top_logprobs`** (including streaming SSE chunks, vocabularies up to 524K).
  - **Full Tool Calling & Reasoning Support:** Declared `tools`, `tool_choice` (`none`/`auto`/`required`/`any`/named/`allowed_tools`), multi-turn tool history, incremental tool SSE streaming, thinking-strip prefix cache immunity, and fenced code-block `</think>` protection.
  - **Structured Outputs & Complete Samplers:** Strict JSON Schema decoding (`$ref`, `minLength`/`maxLength`/`minimum`/`maximum`, enums, required properties) plus `DRY`, `XTC`, `TFS`, `min_p`, `typical_p`, `top_k`, `top_p`, repetition/frequency/presence penalties, `n > 1`, and automatic `generation_config.json` loading.
- **10M Context, Persistent SSD Prefix Caching & Advisory Offloading:**
  - Long-context scaling up to **10M tokens** with automatic multi-turn RAM/SSD prefix caching and zero OS page-cache bloat.
  - **3-Tier VRAM / RAM / SSD MoE Offloading & Large Conditional-Memory Streaming (`Engram` / `PLE`)** — memory estimators are strictly **advisory** and never refuse to load a model.
- **Adaptive Speculative Decoding (`0-ULP` Exact):** Auto-detects bundled `DFlash2`, `DFly2`, `DSpark`, `MTP`, `Eagle-3`, and copy drafters with dynamic runtime draft depth and token-exact greedy output.

---

## Quickstart

### 1. Install Blood `v0.0.30` & Build BloodEngine

> **Linux prerequisite:** `blood test` and `blood build` require **Clang 18+** in `PATH` (`clang --version`); without it, native tests are reported as `refused`.

```sh
# Install Blood v0.0.30 toolchain
curl -fsSL https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.sh | sh
export PATH="$HOME/.blood/bin:$PATH"

# Verify workspace (363/363 tests, 0 lint findings) and build the CLI
blood check
blood lint
blood test --show-output
blood build bloodengine.cli.main -o ./bloodengine
```

### 2. Build Native GPU Backends

```sh
# Apple Silicon Metal (M1–M5 Max/Ultra)
./scripts/build_metal_aot.sh

# NVIDIA CUDA 13+ — DGX Spark (GB10 sm_121a) only (fastest build, ~4× faster compile)
cmake -S native/cuda -B native/cuda/build \
  -DBE_SPARK_ARCHS="121a" \
  -DBE_BUILD_BLACKWELL=OFF
cmake --build native/cuda/build -j

# NVIDIA CUDA 13+ — Full multi-target (DGX Spark + Blackwell GB300 / B300 / B200 / RTX PRO 6000)
cmake -S native/cuda -B native/cuda/build \
  -DBE_SPARK_ARCHS="121a" \
  -DBE_BLACKWELL_ARCHS="100a;103a;103f;120a"
cmake --build native/cuda/build -j

# One desktop card only (GeForce RTX 50 series, sm_120a)
cmake -S native/cuda -B native/cuda/build -DBE_SPARK_ARCHS="120a" -DBE_BLACKWELL_ARCHS="120a"
cmake --build native/cuda/build -j
```

`run` and `serve` load the engine from `libbloodengine_cuda_spark.so` on every CUDA card, not only on a DGX Spark. `libbloodengine_cuda_blackwell.so` holds kernels for it and has to stay in the same folder.

### 3. Run or Serve Any Model

```sh
# Probe hardware, inspect any .gguf / safetensors model, or run self-test
./bloodengine discover
./bloodengine inspect /path/to/model
./bloodengine selftest

# One-shot inference (standalone .gguf or safetensors directory, zero extra flags needed)
./bloodengine run --model /path/to/model.gguf --prompt "Summarize quantum error correction in 5 bullets."

# Launch the 5-Door OpenAI / Anthropic / Ollama server with persistent SSD prefix caching
./bloodengine serve \
  --model /path/to/Qwen4-35B-A3B-JANGHT2.3 \
  --port 8080 \
  --prefix-cache ssd \
  --prefix-cache-dir /var/cache/bloodengine-kv \
  --prefix-cache-gb 16
```

See [`docs/CLI-FLAGS.md`](docs/CLI-FLAGS.md) for the complete CLI and environment-variable reference, [`docs/FORMATS-AND-MODELS.md`](docs/FORMATS-AND-MODELS.md) for supported formats, and [`docs/ROADMAP.md`](docs/ROADMAP.md) for milestone tracking.

---

## Authors & Credits

- **Jinho "Eric" Jang** (장진호) — GitHub [`@jjang-ai`](https://github.com/jjang-ai) · X [`@dealignai`](https://x.com/dealignai)
- **Blackwellboy** — GitHub [`@Blackwellboy`](https://github.com/Blackwellboy)

```bibtex
@software{bloodengine2026,
  title   = {BloodEngine: Native Hardware-First LLM and Omnimodal Inference Written in Blood},
  author  = {Jang, Jinho and Blackwellboy},
  year    = {2026},
  url     = {https://github.com/jjang-ai/bloodengine},
  note    = {Apple Silicon Metal, NVIDIA DGX Spark GB10, and NVIDIA Blackwell GB300/B300/RTX PRO 6000}
}
```

---

## License, Attribution & Provenance

BloodEngine is released under the **MIT License with Mandatory Attribution & Provenance Terms** — see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md).

> [!IMPORTANT]
> **Mandatory Attribution & Anti-Misappropriation Notice:** You are free to use, modify, benchmark, and redistribute BloodEngine in source or binary form, **strictly provided** that all copies, forks, wrappers, ports, or translations (including kernel or codec ports across Blood, C/C++, Rust, Python, CUDA/PTX/SASS, and Metal Shading Language) retain [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md) intact and display clear, prominent attribution to **BloodEngine** and its original authors — **Jinho "Eric" Jang (`@jjang-ai` / `@dealignai`)** and **Blackwellboy (`@Blackwellboy`)** — with a link to [`https://github.com/jjang-ai/bloodengine`](https://github.com/jjang-ai/bloodengine). Stripping copyright headers, obscuring provenance, or presenting BloodEngine's GPU kernels, `JANG`/`JANGH`/`JANGT`/`JANGHT` codecs, speculative decoding pipelines, or runtime subsystems as uncredited third-party original work constitutes a material breach that automatically terminates all rights granted under [`LICENSE`](LICENSE).
