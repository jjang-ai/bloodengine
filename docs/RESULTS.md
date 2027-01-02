# BloodEngine Verified Hardware Results

> All numbers below are **live hardware measurements** (median of >= 3 probes after warmup, greedy token-exact `0-ULP` parity verified). Work-in-progress multi-node sweeps and early Vulkan speed tracks are labeled explicitly.
> To run reproducible benchmarks on your own machine, see [`docs/BENCHMARK.md`](BENCHMARK.md) (`python3 scripts/benchmark.py`).

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/chart-throughput-scaling-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/chart-throughput-scaling-light.svg">
  <img alt="Live Decode Throughput — Standard AR vs Speculative Decoding across DGX Spark and Apple M5 Max" src="assets/chart-throughput-scaling-dark.svg" width="100%">
</picture>
</div>

---

## 1. NVIDIA DGX Spark GB10 (`1× / 2× / 3× / 4×` Switchless Cluster)

| Model | Format | Nodes | Cold Prefill | Standard Decode | SpecDec (`0-ULP`) | Notes |
|---|---|---:|---:|---:|---:|---|
| **`Muse-Glimmer-1.5-30B`** | `JANGH2` | `4×` | **`5,914 tok/s`** | `55.7 tok/s` | **`408.8 tok/s`** (`DFlash2`) | `7.3×` SpecDec speedup |
| **`Muse-Glimmer-1.5-30B`** | `JANG_4M` | `4×` | **`5,900 tok/s`** | `39.3 tok/s` | **`339.6 tok/s`** (`DFlash2`) | `B=16` `223.0 tok/s` · `4×` SSD cache `28.5 ms` |
| **`Muse-Glimmer-1.5-30B`** | `JANGH2` | `1×` | **`2,282 tok/s`** | `18.9–19.6 tok/s` | **`189.8 tok/s`** (`DFlash2`) | `11.9 GB` resident · `50L` vision tower supported |
| **`LFM2.5-8B-A1B`** (`32E` MoE) | `GGUF Q4_K_M` | `1×` | **`3,666 tok/s`** | `151.2 tok/s` | **`155.6 tok/s`** | `16.5×` prefill acceleration |
| **`Hy4.1-Flash`** (`512E` MoE) | `NVFP4` + `119 GB` Engram | `2×` | **`4,826 tok/s`** | `37.6 tok/s` | **`95.3 tok/s`** (`DFly2.1`) | `20.8 s` parallel load · `2.5×` SpecDec |
| **`Qwen4-35B-A3B`** (`256E` Hybrid) | `JANGHT2.3` / `GGUF` / `EXL3` | `1×` | **`2,930 tok/s`** | `62.3–72.1 tok/s` | **`75.6–97.7 tok/s`** (`MTP`) | Quad-format verified (`UD-IQ2_M` `72.1` AR / `97.7` MTP) |
| **`Ling-3.3-Flash`** (`512E` Hybrid) | `JANGT1.5` | `3×` | **`953 tok/s`** | `20.7 tok/s` | **`56.7 tok/s`** (`DSpark`) | Switchless 3-node open chain (no switch required) |
| **`Muse-Glimmer-1.5-30B`** | `GGUF UD-Q4_K_XL` / `EXL3 4.0` | `2×` | **`3,809` / `3,588`** | `24.9` / `19.5 tok/s` | **`42.8 tok/s`** (`1×` GGUF) | `1.96×–2.01×` 2-node scaling · bit-exact across formats |
| **`DeepSeek-V4.1-Flash`** (`384E`) | `JANGHT1.4` + `190 GB` SSD | `1×` | **`1,405 tok/s`** | `22.5–34.0 tok/s` | **`38.8–54.0 tok/s`** (`DSpark`) | Live `190 GB` NVMe streaming (`0.04 MB` OS page-cache delta) |
| **`Mistral-5-Nano-95B-A7B`** | Strata `24 GB` NVMe | `1×` | **`2,306 tok/s`** | `25.5 tok/s` | **`34.6–46.9 tok/s`** (`MTP`) | `99.6%` of full-VRAM speed via 3-tier Strata SSD offload |

*Additional wired frontier models (kernel-verified on live GB10 hardware; full multi-node sweeps in progress):* **`Kimi-K3.1-Pro`** (`896E`, up to **`117.8×` Q8 / `92.1×` Q6** prefill speedup, `51/51` live tests pass, Strata 406 GB on 128 GB Spark with `0.38 MB` page delta) and **`GLM-5.4`** (`33/33` live tests pass).

---

## 2. Apple Silicon Metal (`Apple M5 Max`, 40-Core GPU · Full M1–M4 Parity · `0.67 ms` Startup)

| Model | Format | Cold Prefill | Standard Decode | SpecDec (`0-ULP`) | Highlights & M1–M4 Parity |
|---|---|---:|---:|---:|---|
| **`Qwen3-VL-2B`** (Vision-Language) | `4-bit` | — | — | **`388.2 tok/s`** | **`390.9 tok/s`** on Metal 3.2 · multimodal cache parity |
| **`OLMoE-1B-7B`** (`64E` MoE) | `GGUF Q4_K_M` | **`6,906 tok/s`** | **`342.7 tok/s`** | — | `60–140×` faster GGUF MoE prefill across all 21 block formats |
| **`MiniCPM5-2B`** | `MLX` / `GGUF Q8_0` | **`12,606 tok/s`** | `141.6–180.0 tok/s` | **`305.0 tok/s`** (`449.9` CLI) | `B=8` `748.4 tok/s` · `80,703 tok/s` warm prefix · `208.0 tok/s` M3.2 |
| **`LFM2.5-24B-A2B`** (`64E` MoE) | `JANGH2` | — | `186.4 tok/s` | **`259.6 tok/s`** | `177.2 tok/s` on Metal 3.2 |
| **`DeepSeek-V2-Lite`** (`64E` MLA) | `4-bit` | **`4,008 tok/s`** | **`216.2 tok/s`** | — | **`2.11×`** faster 32K MLA decode · `B=8` `526.8 tok/s` |
| **`Gemma-4-E2B-it`** (Audio-LM) | `MXFP4` / `4-bit` | **`8,654 tok/s`** | **`201.3 tok/s`** | — | Native speech transcription at **`164.3×` RTFx** (`21.9 ms`) |
| **`Qwen4-35B-A3B`** (`256E` Hybrid) | `JANG_6M` / `JANGHT2.3` | **`5,596 tok/s`** | `103.2–112.6 tok/s` | **`166.7–202.6 tok/s`** (`DFlash2`) | **`23.5 ms`** warm SSD TTFT · `24,806 tok/s` warm prefix |
| **`Qwen3-4B`** (I-Quants) | `GGUF IQ4_XS` | **`5,550 tok/s`** | **`135.8 tok/s`** | — | **`43.5×`** M3.2 `IQ4_XS` & **`20×`** M3.2 `IQ3_XS` speedup |
| **`Gemma-4-26B-A4B`** (`128E` MoE) | `OCP MXFP4` | **`2,196 tok/s`** | **`132.2 tok/s`** | — | `B=4` `211.1` / `B=8` `294.8 tok/s` · **`132.5 tok/s`** on Metal 3.2 |
| **`Qwen3.5-4B`** / **`Qwen3-4B`** | `NVFP4` / `MXFP8` / `EXL3` | **`7,205` / `7,970` / `5,782`** | **`158.0` / `104.9` / `79.3`** | — | **`2.11×`** faster EXL3 decode (**`412 GB/s`** sustained) |
| **`Bonsai-2.5-27B`** (`1.75b`) | Ternary26 NAX | **`935–1,250 tok/s`** | **`37.8 tok/s`** | `48/48` MTP parity | `4.98×` NAX prefill speedup vs Metal 3 |
| **`Nanbeige4.3-33B`** (Looped) | `JANG_4D` | — | `22.7 tok/s` | **`41.4 tok/s`** | `1.82×` SpecDec speedup on looped attention |

*Warm 16-turn pure-SSD prefix caching achieves up to **`56,258 tok/s`** effective prefill with **`0.04 ms`** client save latency and **`0.0 MiB`** RAM growth across 50+ turns.*

---

## 3. NVIDIA Blackwell (`DGX Station GB300`, `RTX PRO 6000`, `RTX 50 Series`)

All **`5,452`** multi-architecture Blackwell CUDA kernel builds compile cleanly with zero warnings / zero spills, and **`20 / 20`** live hardware verification suites pass on both GPUs:

| Hardware Benchmark | `DGX Station GB300` (HBM3e) | `RTX PRO 6000 Blackwell` (96 GB GDDR7) |
|---|---|---|
| **Sustained BF16 Memory Bandwidth** | **`5,784 GB/s`** (`34.8 µs`) | **`1,585.8 GB/s`** (**`88.5%`** physical peak) |
| **Hardware Block-Scaled Compute** | Live `20/20` verified | **`144.7 TFLOP/s`** (`NVFP4`) · **`99.6 TFLOP/s`** (`MXFP8`) |
| **Compact 4-Bit Output Head (`M=4`)** | Live `0-ULP` verified | **`69.4 µs`** (**`2.48×`** faster than BF16) |
| **Routed MoE Prefill (`2,048` routes)** | **`119.4 µs`** | **`196.1 µs`** (**`2.71×`** speedup) |
| **Long-Context Attention (`4,097` tok)** | **`45.3 µs`** | **`41.4 µs`** |
| **Decode & MTP Parity (`256` tokens)** | **`44.1 µs`** (`0-ULP` exact) | **`38.1 µs`** (`0-ULP` exact) |

Community live Blackwell serving reports also verify desktop cards: **RTX 5090**, **RTX 5080** (`~84 tok/s` on `Qwen4-35B-A3B` EXL3 16 GB, #241), **RTX 5080 Laptop**, **RTX 5070 Ti** (WSL2, #235), **RTX 5060 Ti** (#229), and **RTX 5060 8 GB** (Debian 13, #261).

---

## 4. Vulkan Engine (Community Real-Card Verification)

> Honest status: Vulkan is correctness-first today (supports safetensors + dense Qwen3 `Q8_0` and `Q4_K_M` GGUF). Active `V5` shader speedups are tracked in [`docs/ROADMAP.md`](ROADMAP.md) and [`docs/VULKAN.md`](VULKAN.md).

| Real Hardware Tested | OS & Driver | Verified Scope | Community Issue / PR |
|---|---|---|---|
| **AMD Radeon RX 7900 XTX** | Windows 11 (VS + MinGW) | All ops + `Qwen2.5-0.5B` + `Qwen3-0.6B` exact | #178 (`@ywageeh`) |
| **AMD Radeon RX 9060 XT (16 GB)** | Windows 11 | All native Vulkan checks + llama.cpp baseline | #255, #256 (`@qybyt`) |
| **Intel Arc 140T (Arrow Lake-P)** | Ubuntu 26.04 Linux | All ops + `Qwen2` + `Qwen3-1.7B` server checks | #201 / PR #234 (`@Gavinbombay`) |
| **AMD BC-250 & NVIDIA RTX A4500** | Linux (Mesa / NVIDIA) | All ops + `Qwen2` exact parity | #157 (`@stamsam`) |
| **NVIDIA Quadro RTX 4000** | Windows 11 | All Vulkan checks + llama.cpp baseline | #198, #225 (`@Kostastakis`) |
| **NVIDIA GeForce RTX 3060 (12 GB)** | Windows 11 (driver 617.14) | All ops + full model checks; V5 co-op matrix / long-context figures | #409, #206 (`@saatvik-viniak`) |
| **Samsung Galaxy S23 Ultra (Adreno 740)** | Android 16 (Termux) | First mobile Vulkan model execution | #242, #243 (`@mdobro`) |

---

## 5. Omnimodal Benchmarks (Image, Video, Speech, TTS & Embeddings)

| Modality | Live Models & Speeds |
|---|---|
| **Image Generation & Editing** | **`FLUX.2-Klein-4B`**: **`57.6 ms/step`** (`256²`) / **`143.7 ms/step`** (`512²`, M5) / `240.2 ms/step` (Spark); **`Z-Image-Turbo`**: **`82.0 ms/step`**; **`28–39×`** faster `MFLUX-Q4` load; also **`FLUX.1`**, **`FLUX.3`**, **`Qwen-Image`/`Edit`**, **`Ideogram-4`**, **`ERNIE-Image`** |
| **3D Video Generation (T2V & I2V)** | **`Wan 2.1`** (`1.3B` / `14B`): **`24.2 ms/step`** (`9×128²`) / **`129.2 ms/step`** (`5×640×384`, M5) / **`49.2 ms/step`** (Spark); T2V, I2V, long-video, LoRA |
| **Speech Recognition (STT)** | **`Moonshine-Tiny`**: **`323.7×` RTFx**; **`Parakeet-TDT 0.6B v3`**: **`197.8×`** (Metal) / **`39.0×`** (Spark); **`Gemma-4` Audio**: **`164.3×`**; **`Whisper-Small`**: **`49.4×`**; **`Whisper-Large-v3-Turbo`** (`3.92×` encoder) |
| **Streaming TTS** | **`Kokoro-82M`** (`24 kHz`): **`55.3–63.7×` RTFx** streaming (EN & KR) |
| **Embeddings, Rerankers & Decision** | **`BGE-small-en-v1.5`**: **`152,759 tok/s`**; **`DeBERTa-v3-base`**: **`73,526 tok/s`**; **`ModernBERT-base`**: **`39,962 tok/s`**; **`AIguard-PII`**: **`22,175 tok/s`**; **`BGE-reranker-v2-m3`**, **`Qwen3-Embedding/Reranker`**, **System One Decision** |

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/chart-silicon-efficiency-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/chart-silicon-efficiency-light.svg">
  <img alt="Silicon Bandwidth Utilization and Omnimodal Real-Time Speeds" src="assets/chart-silicon-efficiency-dark.svg" width="100%">
</picture>
</div>
