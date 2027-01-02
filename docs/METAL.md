# Engine 1: Apple Silicon Metal (`pkg/metal`)

## Target Silicon & Physical Ceilings

| Silicon | GPU Family | Cores | Spec Peak BW | Effective `BW_eff` | Matrix Engine | Critical Limits |
|---|---|---:|---:|---:|---|---|
| M1–M2 Max / Ultra | Apple7 / Apple8 (`g13`/`g14`) | 32–76 | 400–800 GB/s | ~325–650 GB/s | Metal 3 `simdgroup_matrix` | 32 KiB TG SRAM; M1 lacks native BF16 MMA |
| M3–M4 Pro / Max | Apple9 / Apple9+ (`g15`/`g16`) | 20–40 | 273–546 GB/s | ~225–450 GB/s | Metal 3 `simdgroup_matrix` | Dynamic Caching (regs + TG + L1 share pool); NO NAX |
| M5 Base / Pro / Max | Apple10 (`g17*`) | 10–40 | 153–614.4 GB/s | ~125–504 GB/s | Metal 4 NAX/MPP (`g17p` excluded) | `~2x` INT8/UINT2b NAX TOPS vs BF16 |
| M5 Ultra | Apple10 (`g17d`) | 80 | 1,228.8 GB/s | ~1,000 GB/s | Metal 4 NAX/MPP | Dual-die UltraFusion `~26 us` serial dispatch barrier |

## Implemented Today (Live-Verified on Apple M5 Max)

- **Native Objective-C + Metal bridge** (`pkg/metal/native/metal_bridge.m`) compiled directly by Blood's FFI pipeline (`frameworks: ["Metal", "Foundation"]`) with runtime MSL compilation (`newLibraryWithSource`).
- **Optional upstream `ml-explore/mlx-c` bridge** (`pkg/metal/native/mlxc_bridge.c` + `pkg/metal/mlxc.blood`) loading `libmlxc.dylib` dynamically via `dlopen` when installed, with clean standalone fallback.
- **Exact Metal 4 NAX detection:** Enforces `macos >= 26.2 && gpu_gen >= (arch.ends_with("p") ? 18 : 17)` so non-NAX Apple GPUs (M1–M4 and `g17p`) never silently execute invalid NAX dispatches.
- **Mac Default `Q8_0` (`INT8`) KV Cache:** `be_q8_kv_quantize` + zero-dequant `be_q8_sdpa_decode` verified live against CPU FP64 at odd `seq_len = 137` (`GQA 8:2`, `head_dim = 128`).
- **Live GPU compute kernels verified against CPU FP64 at unaligned shapes (21 live Metal kernels):**
  - Core ops: `be_rmsnorm_f32`, `be_layernorm_f32`, `be_gemv_f32`, `be_swiglu_f32`, `be_rope_f32` (NeoX + Interleaved + YaRN + partial RoPE), GPU argmax (`be_m_argmax_f32`).
  - Quantized GEMV codecs: MLX-style `qmv_fast` (`2 SGs × 4 rows/SG` for `2/4/6/8-bit`, `2 SGs × 2 rows/SG` for `3/5-bit`, branchless factored SIMD `float4` unpackers, `ctz(gs)` bit-shift, normalizing `BF16`, `F16`, and `F32` `.scales`/`.biases`), `GPTQ-Int4`, `AWQ-Int4`, `Compressed-Tensors W8A16` (`.weight_packed` zero-repack), `128×128` Block & Per-Channel `FP8 E4M3`, `JANGH 3-bit H32`, `JANGT 2.5 bpw H128`, `OCP MXFP4`, `NVIDIA NVFP4`, `EXL3 MUL1 H128`, and **11 native GGUF types (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `IQ4_NL`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`)** + fused `Gate+Up+Act`.
  - Hybrid SSM, Single-CommandBuffer Sparse MoE & Direct I/O: `GDN` (Qwen3.5 Gated DeltaNet + fused Q-gate), `ShortConv` (LFM2/2.5), `Mamba-2 SSD`, Zero-Host-Sync GPU-resident 3D `switch_mlp` & packed `experts.*` Sparse MoE (`be_m_moe_route_topk` + `be_m_moe_gate_up_act_affine`/`_bf16` + `be_m_moe_down_weighted_affine`/`_bf16`), fused `be_m_add_rmsnorm`, Metal 3 `simdgroup_half8x8 -> float8x8` (`BF_MMA=0`), Hardware Metal 4.0 M5 NAX cooperative `execution_simdgroups<8>` (`bit_exact_err=0`, measured live **`52.73 BF16 TFLOPS`** and **`28.71 INT8 TOPS`** on M5 Max 40c), persistent `F_NOCACHE` FD cache (`pread` zero-copy into `MTLResourceStorageModeShared`), and macOS `F_NOCACHE` O(1) oldest-cache SSD evictor (`be_ssd_cache.h`).
- **Live Multi-Family & Multi-Quant End-to-End Inference Verified on Apple M5 Max (`Q8_0` INT8 KV default):**
  - **33B Dense:** `Nanbeige4.3-33B-JANG_4D` (33B 52L mixed 4/5/6/8-bit, `20.20 GB`): **`23.15 tok/s`** (`467.6 GB/s` sustained = `76%` peak BW, `1.56 s` zero-copy `F_NOCACHE` load).
  - **Hybrid, MLA & Sparse MoE:** `mlx-community/LFM2-8B-A1B-4bit` (24L ShortConv + GQA + 32E top-4 3D `switch_mlp` Sparse MoE, `4.37 GB`): **`279.32 tok/s`** (`467 ms` load); `mlx-community/OLMoE-1B-7B-0125-Instruct-4bit` (64E top-8 Sparse MoE, `3.63 GB`): **`267.20 tok/s`** (`614 ms` load); `mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx` (27L Multi-Head Latent Attention `MLA` + `YaRN` RoPE + 64E top-6 + 2 Shared Experts, `8.23 GB`): **`139.69 tok/s`** (`814 ms` load); `LFM2-350M` ShortConv (`471.4 tok/s`); `Qwen3.5-0.8B` Hybrid GDN (`185.7 tok/s`).
  - **Microscaled FP4 (`NVFP4` & `MXFP4`), `bitsandbytes NF4`, `EXL3`, & `Prism Hadamard Bonsai 2-bit`:** `unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit` (`NF4` nested double-quant) **`306.26 tok/s`**; `Yi30/Llama-3.2-1B-Instruct-MXFP4-llmc` (Compressed-Tensors `OCP MXFP4`) **`297.50 tok/s`** (`78 ms` load); `abnormalmapstudio/Qwen3-0.6B-mxfp4-mlx` (MLX `OCP MXFP4`) **`294.68 tok/s`** (`38 ms` load); `blockblockblock/Qwen2.5-0.5B-Instruct-exl3-4.0bpw` (`EXL3 MCG H128`) **`278.31 tok/s`**; `mgoin/Qwen3-0.6B-NVFP4` (Compressed-Tensors `NVFP4`) **`267.78 tok/s`** (`78 ms` load); `mlx-community/Qwen3.5-4B-nvfp4` (MLX `NVFP4` + Hybrid GDN, `2.21 GB`) **`114.60 tok/s`** (`161 ms` load); `prism-ml/Ternary-Bonsai-2-4B-mlx-2bit` (`Prism Hadamard 2-bit` `FWHT-512` + `.signs` + Hybrid GDN, `1.12 GB`) **`111.92 tok/s`** (`125 ms` load).
  - **Multi-Family (`Llama-3.2`, `Qwen3`, `Granite 3.3`, `Phi-4-mini`, `Gemma-3`):** `mlx-community/Llama-3.2-1B-Instruct-4bit` (**`353.31 tok/s`**, `85 ms` load, 32/32 bit-identical to CUDA!), `RedHatAI/Llama-3.2-1B-Instruct-FP8-dynamic` (**`198.71 tok/s`**, 32/32 bit-identical to CUDA!), `mlx-community/Qwen3-0.6B` `4-bit` (**`293.88 tok/s`**) / `6-bit` (**`276.73 tok/s`**) / `8-bit` (**`262.90 tok/s`**) / `Block-FP8` (**`216.38 tok/s`**, 32/32 bit-identical to CUDA!), `mlx-community/granite-3.3-2b-instruct-4bit` (**`173.30 tok/s`**, 32/32 bit-identical across Metal `Q8_0` and CUDA `FP8`/`TQ4`/`BF16` KV!), `mlx-community/Phi-4-mini-instruct-4bit` (**`139.82 tok/s`**, 32/32 bit-identical to CUDA!), and `Gemma-3-1B` (`148.0 tok/s`).
  - **GPTQ / AWQ / W8A16 / 11-Type GGUF:** `Qwen2.5-0.5B-GPTQ-Int4` (**`337.45 tok/s`**), `Qwen2.5-0.5B-AWQ` (**`331.22 tok/s`**), `Qwen2.5-0.5B-quantized.w8a16` (**`316.96 tok/s`**, `62 ms` load), `Qwen2.5-0.5B-GGUF` `Q4_K_M` (**`268.8 tok/s`**) / `Q5_0` (**`244.4 tok/s`**), and `Llama-3.2-1B-GGUF` (`IQ4_NL` `158.9 tok/s`, `Q4_1` `155.5 tok/s`, `Q2_K` `199.8 tok/s`, `Q3_K_M` `184.9 tok/s`, `Q6_K` `182.5 tok/s`).
  - **Native Multi-Quant Diffusion & 3D Video Engine (`native/metal/metal_diffusion.mm` -> `be_metal_diffusion`, Metal 3 `simdgroup_half8x8 -> float8x8`, `8.25 KiB` TG SRAM, `BF_MMA = 0`):**
    - **`FLUX.2-Klein-4B` (`256×256`, 4 steps, `txt2img` & `edit`):** `303–348 ms` 27L Qwen3 Text Encoder, `141 ms` `AutoencoderKLFlux2` 2D VAE Encode, `228–246 ms` VAE Decode, and `381.5–394.8 ms/step` DiT across `MFLUX-Q8` (`3.83 GB`), `FP8 E4M3` (`3.61 GB`, **`39.25 dB` PSNR / `0.99991` cosine** vs `MFLUX-Q8` in `edit`), `TorchAO INT8` (`3.77 GB`, **`49.53 dB` PSNR / `0.99999` cosine** vs `MFLUX-Q8` in `edit`), and `MFLUX-Q4` (`2.03 GB`, `25.91 dB` PSNR).
    - **`Wan 2.1 T2V 1.3B` (`5×128×128` RGB video, 4 steps):** `441–466 ms` 24L `UMT5-XXL` `FP8` Text Encoder, `106.5–110.6 ms/step` 30-block `WanDiT`, and **`253.6–255.4 ms`** `WanVAE3D` 3D Causal Video VAE Decode across `Native BF16` (`2.68 GB`, `temp_corr=0.9678`), `Native FP8 E4M3` (`1.38 GB`, **`24.20 dB` PSNR / `0.9787` cosine** vs `BF16`), `Symmetric INT8 W8A16` (`1.38 GB`, **`30.50 dB` PSNR / `0.9948` cosine** vs `BF16`), and `MFLUX-Q4` (`0.80 GB`).
- **Cross-OS buildability:** Non-macOS hosts link `native/metal_stub.c` cleanly so Linux CI checks and tests the full workspace.

## Full Engine Design Laws (Milestones M1–M5)

### 1. Metal 3 (`M1–M4`) vs Metal 4 NAX (`M5 Max/Ultra`) Architecture & INT8 Acceleration Laws

Apple Silicon spans two fundamentally different matrix architectures that MUST have distinct, silicon-calibrated kernel paths:

- **M5 / M5 Pro / M5 Max / M5 Ultra (`applegpu_g17*`, Metal 4 NAX/MPP — `g17p` excluded!):**
  - Dedicated **Neural Accelerator (NAX)** units deliver **`~2×` higher `INT8 × INT8 -> INT32` / `UINT2b` TOPS than BF16** (`~51–60.5 TF/s` sustained on M5 Max 40c).
  - **M5 `INT8 × INT8 -> INT32` NAX Calibration Law:**
    - **WINNERS (default ON for M5 NAX prefill):** Quantized formats that amortize multiple `BK=64` INT8 MMAs per FP32 rescale win decisively — **`JANGH` (`2.50×`)**, **`GGUF TQ1_0` (`2.5–4.05×`)**, **`GGUF Q8_0` (`2.0–3.0×`)**, **`GGUF Q6_K` (`1.3–2.35×`)**, **`GGUF Q4_K` (`1.15–2.10×`)**, and **`Affine gs=128` / ragged `N`**.
    - **STAY ON BF16/HALF NAX (opt-in INT8 override):** Formats rescaling every `BK=64` step (e.g., `Affine gs=64` MoE where rescale overhead cancels INT8 ALU savings) or sensitive to INT8 draft-acceptance shifts (`JANGT` where `bn128` BF16/half NAX ties prefill while preserving higher SpecDec acceptance) remain on BF16/half NAX by default.
  - **1-Pass `SHD` NAX Sparse Attention & 3D-Grid Grouped Projections:** Keep TG SRAM `<= 9–11 KiB` (`16H × 32K × 128D/SG`, single-read Q4 KV in registers, pure-register online softmax) and collapse per-layer grouped matmuls into 3D grids (`960 -> 40` dispatches).
  - **Never mix custom MPP NAX dispatches inside per-layer small-batch (`S = 1..16`) decode/verify loops:** interleaving Metal 3 and custom MPP pipelines incurs `~60 µs/layer` in hardware pipeline-switch overhead. Use pure Metal 3 (`uint2` + `simdgroup_matrix` + `vec<T,4>`) for `S = 1..16` and reserve custom MPP NAX for prefill (`S >= 32`) and single-shot readout heads.
- **M1 / M2 / M3 / M4 (`Apple7–Apple9+`, Metal 3 — NO NAX hardware; validated under `emulate_no_nax = true`):**
  - **Strict Metal 3 AIR Invariants:** Zero `bfloat` MMA (`BF_MMA == 0` — M1 lacks native BF16 MMA; always use `simdgroup_half8x8 -> float8x8`!), zero stack allocas (`ALLOCA_ARRAY == 0`), and `<= 16 KiB` TG SRAM (M1–M2 32 KiB TG SRAM / M3–M4 Dynamic Caching).
  - **M1–M4 Sorted MoE Prefill:** Double-buffered (`BM=16/32`) and single-buffered (`BM=64`) `simdgroup_half8x8 -> float8x8` kernels with in-register power-of-two dynamic exponent scaling (`1.15–1.60×` faster than scalar fallback!).
  - **M1–M4 Attention & Sparse Indexer:**
    - Zero-copy Split-PE (`BD_PE=64`) FlashAttention-2 eliminates padded `d=256` `assemble_k_pe`/`unpad` round-trips on MLA models.
    - Dedicated `bd=512` `BQ=8/16` FlashAttention-2 (`3.3–6.6×` faster than serial decode prefill on Gemma-4 global attention).
    - Shared `denseIndexK` cache gives **`13.9×` faster prefill & `16.0×` faster decode** on sparse MLA indexers on M1–M4; keep `64H/TG` `Gathered` F32 `bk16` sparse attention default on M1–M4 (faster than `8H/TG` M3 fused attention).
  - **Bank-conflict-free TG tiles:** Pad `BK = 64` BF16/FP16 tiles to `BK_PAD = 72` (`+8` elements) and avoid runtime-indexed `simd_shuffle`.

### 2. Dual-Die UltraFusion Dispatch Collapse
- On M5 Ultra (80 cores, >1,000 GB/s), naive per-op dispatch hits a `~26 µs` cross-die barrier wall. Collapse serial dispatches to `< 200` per cycle via fused QKV+indexer projections, 2-launch fused shared-expert SwiGLU, 4-launch counting-sort MoE, fused mHC mixers, and pre-cast BF16 quant metadata.

### 3. Unified Memory Loader & Zero-Copy Alignment
- Load weights via parallel `pread` + `F_NOCACHE` into packed Metal arenas with `MTLResourceStorageModeShared` and explicit `MTLResidencySet` — avoiding `mmap` page-fault jitter and duplicate copies.
- Flag unaligned `U32`/`I32`/`F32` safetensors offsets (`offset % 4 != 0`) during inspection (`pkg/formats/safetensors.blood`).
- Support tiered SSD routed-expert offloading (`GPU hot set -> Host RAM tier -> NVMe pread F_NOCACHE`) bit-exact with resident weights.

### 4. MFlashKV & Compact KV
- Support `BF16`, `Q8_0`, `FP8 E4M3`, and `FP4`/MLA KV caches with zero-dequant tile reads and 4K-block delta SSD prefix cache restore.
- Split long prefill command buffers cleanly (`~250 ms` ceiling) to stay well clear of macOS GPU watchdog timeouts while maintaining zero-bubble wave pipelining (immediate flush on layer 0 + 4-layer async waves).

## Building for iOS (arm64 static library)

The native Metal engine also builds as an iOS arm64 static library that exposes the same C ABI v2 (`be_engine_v2_*`):

```sh
./scripts/build_metal_ios_lib.sh [--out native/metal/build/libbloodengine_metal_ios.a]
```

- Requires Xcode with the iPhoneOS SDK (`xcrun --sdk iphoneos`). Compiles `native/metal/metal_engine.mm` with `clang++ -std=c++17 -O2 -fobjc-arc -DBLOODENGINE_METAL_LIB -target arm64-apple-ios17.4`, then archives it with `libtool -static`.
- **Use `-O2` (the script does).** At `-O0` engine creation crashes on iOS with `SIGBUS` ("Thread stack size exceeded"): the engine worker is a `std::thread` and iOS secondary threads default to a 512 KB stack.
- First on-device check (iPhone 12, A14 / Apple GPU family 7, iOS 27.2): Qwen3-0.6B Q4_K_M GGUF, `max_context` 2048, greedy, spec off, prefix cache off. Decode 46.6-48.6 tok/s over a 97-token answer (six runs), prefill 0.14-0.19 s warm (0.71 s for the first request after launch), maximum sampled process footprint 232.8 MB, KV 126 MiB. Two short prompts match the Mac on the `BE_EMULATE_NO_NAX=1` path token for token; the longer answer diverges at token 3 on a near-tie and is deterministic per device. Link with `-lc++`. Tested on iOS 27.2 only, not the deployment target iOS 17.4.
- Not in this repo yet: the app-side bridge/export layer and on-device tokenization. No Blood package builds for `--target ios-arm64 --emit staticlib` yet because packages expose no `@export` functions, and `package.blood` has no `ios:` link section.
- The native Metal code guards iOS 18+ and iOS 26+ API use by deployment availability. The arm64 iOS 17.4 target builds without availability warnings with the iPhoneOS 27.3 SDK; this is build coverage, not on-device validation of older iOS releases.
