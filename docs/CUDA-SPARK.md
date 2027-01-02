# Engine 2: NVIDIA DGX Spark GB10 (`pkg/cuda_spark` + `native/cuda/spark`)

## Target Silicon & Physical Ceilings

| Parameter | NVIDIA DGX Spark (`GB10`, `sm_121a` / `sm_121f`) |
|---|---|
| Compute Architecture | Blackwell `sm_121a` / `sm_121f` (48 SMs, 32-lane warps, 65,536 regs/SM) |
| Shared Memory / L2 | `99 KiB` opt-in SMEM/SM, `24 MiB` L2 (`~1,000 GB/s` STREAM) |
| Unified Memory | `128 GiB` coherent LPDDR5X UMA (`273.1 GB/s` peak, `~235 GB/s` effective) |
| Tensor Core Peaks | `124.2 TF` HMMA BF16 · `247.1 TF` QMMA/QMMA.SF FP8/MXFP8 · `493.7 TF` OMMA.SF NVFP4 · `125 TOPS` IMMA INT8 |
| Multi-Node Fabric | Dual-rail / quad-rail ConnectX-7 200GbE/400GbE switchless RoCEv2 (`400 Gbps` 2× / `800 Gbps` 4×) |
| Architectural Constraints | No `tcgen05`/TMEM/DSMEM clusters; no GPUDirect RDMA (`cuMemGdrSupport=0`) |

## Implemented Today

- **Runtime-loaded CUDA Driver bridge (`pkg/cuda_spark/native/spark_bridge.c`):** Uses `dlopen("libcuda.so.1")` on Linux to probe GB10 (`sm_121`) SM count, UMA size, live clock MHz, and delegates compute to `libbloodengine_cuda_spark.so` when built. Compiles and passes tests cleanly on macOS and CPU-only CI.
- **GB10 hardware-physics rules encoded directly in Blood (`pkg/cuda_spark/spark.blood`):**
  - `select_gb10_regime` (`M <= 8` `L1::no_allocate` streaming GEMV/BF12, `M = 9..16` `BM=16, BN=64` TC verify, `M >= 16/32` Blackwell PTX MMA).
  - `gb10_should_use_moe_tc` (`avg_routes_per_active_expert >= 4`).
  - `gb10_use_max_l1_carveout` (strictly `static_smem <= 1024 B && dynamic_smem == 0`).
  - `gb10_allow_graph_side_stream` (strictly `R <= 8`).
  - `gb10_pad_lpddr5x_stride` (`+512 B` padding whenever stride is a multiple of `4096 B`).
  - `gb10_clock_latched` (detects the Linux `rtcsync` 611 MHz / 12.5 W clock latch).
  - `plan_spark_cluster` (`1×` UMA, `2×` dual-rail 400 Gbps RoCEv2, `4×` switchless 2-hop 800 Gbps RoCEv2 + optional `DCP=4`).
- **Native CUDA kernel, inference engine & I/O foundation (`native/cuda/spark/` + `native/cuda/common/be_quant_math.cuh`):**
  - **Zero-warning, zero-stack-frame, zero-spill (`STL_LDL = 0`, `1,203 / 1,203` kernels SASS clean, `174` TC MMA, `718 / 718` strict PDL clean)** `sm_121a` kernels across **6 Modular Frontier Runtimes** (`Qwen4-35B`, `Hy4.1-Flash`, `Ling-3.3-Flash`, `DeepSeek-V4.1-1214`, `GLM-5.4`, `Kimi-K3.1-Pro`) + unified generic engine: 4-warp SMEM-tiled `64×64` `NVFP4 OMMA.SF` & `MXFP8 QMMA.SF`, `BF16 L1::no_allocate` GEMV (`260.94 GB/s`), Lossless `BF12` GEMV (`357.35 GB/s` eff.), unified `M=1..16` `0-ULP` DP4A `Q8-g64` Affine & `JANGH2` (`spark_dp4a_decode.cuh`, 2 CTAs/SM at `MB=16` with `0` spills), native compressed GPU `MAT_EXL3` (`spark_exl3_gguf.cuh`), unified `M=1..16` DP4A GGUF + Expert-Grouped FP8 TC GGUF MoE Prefill, `FP8 E4M3` / `BF16` / `TQ4` KV caches, ragged continuous batching (`B=1..16`), Distributed CUDA Graphs across `TP=1/2/3/4`, 8-band Cauchy-Schwarz Certified Shortlist LM Head (`spark_fast_verify.cuh`), and native multi-lane SpecDec (`DFlash2`, `DFly2.1`+SAM, `DSpark`, Native `MTP`).
  - **Live GB10 Frontier & Multi-Quant Silicon Matrix (`FP8 E4M3` KV + Distributed CUDA Graphs + 3-Probe Medians, `0-ULP` Parity):**
    - **`Hy4.1-Flash-Cyber-NVFP4` (`L=42`, `512E` LatentMoE + `119 GiB` Engram + `DFly2.1`+SAM + DP-Prefill, `20.8 s` parallel load):** `2×` (`TP2_DIRECT`, Partial-RAM `[0,1,0,1]` `3-Sub` Graph) AR **`37.59 tok/s`**, `DFly2.1`+SAM Code **`73.62–85.51`**, Struct **`95.33 tok/s`** (`2.54×`), Cold PF `M=2048/4096` **`4,126` / `4,826 tok/s`**; `1×` (NVMe Engram) AR **`22.49 tok/s`**, `DFly2.1`+SAM Prose/Code/Struct **`29.36` / `37.96` / `50.94–57.29 tok/s`**, Cold PF `M=2048` **`2,299 tok/s`** (`71/71` `0-ULP` PASS; `JANGH2` & `JANG_4M` also live-verified).
    - **`DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT1.4` (`L=40`, `384E` + live `190 GiB` NVMe `io_uring` Engram + `BM=64` FlashMLA + Blackwell MXFP4 `mma.m16n8k64.mxf4` MoE + Native 3L `DSpark`):** `1×` AR **`21.44 tok/s`** (`3-Sub`, `+32.1%`; `22.51` `1-Graph`), `pos=2048` **`20.83 tok/s`**, Cold PF `M=2048` **`1,333.3 tok/s`** (`2.53×`), Native 3L `DSpark` English/Code/Odd-137 **`30.79` / `38.81` (`1.82×`) / `29.70 tok/s`** (`0-ULP` PASS).
    - **`Ling-3.3-Flash` (`L=72`, `512E` 63L KDA + 9L MLA + Native 3L `DSpark`, `JANGT1.5`):** `3×` Switchless Open-Chain (`TP3_OPEN_CHAIN`, `35.56 GB/rank`, zero switch) Cold PF `M=2048` **`952.9 tok/s`** (`2.03×`), AR **`20.66 tok/s`** (`2.19×`), `DSpark` English/Code/Struct **`26.90` / `56.74` (`2.75×`, `98.1%` acc) / `51.73 tok/s`** (`0-ULP` PASS); `1×` AR **`9.44`** -> `DSpark` **`18.18 tok/s`** (`1.92×`).
    - **`Qwen4-35B-A3B` Quad-Format `0-ULP` MTP (`1×`):** `JANGHT2.3` **`62.32 -> 75.59`**, `JANG_4M` **`52.84 -> 71.17`**, `GGUF UD-Q4_K_M` **`45.92 tok/s`**, `EXL3 4.17bpw` (`4/4` `0-ULP` PASS).
    - **Live GB10 Kernel-Verified Wave 11 Frontier Runtimes (wired into `spark_engine.cu`, awaiting full multi-node checkpoint runs):** `GLM-5.4` (`glm_loop` 78L->106 eff., `30/30` kernels `0` spills, `33/33` FP64/Law-7 PASS) & `Kimi-K3.1-Pro` (`kimi_k31` 93L `896E`, `42/42` kernels `0` spills, `51/51` FP64/Law-7 PASS).
    - **30B Triple-Quant Beat-All Matrix (`Muse-Glimmer-1.5-30B`, `24/24`–`64/64` token-identical across JANG + GGUF + EXL3):**
      * `JANG_4M` (`19.50 GB` 1×): `1× / 2× / 4×` AR **`11.94` / `21.57` / `39.25 tok/s`**, Cold PF **`2,268` / `4,131` / `5,900 tok/s`**, `DFlash2` **`134.10` / `128.41` / `339.60 tok/s`** (`0-ULP` exact).
      * `JANGH2` (`11.88 GB` 1×): `1× / 2× / 4×` AR **`18.88` / `32.60` / `55.72 tok/s`**, Cold PF **`2,282` / `4,098` / `5,914 tok/s`**, `DFlash2` **`189.84` / `145.42` / `408.76 tok/s`** (`0-ULP` exact).
      * `JANG_6M` & `JANG_2D-CRACK`: `6M` `1× / 2× / 4×` AR **`9.29` / `17.14` / `31.21 tok/s`**, `DFlash2` **`114.79` / `106.32` / `307.45 tok/s`**, Cold PF **`2,189` / `4,059 tok/s`**; `2D-CRACK` `1× / 2× / 4×` AR **`17.21` / `29.70` / `49.63 tok/s`**, Cold PF **`2,321` / `4,138 tok/s`**.
      * `GGUF UD-Q4_K_XL` (`16.40 GB` 1× / `9.45 GB` 2×): `1× / 2×` AR **`13.07` / `24.94 tok/s`** (`1.91×` TP2), `1× / 2×` Cold PF **`1,942.3` / `3,808.9 tok/s`** (`1.96×` TP2), `1×` N-gram SpecDec **`42.78 tok/s`** (`3.27×`, `23/23` exact).
      * `EXL3 4.0bpw` (`15.51 GB` 1× / `9.64 GB` 2×, native compressed `.trellis` GPU): `1× / 2×` AR **`11.73` / `19.50 tok/s`**, `1× / 2×` Cold PF **`1,782.5` / `3,587.8 tok/s`** (`2.01×` TP2), `1×` N-gram SpecDec **`19.85 tok/s`** (`19/19` exact).
    - **Native GGUF MoE & Looped Models (`1× GB10`):** `LFM2.5-8B-A1B-Q4_K_M.gguf` (24L ShortConv + 32E top-4 MoE, `5.08 GB`) **`151.21 tok/s`** AR & **`3,666.2 tok/s`** Cold PF `M=2048` (`16.46×` speedup via Expert-Grouped FP8 TC Prefill!); `Nanbeige4.2-3B-Q4_K_M.gguf` (Looped `num_loops=2` = 44 eff. L, `3.18 GB`) **`47.77 tok/s`** AR & **`4,736.0 tok/s`** Cold PF `M=2048`.
    - **CUDA-Graph Quantized, MLA & Dense Sparse MoE:** `mlx-community/OLMoE-1B-7B-0125-Instruct-4bit` (64E top-8) **`217.80 tok/s`** (`TTFT 17.4 ms`); `mlx-community/LFM2-8B-A1B-4bit` (24L ShortConv + GQA + 32E top-4 3D `switch_mlp`) **`194.13 tok/s`** (`TTFT 25.8 ms`); `mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx` (27L Multi-Head Latent Attention `MLA` + `YaRN` RoPE + 64E top-6 + 2 Shared Experts, `8.23 GB`) **`112.13 tok/s`**; `allenai/OLMoE-1B-7B` `Lossless BF12` **`108.31 tok/s`**.
    - **Microscaled FP4 (`NVFP4` & `MXFP4`), `bitsandbytes NF4`, `EXL3` (`BF16`/`BF12`), & `Prism Hadamard Bonsai 2-bit`:** `unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit` (`NF4` nested double-quant) **`323.32 tok/s`**; `blockblockblock/Qwen2.5-0.5B-Instruct-exl3-4.0bpw` (`EXL3 MCG H128`) `BF16` **`195.33 tok/s`** -> **`Lossless BF12` `224.97 tok/s`** (`1.15×`, 32/32 bit-exact!); `abnormalmapstudio/Qwen3-0.6B-mxfp4-mlx` (MLX `OCP MXFP4`) **`177.38 tok/s`**; `mgoin/Qwen3-0.6B-NVFP4` (Compressed-Tensors `NVFP4`) **`172.05 tok/s`**; `Yi30/Llama-3.2-1B-Instruct-MXFP4-llmc` (Compressed-Tensors `OCP MXFP4`) **`119.84 tok/s`**; `prism-ml/Ternary-Bonsai-2-4B-mlx-2bit` (`Prism Hadamard 2-bit` `FWHT-512` + `.signs` + Hybrid GDN, `1.12 GB`) **`109.84 tok/s`**; `mlx-community/Qwen3.5-4B-nvfp4` (MLX `NVFP4` + Hybrid GDN) **`33.86 tok/s`**.
    - **Universal Codecs (`mlx-community`, `GPTQ`, `AWQ`, `W8A16`, `FP8`, `Lossless BF12`, `11-Type GGUF`):** `mlx-community/Qwen3-0.6B` `4-bit` **`323.97 tok/s`** / `6-bit` **`273.10 tok/s`** / `8-bit` **`238.51 tok/s`** / `Block-FP8` **`242.57 tok/s`**; `Qwen2.5-0.5B` `AWQ` **`283.83 tok/s`** / `GPTQ-Int4` **`282.96 tok/s`** / `W8A16` **`270.22 tok/s`** / `GGUF Q4_0` **`281.67 tok/s`** / `Q4_K_M` **`233.37 tok/s`** / `Q5_0` **`217.69 tok/s`**; `Llama-3.2-1B` `4-bit` **`240.35 tok/s`** / `Per-Channel FP8` **`143.51 tok/s`** / `GGUF Q2_K/Q3_K_M/IQ4_NL/Q4_1/Q6_K` **`77.3–122.5 tok/s`**; `IBM Granite 3.3-2B` `4-bit` **`115.72 tok/s`** (32/32 bit-identical across `FP8`, `TQ4`, `BF16`, and Metal `Q8_0` KV!) / `BF12` **`55.24 tok/s`** (`1.25×` over `BF16`); `Microsoft Phi-4-mini` `4-bit` **`86.62 tok/s`** (32/32 bit-identical to Metal!) / `BF12` **`36.42 tok/s`** (`1.24×` over `BF16`).
    - **Native Multi-Quant Diffusion & 3D Video Engine (`native/cuda/spark/spark_diffusion.cu` -> `be_diffusion_cli`, `0` warnings / `0` spills):**
      - **`FLUX.2-Klein-4B` (`256×256`, 4 steps, `txt2img` & `edit`):** `MFLUX-Q8` (`3.83 GB`, `254.6 ms/step` `txt2img`, `519.2 ms/step` `edit`), `FP8 E4M3` (`3.61 GB`, `243.9 ms/step`, **`39.37 dB` PSNR / `0.99991` cosine** vs `MFLUX-Q8` in `edit`), `TorchAO INT8` (`3.77 GB`, `244.0 ms/step`, **`50.06 dB` PSNR / `0.99999` cosine** vs `MFLUX-Q8` in `edit`), and `MFLUX-Q4` (`2.03 GB`, **`240.2 ms/step`** `txt2img`, `513.8 ms/step` `edit`, `25.85 dB` PSNR).
      - **`Wan 2.1 T2V 1.3B` (`5×128×128` RGB video, 4 steps, 24L `UMT5-XXL` `FP8` + `WanVAE3D`):** `Native BF16` (`2.68 GB`, **`49.2 ms/step`**, `364.6 ms` 3D VAE, `temp_corr=0.9677`), `Native FP8 E4M3` (`1.38 GB`, `67.3 ms/step`, `276.1 ms` 3D VAE, **`24.05 dB` PSNR / `0.9779` cosine** vs `BF16`), `Symmetric INT8 W8A16` (`1.38 GB`, `66.5 ms/step`, **`30.93 dB` PSNR / `0.9952` cosine** vs `BF16`), and `MFLUX-Q4` (`0.80 GB`, `65.7 ms/step`).
  - `spark_io_uring.c` + persistent `O_DIRECT` shard FD cache (`DioSliceCache`) + O(1) oldest-cache evicting SSD prefix cache (`be_ssd_cache.h`): `0.00 MiB` page-cache growth on 128 GiB UMA.
  - `spark_roce.cpp` + `spark_roce_kernels.cu`: live auto-paired dual-rail 400 Gbps ConnectX-7 RoCEv2 TP=2 (`15.9 us` @ 16 KiB BF16 AllReduce, `36.4 GB/s` @ 8 MiB, `1.64–1.68×` live 30B TP=2 decode scaling, `0-ULP` parity).
  - Direct Blood CLI end-to-end inference (`bloodengine run <model> <ids> [gen] [kv] [bf12]`) via `pkg/cuda_spark/native/spark_bridge.c` (`dlopen` `libbloodengine_cuda_spark.so`).

## Full Engine Design Laws (Milestones M1–M5)

### 1. Universal Fatbins, Zero-Spill & ARM64 `ptxas` Safety
- Compile with `-O3 -Xptxas=-v -Werror=all-warnings` targeting `sm_121a`/`sm_121f` (and `sm_86`/`sm_120f`/`compute_120` when shipping universal fatbins).
- Enforce `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` across every SASS entry.
- Index off base pointers (`((const uint4*)base)[(size_t)idx]`) rather than casting offset pointers (`(const uint4*)(ptr + off)`) to avoid ARM64 CUDA 13 `ptxas` upper-32-bit truncation errata.
- Pass batched pointer tables by value via `const __grid_constant__` and unpack scalar lane fields before inner loops/lambdas.

### 2. Bandwidth-Optimal Decode (`M <= 8`), Verify (`M = 9..16`), and Prefill (`M >= 16/32`)
- **`M <= 8` Decode:** Stream weights via `ld.global.nc.L1::no_allocate` to keep the 24 MiB L2 clean for activations, KV, and contiguous scale tables. Support lossless `BF12` packing (`1.5 B/param`) for BF16 decode at `M <= 8`.
- **`M = 9..16` SpecDec Verify:** Close the multi-row GEMV cliff using zero-spill `BM=16, BN=64` Tensor Core tiles across `GGUF`, `JANGH`, `JANGT`, `Bonsai`, `Affine`, `FP8`, `MXFP4`, `NVFP4`, and `EXL3`.
- **`M >= 16/32` Prefill:** 3-stage `cp.async` Blackwell PTX MMA (`OMMA.SF` NVFP4 `m16n8k64`, `QMMA.SF` MXFP8 `m16n8k32`, `IMMA` INT8 `m16n8k32`, `HMMA` BF16 `m16n8k16`, plus `BF16x2` exact F32 MoE routers).
- Unpack `E2M1`/`E4M3` directly into `__nv_bfloat162` (never `__half2`) to prevent BOS/sink overflow past `65,504`, and initialize BF16 masked softmax accumulators strictly to `-INFINITY`.

### 3. Linux UMA Zero-Page-Cache I/O (`io_uring` + `O_DIRECT`)
- On 128 GiB UMA, standard buffered reads fill Linux `Cached` page cache and starve CUDA memory.
- Load model weights, Pure-SSD prefix caches, Engram/PLE tables, and Strata-class SSD routed experts through 512 B-aligned `O_DIRECT` + multi-ring `io_uring` (`MAX_RINGS=8`, `IORING_REGISTER_BUFFERS`, `COOP_TASKRUN`, `15 s` timeout + `IORING_OP_ASYNC_CANCEL`) yielding `0.0 MiB` page-cache delta.
- Host setup requirement: disable `rtcsync` in `chrony.conf` and set `vm.compaction_proactiveness=0` to prevent `kcompactd` stalls and 611 MHz clock latches.

### 4. Multi-Spark Switchless ConnectX-7 RoCEv2 (`TP=2`, `TP=4`, `DCP=4`)
- Auto-pair `/24` subnet ConnectX-7 HCAs with `MTU 9000` (`active_mtu=4096`), single-rail low-latency AllReduce for small decode payloads (`<= 16 KiB` TP2 / `<= 128 KiB` TP4), and pipelined dual-rail MXFP8 `ReduceScatter` + `AllGather` for prefill.
- Keep zero-duplication `DCP=4` KV sharding and CUDA Graph capture over RoCEv2 segments with deterministic fixed-order rank reduction (`rank0 + rank1 + rank2 + rank3`) for 0-ULP greedy parity.
