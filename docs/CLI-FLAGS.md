# BloodEngine Standardized CLI & Runtime Configuration Contract

All three BloodEngine backends — **Metal** (`pkg/metal`), **CUDA Spark** (`pkg/cuda_spark` / `1×–4× GB10`), and **CUDA Blackwell** (`pkg/cuda_blackwell` / `GB300`, `B300`, `B200`, `RTX PRO 6000`) — share ONE canonical set of user-facing flags, environment overrides, and `auto` defaults so workflows are 100% seamless across Apple Silicon Macs, DGX Spark clusters, and datacenter Blackwell nodes.

---

## 1. Zero-Config `auto` Defaults (Seamless Out of the Box)

Running `bloodengine run --model <path>` or `bloodengine serve --model <path>` with **zero extra flags** automatically selects optimal hardware-verified defaults:

| Setting | Canonical Flag | `auto` Default Behavior |
|---|---|---|
| **KV Cache Precision** | `--kv-cache <auto\|fp8\|int8\|bf16\|tq4\|fp4>` | **CUDA Spark / Blackwell:** `fp8` (`E4M3` g32; `fp4` paged MLA when context > VRAM). **Apple Metal:** `int8` (`Q8_0`). |
| **Speculative Decoding** | `--spec <auto\|off\|dflash2\|dfly2\|dspark\|mtp\|ngram\|sam>` | Auto-detects bundled `<model>/dflash2`, `<model>/dfly2`, `<model>/dspark`, or native `MTP` weights, paired with Rule-0 Adaptive depth & `SkeletonSam` (`--draft-k 0` = adaptive, never hard-capped). |
| **Expert Offloading (Strata)** | `--expert-offload <auto\|off\|ram\|ssd>` | `off` when weights fit comfortably in VRAM/UMA; `auto` engages 3-tier W-TinyLFU/GDSF + `LookaheadRouter` + `io_uring` `O_DIRECT` SSD streaming automatically when total model weights exceed available GPU memory. A Qwen4 GGUF on an NVIDIA card keeps its experts in normal memory instead, see [the expert cache](EXPERT-CACHE-TEST.md). |
| **SSD Prefix Cache** | `--prefix-cache <auto\|ram\|ssd\|off>` | Enabled in RAM (`< 0.5 ms` exact replay + thinking-strip & inline-reminder immunity); spills 4K-delta `O_DIRECT` chains to `--prefix-cache-dir` whenever configured (O(1) oldest-entry eviction bounded by `--prefix-cache-gb`). |
| **Engram / PLE Placement** | `--engram <auto\|vram\|ram\|ssd\|off>` | Automatically negotiates VRAM/RAM residency vs `512 B` `STATX_DIOALIGN` `io_uring` SSD streaming based on live `MemAvailable` (never refuses to load). |
| **Continuous Batching** | `--max-batch <N>` | Dynamic ragged-KV batching (`B = 1..64`) with solo-to-batch handoff (`< 110 ms`) and batched SpecDec. |
| **Prefill Chunking** | `--prefill-chunk <auto\|N>` | `2048` (`1×` Spark), `4096` (`2×` Spark), `8192` (`4×` Spark / datacenter Blackwell), or SLC-tiled chunk on Metal. |
| **Direct I/O & Fast-Pages** | `--direct-io <on\|off>`, `--fast-pages <auto\|on\|off>` | `on` (`O_DIRECT` / `F_NOCACHE` = `0 MiB` page-cache bloat); `fast-pages=on` on GB10 UMA (`+10–12%` sustained BW, zero root). |
| **Graph Execution** | `--cuda-graph <on\|off>` | `on` across `TP = 1, 2, 3, 4` for decode, verify, and speculative drafters. |

### Model sampling defaults in HTTP serving

When serving a standalone GGUF (or a model directory using its embedded GGUF tokenizer),
BloodEngine imports the optional `general.sampling.temp`, `top_p`, `min_p`, `top_k`,
and `penalty_repeat` metadata (all under `general.sampling.`). Unsupported values
are ignored individually using the same validation as HTTP requests; this does not
change valid metadata or invalidate the tokenizer. Explicit request parameters take
precedence over `generation_config.json` sidecar defaults, then embedded GGUF defaults,
then server defaults. Model directories with their own tokenizer use their existing
generation-config loading path. To compare decoding across checkpoint formats,
explicitly specify both temperature and repetition penalty (and the other sampling
parameters); temperature zero alone does not disable repetition penalties.

---

## 2. Canonical Flag Table (Shared Across `bloodengine` CLI & Native Backend CLIs)

### Model, Context & Serving
| Canonical Flag | Legacy Alias | Values / Default | Meaning |
|---|---|---|---|
| `--model <path>` | — | directory or `.gguf` | Model directory (`config.json` + `.safetensors`) or `.gguf` file |
| `--max-context <N>` | `--max-seq` | integer (`auto` / `32768` / `1048576`) | Maximum KV context window |
| `--kv-cache <mode>` | `--kv` | `auto\|fp8\|int8\|bf16\|tq4\|fp4` | KV cache storage format. On CUDA, Qwen2 and Qwen2.5 always use `bf16` in place of `fp8`; don't pick `tq4` or `fp4` for them, their answers come out garbled |
| `--weights <mode>` | `--bf12` | `auto\|native\|bf12\|mxfp8\|nvfp4` | Runtime weight packing (`bf12` = lossless 1.5 B/param BF16) |
| `--vision <mode>` | `--vision` (bool) | `auto\|on\|off` | Enable/disable multimodal vision tower (`auto` loads if present, 0% text tax) |
| `--prefill-chunk <N>` | — | `auto` or `256` to `32768` | Prompt tokens read per pass on CUDA (`2048`/`4096`/`8192`); larger needs more memory. Not read by `run` and `serve` on Metal and Vulkan yet |

### Expert Offloading (Strata 3-Tier VRAM / RAM / SSD)
| Canonical Flag | Env Override | Values / Default | Meaning |
|---|---|---|---|
| `--expert-offload <mode>` | `BE_EXPERT_OFFLOAD` | `auto\|off\|ram\|ssd` | MoE expert offloading tier policy (advisory — never refuses load) |
| `--expert-ram-gb <G>` | `BE_EXPERT_RAM_GB` | float (`auto`) | Pinned host-RAM W-TinyLFU/GDSF budget for MoE experts |
| `--expert-ssd-dir <dir>` | `BE_EXPERT_SSD_DIR` | path | Direct-I/O NVMe directory for cold MoE expert shards |
| `--expert-lookahead <on\|off>` | `BE_EXPERT_LOOKAHEAD` | `on` | Enable `LookaheadRouter` + `PrefillSsdAhead` layer-ahead prefetch |

### SSD Prefix Caching (Terminal-Wait 4K-Delta O(1) Eviction)
| Canonical Flag | Legacy Alias | Values / Default | Meaning |
|---|---|---|---|
| `--prefix-cache <mode>` | — | `auto\|ram\|ssd\|off` | Prefix cache residency mode |
| `--prefix-cache-dir <dir>` | `--ssd-cache-dir` | path | Bounded O(1) oldest-entry evicting SSD prefix cache directory |
| `--prefix-cache-gb <G>` | `--ssd-cache-mb` (`MiB`) | float (`4.0` GiB default) | Disk quota for SSD prefix cache (`O_DIRECT` / `F_NOCACHE` + 4K-delta slab recycling) |
| `--prefix-file <path>` | `--ssd-prefix` | path | Explicit single-session prefix checkpoint save/restore file |

### Engram & PLE Conditional Memory
| Canonical Flag | Legacy Alias | Values / Default | Meaning |
|---|---|---|---|
| `--engram <mode>` | `--engram-vram` (`vram`) | `auto\|vram\|ram\|ssd\|off` | Placement for Engram N-gram tables (`auto` uses `MemAvailable` guard) |
| `--engram-dir <dir>` | — | path | Directory containing Engram shards (`512 B` `STATX_DIOALIGN` `io_uring`) |
| `--engram-ram-gb <G>` | `BE_ENGRAM_RAM_GB` | float (`auto`) | Chunked 64-way LRU RAM cache budget for SSD Engram |
| `--ple <mode>` | — | `auto\|vram\|ssd` | Per-Layer Embeddings placement (`*-ple-*.gguf` / sidecar shards) |

### Speculative Decoding (Rule-0 Adaptive)
| Canonical Flag | Legacy Alias | Values / Default | Meaning |
|---|---|---|---|
| `--spec <mode>` | `--spec 0\|1` | `auto\|off\|on\|dflash2\|dfly2\|dspark\|mtp\|ngram\|sam` | Speculative decoding lane (`auto` = Rule-0 adaptive across detected drafter + SAM; note: Spark `serve` drafts on greedy `temperature: 0` requests by default while sampled `temperature > 0` requests use GPU certified batched sampling) |
| `--draft-dir <dir>` | — | path | Explicit drafter directory (`auto` checks `<model>/dflash2`, `dfly2`, `dspark`) |
| `--draft-k <N>` | — | `0` (adaptive) or `1..32` | Starting/fixed draft depth (`0` = Rule-0 adaptive, never hard-capped) |
| `--spec-parity` | — | bool | Verify strict `0-ULP` greedy parity (`AR == SpecDec`, `diff=-1`) |

### HTTP Server & Browser CORS (`bloodengine serve`)
| Canonical Flag | Legacy Alias | Values / Default | Meaning |
|---|---|---|---|
| `--host <addr>` | — | `127.0.0.1` | Bind address for the 5-door HTTP/1.1 + SSE server |
| `--port <P>` | — | `8000` | Listen port for HTTP/SSE endpoints |
| `--allow-non-loopback` | — | bool | Answer other machines too; without it they get `403`, also with `--host 0.0.0.0` |
| `--api-key <key>` | — | any text | Clients must send this key. Use it together with `--allow-non-loopback` |
| `--allowed-origin <origin>` | — | repeatable (default: browser `Origin` headers refused with `403` for drive-by CSRF safety) | Permit cross-origin browser UI requests from `<origin>` (pass `--allowed-origin http://127.0.0.1:8899` or `--allowed-origin null` for local `file://` chat pages) |

### Continuous Batching & Multi-Node Distributed Topology (`1× / 2× / 4×` Spark & Datacenter)
| Canonical Flag | Legacy Alias | Values / Default | Meaning |
|---|---|---|---|
| `--max-batch <N>` | `--batch`, `--max-conc` | `1..64` (default `1` CLI / `16` serve) | Maximum concurrent sequences in continuous batcher |
| `--tp <W>` | — | `1\|2\|3\|4\|8` | Tensor-parallel world size |
| `--dcp <D>` | — | `1\|2\|4` | Distributed Context Parallelism (zero-duplication sharded MLA KV) |
| `--rank <R>` | — | `0..W-1` | Local rank in distributed group |
| `--peer <host>` | — | IP/hostname | Rank-0 rendezvous host for ConnectX-7 RoCEv2 bootstrap |
| `--port <P>` | — | `29520` | Bootstrap TCP port |
| `--fabric <mode>` | — | `auto\|roce\|nvlink\|pcie` | Collective transport (`auto` pairs `/24` CX-7 RoCEv2 rails on Spark) |

### Low-Level Hardware, Memory & Profiling
| Canonical Flag | Legacy Alias | Values / Default | Meaning |
|---|---|---|---|
| `--direct-io <on\|off>` | `--dio 0\|1` | `on` | Zero-page-cache `O_DIRECT` / `F_NOCACHE` weight & cache I/O |
| `--cuda-graph <on\|off>` | `--graph 0\|1` | `on` | Capture & replay CUDA Graphs (`TP=1..4`, decode/verify/draft) |
| `--fast-pages <auto\|on\|off>` | `BE_FAST_PAGES` | `auto` (`on` on GB10 UMA) | Zero-root buddy-allocator fast-page decoy drain before weight load |
| `--profile-ms` | — | bool | Print exact per-component GPU event `ms` breakdown & kernel launches |
| `--replay` | — | bool | Run immediate second turn to verify prefix-cache TTFT & `0-ULP` replay parity |
| `--engine-lib <path>` | `--metal-dylib`, `--spark-so` | path (`$BLOODENGINE_ENGINE_LIB`) | Explicit shared engine library (`libbloodengine_metal.dylib`, `libbloodengine_cuda_spark.so` for every CUDA card; given `libbloodengine_cuda_blackwell.so`, the engine library next to it is used) |
| `--metal-aot <on\|off>` | — | `on` | Dual-target Metal 3.2 / Metal 4.0 AOT `.metallib` + `MTLBinaryArchive` cache (`< 2.5 ms` startup) |
| `--emulate-no-nax` | `BE_EMULATE_NO_NAX=1` | `off` | Force M1–M4 Metal 3.2 (`simdgroup_half8x8`) fallback path on M5 silicon |
| `--diffusion-bin <path>` | `BE_DIFFUSION_BIN` | path (auto-discovered) | Native GPU diffusion/video binary for `/v1/images/{generations,edits}` and `/v1/video/generations` |
| `--audio-bin <path>` | `BE_AUDIO_BIN` | path (auto-discovered) | Native GPU STT binary for `/v1/audio/{transcriptions,translations}` |
| `--tts-bin <path>` | `BE_TTS_BIN` | path (auto-discovered) | Native GPU TTS binary for `/v1/audio/{speech,voice/turn}` |
| `--decision-bin <path>` | `BE_DECISION_BIN` | path (auto-discovered) | Native GPU encoder/classifier binary for `/v1/decisions` |

---

## 3. Rules for All Contributors & Backend Engineers

1. **Same flag name everywhere:** Never introduce a Metal-only or CUDA-only flag name for a shared concept (KV cache, expert offloading, SSD prefix cache, Engram/PLE, batching, SpecDec, profiling). Add it here first, support it identically in `pkg/cli` and every native backend CLI, and keep legacy aliases working.
2. **Advisory memory only:** Offloading and quota flags (`--expert-offload`, `--expert-ram-gb`, `--prefix-cache-gb`, `--engram-ram-gb`) guide placement and eviction; they must NEVER refuse to load a model.
3. **Rule-0 adaptive ownership:** `--draft-k` may seed or override depth for testing, but `--spec auto` / `--draft-k 0` always lets Rule-0 Adaptive own depth and verify width dynamically at runtime.
