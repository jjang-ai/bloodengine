# BloodEngine Contributor Guide

## Architecture & Scope

BloodEngine is a native LLM and omnimodal inference engine written in Blood (`v0.0.30+`) with four dedicated native GPU backends behind a clean-room C11 FFI boundary (`native/include/bloodengine_abi.h`):

1. **Metal (`pkg/metal`)** — Apple Silicon M1–M5 Max/Ultra (Metal 3 + Metal 4 NAX/MPP).
2. **CUDA Spark (`pkg/cuda_spark` + `native/cuda/spark`)** — NVIDIA DGX Spark GB10 (`sm_121a`/`sm_121f`) UMA + ConnectX-7 RoCEv2 + `io_uring` `O_DIRECT`.
3. **CUDA Blackwell (`pkg/cuda_blackwell` + `native/cuda/blackwell`)** — NVIDIA DGX Station GB300 (`sm_103a`), B300 / HGX B300 (`sm_103a`), B200 (`sm_100a`), RTX PRO 6000 Blackwell & RTX 50 series (`sm_120a`).
4. **Vulkan (`pkg/vulkan` + `native/vulkan`)** — AMD Radeon, Intel Arc, older NVIDIA (RTX 20–40 / RTX A / Quadro), and Android (Termux).

## Non-Negotiable Engineering Rules

- **Blood owns the engine:** Core types, format detection, model planning, native state, prefix caching, Rule-0 speculative scheduling, continuous batching, tokenization/trie scanning, and API/SSE serving live in Blood packages under `pkg/`. Native C/Objective-C/Metal/CUDA code stays strictly behind the `extern service` boundary.
- **No fabricated claims:** Clearly distinguish live-verified hardware kernels from backend scaffolding or planned milestones. Never report compilation or stubs as working model execution.
- **Advisory memory only:** Heuristics and memory estimators may warn and guide weight placement (VRAM / HostMapped / NVLink-C2C / SSD), but must never refuse to load a model.
- **Rule-0 adaptive speculation:** Adaptive owns draft depth / verify width at runtime. Bundle hints may only seed starting depth; never hard-cap the ladder.
- **Test the hard shapes:** Always test odd, unaligned sizes (e.g. `137`, `317`, `1025`, `4097` tokens; non-multiple-of-32/64 matrix dimensions) against CPU FP64 exact references, and verify partial prefix cache hits alongside full hits.
- **Zero-spill CUDA & Metal 3 parity:** Every shipping CUDA kernel must compile with `-Werror=all-warnings` and `0` stack frame / `0` register spills across its target SM architectures. Every Apple Metal 4 NAX kernel must keep a verified Metal 3 (`M1–M4`) path.
- **Measurement discipline:** Performance claims require `>= 3` probes at fixed conditions, warmup discarded, median reported, and clock-matched thermal-safe A/B comparisons.
- **Contributor credit & release hygiene:** Always credit external issue reporters and PR authors in commit trailers (e.g. `Fixes #N. Reported by @user.`), issue/PR closing comments, and beta/stable release notes.
- **Keep internal research & TODOs strictly private:** Never commit internal speedup TODO backlogs (`docs/todo/`), cross-engine research notes, private hostnames/IPs, or custom profiling/xray tooling into the public repository; keep them strictly under `~/.bloodengine-private/` and `~/wiki/` (`chmod 700`).
- **Website, contributors & multi-registry packaging:** Follow [`website/README.md`](website/README.md) and [`packaging/README.md`](packaging/README.md). Keep `/` and `README.md` concise (full benchmark tables belong in [`docs/RESULTS.md`](docs/RESULTS.md)), keep `/bloodengine` anchored in `.gitignore`, keep `scripts/install.sh` POSIX `/bin/sh` (`dash`-safe), keep all contributor avatars first-party under `website/static/assets/avatars/` (strict CSP), and verify `python3 website/build.py --out website/dist --check` before committing site changes.

- **Blood performance & zero-alloc discipline:** Follow [docs/BLOOD-PERFORMANCE.md](docs/BLOOD-PERFORMANCE.md) (`let raw: [u8] = s` before byte loops, `@budget(max_heap_allocs: 0)` test wrappers on hot paths, `provide { std.mem.Arena }` scratch, `@derive(std.SoA)` for hot tables, `@align(128)` / `CachePadded` atomics, `linear struct` GPU/DMA handles, and `defer keep(buf)` pinning across async FFI).
- **Extreme capabilities contract:** Preserve every requirement in [docs/EXTREME-TRAITS.md](docs/EXTREME-TRAITS.md) — per-tool-call terminal-wait 4K-delta SSD prefix caching, thinking-strip immunity & VL media skip, `B=1..64` continuous batching & batched SpecDec, all 6 SpecDec lanes (`DFlash2`/`DFly2`/`DSpark`/`LiLiCorr`/`MTP`/`Eagle-3` + `SkeletonSam` + zero-ramp prewarm + `Y-Tree` + planar/proxy heads), Strata 3-tier W-TinyLFU/GDSF SSD expert offloading with `LookaheadRouter` & `gpu_resolve`, and full omnimodal scope (VL, timed video, ASR/TTS audio, FLUX/FIBO image gen, Wan/H3 video gen, embedders/classifiers).

## Verification Gate

Run before every commit:

```sh
blood check
blood lint
blood test --show-output
blood build bloodengine.cli.main -o /tmp/bloodengine-check && rm -f /tmp/bloodengine-check
```
