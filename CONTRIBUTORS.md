# BloodEngine Community Contributors

Automatically updated on every tagged GitHub release. Co-owners **Jinho "Eric" Jang (`@jjang-ai`)** and **Blackwellboy (`@Blackwellboy`)** are credited in `README.md` and excluded here so community attributions stay front and center.

- **Community contributors:** 26
- **Merged community PRs:** 48
- **Hardware verification & audit reports:** 60
- **Latest release:** `v0.1.0-beta.6`
- **Interactive filterable view:** [https://bloodengine.ai/contributors/](https://bloodengine.ai/contributors/)

| Contributor | Contributions | Areas & Hardware | Highlights |
|---|---:|---|---|
| Michael Dobrowolski ([**@mdobro**](https://github.com/mdobro)) | 9 PRs, 10 reports | `Vulkan`, `Android`, `DGX Spark`, `Blackwell`, `Apple M1-M3` | First Android Vulkan verification (Galaxy S23 Ultra), native Windows NVIDIA build work, Apple M2 Pro & RTX 5070 Ti benchmarks, server smoke test, and Spark GGUF fixes. |
| [**@Gavinbombay**](https://github.com/Gavinbombay) | 10 PRs, 6 reports | `Vulkan`, `Intel Arc`, `Formats & Quant`, `Benchmarks & QA`, `Docs` | Intel Arc 140T Linux Vulkan verification, Vulkan V5 shader optimization roadmap, and Mesa lavapipe CI planning. |
| [**@stamsam**](https://github.com/stamsam) | 9 PRs, 6 reports | `Vulkan`, `AMD Radeon`, `Blackwell`, `Older NVIDIA`, `Serving & API` | Discrete Blackwell CUDA optimizations, toolkit discovery, AMD BC-250 & RTX A4500 Vulkan verification, pinned Qwen2 accuracy runner, and SSE benchmark timing fixes. |
| screenrot ([**@afterhours84**](https://github.com/afterhours84)) | 10 PRs, 1 report | `Vulkan`, `Serving & API`, `Formats & Quant`, `Tokenizer & Schema`, `SpecDec & Cache` | Vulkan GGUF Q4_K_M & Q8_0 weight loading, Responses API stability, GGUF tokenizer metadata, and strict JSON Schema validation. |
| [**@CuervoDoesIt**](https://github.com/CuervoDoesIt) | 2 PRs, 6 reports | `Vulkan`, `DGX Spark`, `Older NVIDIA`, `Windows`, `Serving & API` | RTX 4070 Laptop, DGX Spark GB10 — 2 merged PRs across Vulkan, DGX Spark, Older NVIDIA |
| [**@visorcraft**](https://github.com/visorcraft) | 2 PRs, 2 reports | `DGX Spark`, `Blackwell`, `Formats & Quant`, `SpecDec & Cache`, `Benchmarks & QA` | RTX PRO 6000 Blackwell Server Edition (96 GB) & RTX 5080 Laptop live testing plus MongrelKV saved-prompt RFC & benchmarks. |
| Konstantinos Arvanitakis ([**@Kostastakis**](https://github.com/Kostastakis)) | 1 PR, 3 reports | `Vulkan`, `Older NVIDIA`, `Windows`, `Formats & Quant`, `Benchmarks & QA` | Quadro RTX 4000 Windows Vulkan verification, llama.cpp baseline benchmarks, and empty safetensors tensor support (ComfyUI scaled_fp8). |
| [**@Captain-Tripps**](https://github.com/Captain-Tripps) | 1 PR, 2 reports | `Vulkan`, `Intel Arc`, `Docs` | record Intel Arc Pro B70 passing Vulkan checks |
| [**@ywageeh**](https://github.com/ywageeh) | 1 PR, 2 reports | `Vulkan`, `AMD Radeon`, `Windows`, `Benchmarks & QA` | AMD RX 7900 XTX Windows Vulkan verification and Qwen4 GDN linear-attention Vulkan shaders with FP64 parity tests. |
| [**@chris-wozniczek**](https://github.com/chris-wozniczek) | 1 PR, 1 report | `Apple M1-M3`, `Serving & API`, `SpecDec & Cache`, `Benchmarks & QA` | Shared cross-machine benchmark runner (T6) and Apple Metal GGUF multimodal architecture preservation. |
| [**@yamanara**](https://github.com/yamanara) | 1 PR, 1 report | `DGX Spark`, `Serving & API`, `Formats & Quant` | DGX Spark GB10 — selftest also finds the library through BLOODENGINE_ENGINE_LIB |
| [**@AccurateTLM13**](https://github.com/AccurateTLM13) | 2 reports | `Vulkan`, `Older NVIDIA`, `Windows` | RTX 2060 (Turing), Windows 11 — Vulkan shader and model checks pass |
| [**@clara-knight**](https://github.com/clara-knight) | 2 reports | `Vulkan`, `AMD Radeon`, `Blackwell`, `Serving & API`, `Benchmarks & QA` | AMD RX 580, RTX 5060 — [V9]: RX 580 8GB, Debian Linux |
| [**@DecentralizedDaddy**](https://github.com/DecentralizedDaddy) | 2 reports | `Blackwell`, `Formats & Quant` | RTX 5080 & RTX 5060 Ti multi-GPU Blackwell testing and Qwen4-35B EXL3 decode verification on 16 GB VRAM. |
| [**@Defilan**](https://github.com/Defilan) | 2 reports | `Vulkan`, `AMD Radeon`, `Serving & API` | AMD Strix Halo, AMD Radeon 8060S — run, serve, and A4 app checks on AMD Strix Halo (Radeon 8060S), Ubuntu 26.04 Linux |
| [**@qybyt**](https://github.com/qybyt) | 2 reports | `Vulkan`, `AMD Radeon`, `Windows`, `Benchmarks & QA` | AMD Radeon RX 9060 XT (16 GB) Windows 11 native Vulkan verification and llama.cpp baseline benchmarks. |
| [**@scottleimroth**](https://github.com/scottleimroth) | 2 reports | `DGX Spark`, `Serving & API`, `Benchmarks & QA` | DGX Spark GB10 24-hour soak testing and third-party client application compatibility reports. |
| [**@boxabirds**](https://github.com/boxabirds) | 1 PR | `Serving & API`, `Benchmarks & QA` | cold prefill floor and sampled drafting ratio (serve-level) |
| [**@AJaeger74**](https://github.com/AJaeger74) | 1 report | `Blackwell`, `Formats & Quant` | RTX 5090 (sm_120a): GGUF path lacks GDN layer detection + ssm_* tensor mapping for hybrid MoE models |
| [**@arjun921**](https://github.com/arjun921) | 1 report | `Apple M5`, `Benchmarks & QA` | T5: Qwen4-35B-A3B on Apple M5 Max (128 GB), macOS 27.2.1 |
| [**@drufus**](https://github.com/drufus) | 1 report | `DGX Spark`, `Formats & Quant` | DGX Spark GB10 — Muse Glimmer 1.5 30B NVFP4 on DGX Spark: 6 to 9 tok/s with DFlash2, vLLM gets 73 to 87 on the same files |
| [**@DylanMartinLSC**](https://github.com/DylanMartinLSC) | 1 report | `Vulkan`, `AMD Radeon`, `Older NVIDIA`, `Windows` | NVIDIA GeForce RTX 3090 24 GB (+ AMD Radeon iGPU), Windows 11 |
| [**@ExileAI**](https://github.com/ExileAI) | 1 report | `DGX Spark`, `Serving & API`, `Benchmarks & QA` | First independent live DGX Spark (GB10) build, selftest, and serving verification report driving Spark build & CORS docs. |
| Jan-Stefan Janetzky ([**@GottZ**](https://github.com/GottZ)) | 1 report | `Serving & API`, `Security & Audit` | Fail-closed HTTP protocol & security audit (#65) and C ABI v2 logprobs contract verification. |
| [**@smfworks**](https://github.com/smfworks) | 1 report | `DGX Spark`, `Benchmarks & QA` | DGX Spark GB10 — [T6]: NVIDIA DGX Spark (GB10), Ubuntu 24.04 |
| Austin ([**@TrickRiggin**](https://github.com/TrickRiggin)) | 1 report | `DGX Spark`, `SpecDec & Cache` | DGX Spark exact-retry prompt & first-prediction reuse investigation and PR. |

---

Want to test BloodEngine on your GPU or claim a task? See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`docs/ROADMAP.md`](docs/ROADMAP.md), or run `python3 scripts/contribute.py`.
