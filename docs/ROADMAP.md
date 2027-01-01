# BloodEngine Roadmap

What is left to build, most important first. Checked against `main` at `f023519` on 1 January 2027.

**Status:** `open` = free to take · `part` = some of it is in `main`, the line says what is missing · `busy` = someone is on it, ask in an issue before you start.
**Needs:** `any` = any computer, no GPU · `mac` = Apple Silicon · `spark` = DGX Spark · `bw` = RTX 50, RTX PRO or other Blackwell card · `vk` = AMD, Intel or older NVIDIA card with a Vulkan driver.

## Take a job

1. Pick a line and open an issue with its number (for example `V3`), so two people don't do the same work. Bigger jobs: agree on the shape there first.
2. Work on your own fork, one job per pull request. The rules and the checks to run are in [`AGENTS.md`](../AGENTS.md).
3. Fixes come with a test that fails without them. Speed changes come with before and after figures from the same machine and prompt, median of 3 or more.
4. Testing counts as much as code. A report with hardware, model, exact command and full output is a finished job.
5. Keep this file true: a pull request that finishes a line also moves it to [Done](#done).

**First jobs, no GPU code:** `A1` `A2` `A4` `A6` `T1` `T2` `D1` `D3`

---

## Priority 1: it starts and answers on every supported machine

| # | Job | Needs | Status | Done when |
|---|---|---|---|---|
| A1 | **Mac build steps.** The quickstart builds the shader libraries, but `run` and `serve` also look for `libbloodengine_metal.dylib`, and no script or document here builds it. | mac | open | A new Mac goes from clone to first answer with the README's commands only |
| A2 | **Install guide per machine:** Mac, DGX Spark, RTX 50 / PRO 6000, Windows through WSL. Include the usual errors and their fixes. | any | open | Someone else follows each guide on a clean machine without help |
| A3 | **Chat server on single Blackwell cards** (RTX 50, RTX PRO). The full model runner is in the Spark library; `serve` has to find and start it there. | bw | busy | `serve` answers a chat on an RTX 5090 and an RTX PRO 6000 |
| A4 | **App reports.** Try the server with Open WebUI, Claude Code, Cline, Continue, llauncher, the OpenAI and Anthropic SDKs: chat, streaming, tools, pictures, cancel. | any GPU | open | One report per app: what works, what breaks, settings used |
| A5 | **Ready-made downloads:** the CLI and GPU libraries as release files for macOS arm64, Linux arm64 and Linux x86-64, with checksums. | mac, spark, bw | open | Install needs no compiler |
| A6 | **Clear start-up errors.** When the GPU library or the model can't be loaded, `serve` falls back to a server without an engine. Say what is missing and the command that fixes it. | any | open | Each failure names its cause and next step, with tests |

## Priority 2: Vulkan, the fourth engine

`main` has Metal and CUDA only, so AMD, Intel and older NVIDIA cards can't run BloodEngine. Vulkan opens all of them, on Linux and later Windows. Steps in order; the groundwork (`V1`, `V2`) has been started, so ask first.

| # | Job | Needs | Status | Done when |
|---|---|---|---|---|
| V1 | **Backend behind the same C ABI:** find devices, memory and queues, load Vulkan at run time, shaders compiled ahead of time. | any | busy | `discover` lists Vulkan devices; machines without Vulkan are unaffected |
| V2 | **Small dense model end to end,** checked against the CPU reference on a software Vulkan driver, so no graphics card is needed. | any | busy | Logits and words match at odd prompt lengths |
| V3 | **Real cards.** Run the checks on AMD (RDNA 2 to 4), Intel Arc and NVIDIA RTX 20 to 40, and report driver, limits and results. | vk | open, after V2 | One passing report per vendor |
| V4 | **Formats people already have:** GGUF `Q4_K_M` and `Q8_0`, then affine 4-bit. | vk | open, after V2 | A public GGUF gives the same words as the other engines |
| V5 | **Speed:** cooperative matrices, 8-bit dot products and 16-bit floats where the card has them, with a plain path where it doesn't. | vk | open, after V3 | Before and after figures per vendor, same words |
| V6 | **`run`, `serve` and `--backend vulkan`** with the same flags as the other engines. | vk | open, after V2 | The `A4` app checks pass on an AMD card |
| V7 | **Expert models and split memory:** expert layers first, then part of the model in system RAM for 8 to 16 GB cards. | vk | open, after V4 | A model larger than the card's memory answers correctly |
| V8 | **Vulkan in CI** on a software driver. | any | open, after V2 | Every pull request runs the `V2` check |

## Priority 3: nothing breaks without us noticing

| # | Job | Needs | Status | Done when |
|---|---|---|---|---|
| T1 | **One command for the host tests.** `native/cuda/tests/*.py` run on a CPU, but some need the CUDA headers and nothing says how to set that up. | any | open | One documented command runs them all, or says what is missing |
| T2 | **Host tests and a CUDA compile in CI.** CI builds and tests the Blood packages only. | any | open, after T1 | A pull request that breaks the Spark build fails its check |
| T3 | **Server test with a tiny real model:** start, stream, tool call, JSON schema, cancel, restart. | any GPU | open | Runs in minutes and is documented |
| T4 | **Broken-file fuzzing** for the safetensors, GGUF, tokenizer and JSON readers. | any | open | No crash or hang after a long run; each find becomes a test |
| T5 | **Answer-quality check** per model and format against the original weights: distance between predictions plus a small question set. | any GPU | open | One table per release; a worse result blocks it |
| T6 | **Same benchmark for everyone:** one command that records machine, commit, model, flags and the median. | any GPU | open | Results from two people can be compared directly |
| T7 | **State-machine checks** (`pkg/verify`) for the batch scheduler, prefix cache and both SSD pools. | any | open | The checker covers every state change |
| T8 | **24-hour soak test:** many users, cancels, long chats, SSD cache full. | any GPU | open | Memory and speed stay level; answers stay right |

## Priority 4: frontier models, complete and fast

| # | Job | Needs | Status | Done when |
|---|---|---|---|---|
| M1 | **Full runs of GLM-5.4 and Kimi K3.1** on several Sparks. Their kernels are checked; whole checkpoints aren't yet. | spark | part | Published figures and correct answers |
| M2 | **Shared-step batching for the large hybrid models,** so several users don't wait in line. | spark | part | 4 users get the same words as 1, at higher total speed |
| M3 | **Saved prompts for every frontier model,** so a longer chat never reads its whole history again. | spark, mac | part | Second turn is fast and exact for each family |
| M4 | **Guessing ahead at temperature above 0** for every drafter, with the same spread of answers. The Spark chat server drafts only for greedy replies today. | spark, mac | part | A statistical test passes; speed shown |
| M5 | **Remaining drafters:** Eagle-3 and LiLiCorr model loading. | spark, mac | open | Each runs a public drafter exactly |
| M6 | **1M-token proof:** find-the-fact tests and saved-prompt replay at 128K, 512K and 1M. | spark, mac | open | Published recall and speed per model |
| M7 | **Pictures in chat on Spark** for every model family that has a vision part. | spark | part | Same answers as the reference code |
| M8 | **`Kimi`, `GLM` and `DeepSeek` tool-call formats tested with real agents.** | any GPU | open | Long agent runs without a broken call |

## Priority 5: more than one machine

| # | Job | Needs | Status | Done when |
|---|---|---|---|---|
| N1 | **Two or four Macs over Thunderbolt 5.** Only the data types exist. | 2 macs | open | One model split over two Macs, same words |
| N2 | **Several Blackwell cards in one PC** over PCIe or NVLink. | 2 bw | open | Two cards hold a model that one can't |
| N3 | **DGX Station GB300 and B300:** full model runs, with system RAM as the second memory level. | bw | open | Published end-to-end figures |
| N4 | **Read on one machine, write on another:** hand the chat memory over the network. | 2 GPUs | open | Exact words, and a gain at long prompts |
| N5 | **Cluster start-up settings as real flags:** the listening address and time limits exist only as environment variables. Document them and name the machine that is missing. | spark | part | A missing or extra machine gives one clear message on every node |

## Priority 6: angles nobody has started

Good places to make a mark. Open an issue with a short plan first.

| # | Job | Needs | Status | Done when |
|---|---|---|---|---|
| X1 | **LoRA adapters for chat models,** chosen per request. Today only the image side loads them. | any GPU | open | Matches merged weights |
| X2 | **CPU engine** for small models, tests and machines without a graphics card. | any | open | A small GGUF answers on a laptop |
| X3 | **Native Windows build.** Blood has no ready-made Windows toolchain yet, so start with a study. | any | open | Written plan, then `discover` runs |
| X4 | **Speed per watt:** energy per token next to tokens per second. | any GPU | open | `T6` reports it |
| X5 | **Tune itself to the machine:** measure once at first start, keep the best settings. | any GPU | open | Never slower than the defaults |
| X6 | **Sleep and wake:** free the GPU when idle and come back in seconds. | any GPU | open | Exact answers after wake-up |
| X7 | **Several models at once** on one GPU with a shared memory limit: chat, embeddings, speech. | any GPU | open | Real load and unload through the API |
| X8 | **Live voice chat:** listen, think and speak as one stream, and stop when interrupted. | mac, spark | open | First sound in under a second |
| X9 | **Small chat page** built into the server, off by default. | any | open | First chat without another app |
| X10 | **AMD's own path (ROCm),** if Vulkan leaves real speed behind. | vk | open, after V5 | A measured reason to build it |
| X11 | **Phones and tablets:** the Metal engine on iPad and iPhone. | mac | open | A small model answers on the device |

## Priority 7: server and language polish

| # | Job | Needs | Status | Done when |
|---|---|---|---|---|
| D1 | **Examples:** curl, Python, JavaScript for chat, tools, pictures, speech. | any GPU | open | Each one runs as written |
| D2 | **HTTPS and HTTP/2,** or a tested reverse-proxy guide. | any | open | Safe use outside the local machine is documented |
| D3 | **Container files** for Spark and x86-64 with Blackwell. | spark, bw | open | One command starts `serve` |
| D4 | **SentencePiece `tokenizer.model` files** without a `tokenizer.json`. | any | open | Same token ids as the original |
| D5 | **Even streaming:** smooth out bursts, 4 ms steps. | any GPU | open | No loss in total speed |
| D6 | **Ownership types** (`linear struct`) for the remaining raw GPU, network and file handles. | any | part | The compiler refuses a forgotten release |
| D7 | **Profile-guided build** (`--pgo`) from real serving runs, if the toolchain allows it. | any | open | Measured gain, or a note why not |

---

## Done

- [x] Blood `v0.0.30` workspace with a shared C11 ABI for all native engines
- [x] Safetensors and GGUF readers, format detection per tensor
- [x] Metal engine: direct weight loading with residency sets, dense, expert and hybrid models, INT8 chat memory
- [x] Spark engine: direct `io_uring` loading, dense, expert and hybrid models, 1 to 4 Sparks with recorded graphs
- [x] Blackwell kernels for B200, B300 / GB300 and RTX PRO 6000
- [x] Tokenizer from `tokenizer.json` and from inside GGUF files
- [x] HTTP/1.1 server with streaming: OpenAI, Responses, Anthropic and Ollama APIs, API keys, metrics
- [x] Tool calls, reasoning blocks, JSON schema output, full sampler set
- [x] Drafters with exact greedy output: DFlash2, DFly2, DSpark, MTP and copying from the text
- [x] Saved prompts in RAM and on SSD; expert layers streamed from SSD
- [x] Pictures, video, speech in and out, embeddings and reranking

Measured figures are in the [README](../README.md#live-benchmarks) and [`CAMPAIGN-MATRIX.md`](CAMPAIGN-MATRIX.md).
