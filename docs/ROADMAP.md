# BloodEngine Roadmap

What is left to build, most important first. Checked against `main` at `7d53967` on 2 January 2027.

**Want to help? Look up your computer in [Find your machine](#find-your-machine).** It says what runs on it today and what to type.

**Status:** `open` = free to take · `part` = some of it is in `main`, the line says what is missing · `busy` = someone is on it, ask in an issue before you start.
**Needs:** `any` = any computer, no GPU · `mac` = Apple Silicon · `spark` = DGX Spark · `bw` = RTX 50, RTX PRO or other Blackwell card · `vk` = AMD, Intel or older NVIDIA card with a Vulkan driver.

## Take a job

1. Pick a line and open an issue with its number (for example `V3`), so two people don't do the same work. Bigger jobs: agree on the shape there first.
2. Work on your own fork, one job per pull request. The rules and the checks to run are in [`AGENTS.md`](../AGENTS.md).
3. Fixes come with a test that fails without them. Speed changes come with before and after figures from the same machine and prompt, median of 3 or more.
4. Testing counts as much as code. A report with hardware, model, exact command and full output is a finished job.
5. Keep this file true: a pull request that finishes a line also moves it to [Done](#done).

**First jobs, no GPU code:** `A1` `A2` `A4` `T1` `T2` `T9` `V9` `D1` `D3`

---

## Find your machine

What your computer can do for the project today. `main` runs models on Apple Silicon, DGX Spark and NVIDIA Blackwell. It has **no engine yet** for AMD, Intel or older NVIDIA cards, for a plain CPU, or for native Windows. A Vulkan engine for the first group is an open pull request, [138](https://github.com/jjang-ai/bloodengine/pull/138).

| You have | Runs models today? | Do this now | Later |
|---|---|---|---|
| Mac with M1, M2, M3 or M4 | Yes | [Mac steps](#mac), then `A1` `A4` | `A5` `X11` |
| Mac with M5 | Yes, with extra M5 paths | The same, and say that it's an M5 | `A5` |
| Mac with 128 GB or more | Yes | Large models: `M3` `M6` | `N1`, with two Macs |
| DGX Spark, one | Yes | [Spark steps](#dgx-spark), then `A4` `T8` | `M6` `M7` |
| DGX Spark, two to four | Yes | `M1` `N5` | `N4` |
| RTX 50 series, laptop or desktop | Yes, tried on an RTX 5090 | [RTX 50 steps](#rtx-50-and-rtx-pro-6000), `A3` | `A4` `N2` |
| RTX PRO 6000 Blackwell | Should, nobody has reported it yet | The same steps; the first report is worth a lot | `A4` `N2` |
| B200, B300, GB300 | Kernels only, no full model run yet | `N3` | |
| RTX 20, 30, 40, RTX A6000, RTX 6000 Ada | No | [Cards without an engine](#cards-without-an-engine): `V3` on Linux, `V9` | `V5` |
| H100, H200, L4, A100 | No, older than Blackwell | `V9`, or [no-GPU jobs](#no-graphics-card) on the same machine | `V5` |
| AMD RX 6000, 7000, 9000, Radeon 600M to 800M graphics | No | The same: `V3` on Linux, `V9` | `V4` to `V7` `X10` |
| Intel Arc, cards or built-in | No | The same: `V3` on Linux, `V9` | `V5` |
| GTX 10, RX 400 / 500, RX 640, older Intel graphics | No, and not promised | The driver file in `V9` helps to decide where support starts | |
| PC or server without a graphics card | No | [No-GPU jobs](#no-graphics-card): `T9` `T1` `T4` | `X2` |
| Raspberry Pi, 64-bit system | No | `T9`; nobody has reported a build on one yet | `X2` |

**Which system?**

| System | What works |
|---|---|
| macOS on Apple Silicon | Everything for Mac. Intel Macs: no toolchain |
| Linux, x86-64 or arm64 | Everything for Spark and Blackwell, and all no-GPU jobs |
| Windows | No native build (`X3`). Use [Linux inside Windows (WSL)](#windows) for the no-GPU jobs; `V9` runs in Windows itself |

RTX 6000 is the name of several cards. Run `nvidia-smi`: only the one with **Blackwell** in its name has an engine here.

### All machines: get the code

Linux needs Git, curl and Clang 18 or newer (`clang --version`). Without Clang, `blood test` reports its tests as `refused`.

```sh
curl -fsSL https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.sh | sh -s -- --version 0.0.30
export PATH="$HOME/.blood/bin:$PATH"
git clone https://github.com/jjang-ai/bloodengine.git
cd bloodengine
blood build bloodengine.cli.main -o ./bloodengine
./bloodengine discover
```

`discover` lists the engines this machine can use. Three times `unavailable` is the right answer on a machine without a supported GPU.

### Mac

Needs Apple's command line tools (`xcode-select --install`). Build the engine library, which the README doesn't explain yet (`A1`):

```sh
mkdir -p native/metal/build
clang++ -std=c++17 -O3 -fobjc-arc -DBLOODENGINE_METAL_LIB -dynamiclib \
  -framework Metal -framework Foundation -framework Accelerate \
  native/metal/metal_engine.mm -o native/metal/build/libbloodengine_metal.dylib
./bloodengine selftest
./bloodengine run --model /path/to/model.gguf --max-context 4096 --prompt "What is 17 + 25?"
./bloodengine serve --model /path/to/model.gguf --max-batch 1 --max-context 4096 --port 8080
```

Start with a 1 to 2 GB model. Always set `--max-batch` and `--max-context` on a Mac with 32 GB or less: the server plans for 16 chats by default and can fill the memory. Then [send one chat](#check-the-server).

### DGX Spark

Needs CUDA 13 and CMake.

```sh
cmake -S native/cuda -B native/cuda/build -DBE_SPARK_ARCHS=121a -DBE_BUILD_BLACKWELL=OFF
cmake --build native/cuda/build -j
./bloodengine selftest
./bloodengine serve --model /path/to/model --port 8080
```

[Issue 109](https://github.com/jjang-ai/bloodengine/issues/109) is a good example of a full report.

### RTX 50 and RTX PRO 6000

`serve` finds the engine on these cards since 2 January ([130](https://github.com/jjang-ai/bloodengine/pull/130)), so update an older copy first. Tried on one RTX 5090 so far. Needs Linux, CUDA 13 and CMake.

```sh
blood build bloodengine.cli.main -o ./bloodengine
cmake -S native/cuda -B native/cuda/build -DBE_SPARK_ARCHS=120a -DBE_BLACKWELL_ARCHS=120a
cmake --build native/cuda/build -j
./bloodengine serve --model /path/to/model --max-batch 1 --max-context 4096 --port 8080
```

For a CUDA toolkit outside the default installation paths, use a fresh build directory and pass `-DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc` (adjust to your installation), plus `-DCMAKE_CUDA_HOST_COMPILER=/path/to/g++` if the default host compiler is not supported by that toolkit. CMake discovers the include paths and optional cuBLASLt library from the selected toolkit.

Choose a model clearly smaller than the card's memory: on an 8 GB card, 1 to 4 GB. `discover` and `selftest` output is useful even when `serve` fails. One model can't be split over two cards yet (`N2`).

### Windows

In PowerShell as administrator, then restart and open Ubuntu:

```powershell
wsl --install -d Ubuntu-24.04
```

Inside Ubuntu, run `sudo apt update && sudo apt install -y git curl clang cmake`, then follow [All machines](#all-machines-get-the-code). Your `C:` drive is at `/mnt/c`. RTX 50 owners can go on with the steps above: install the NVIDIA driver in Windows only, and CUDA 13 inside Ubuntu. Nobody has reported that route here yet, so notes on what went wrong are a finished job.

### Cards without an engine

`main` can't use your card yet. The Vulkan engine is open as pull request [138](https://github.com/jjang-ai/bloodengine/pull/138), and it hasn't been tried on an AMD or Intel card. Three things help:

1. **What your card can do (`V9`).** Windows: open a terminal and run `vulkaninfo > vulkaninfo.txt` (most graphics drivers bring it along, otherwise install the Vulkan SDK). Linux: `sudo apt install vulkan-tools`, then the same command.
2. **The speed to beat (`V9`).** With the Vulkan build of [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) and a model that you use anyway:

```sh
llama-bench -m model.gguf -ngl 99 -p 512,4096 -n 128
```

With two cards, run it on one and on both. An LM Studio result is fine too: give the model file, context length, reading and writing speed.

3. **Test the Vulkan engine (`V3`, Linux).** In your clone, with one pass per card:

```sh
sudo apt install cmake g++ glslang-tools spirv-tools vulkan-tools mesa-vulkan-drivers
git fetch origin pull/138/head && git checkout FETCH_HEAD
cmake -S native/vulkan -B native/vulkan/build && cmake --build native/vulkan/build
BE_VULKAN_CPU_ONLY=0 BE_VULKAN_DEVICE=0 native/vulkan/build/be_vulkan_ops_test
```

The output must name your card, not `llvmpipe`. Then follow "On a real card" in that version's `docs/VULKAN.md` for the model checks. On Windows, stay with 1 and 2 for now.

### No graphics card

A laptop, server, Raspberry Pi or any machine above can do these after [All machines](#all-machines-get-the-code):

```sh
blood check && blood lint && blood test --show-output   # the full check, a minute or two on a PC
./bloodengine inspect /path/to/model.gguf               # job T9: also takes .safetensors and config.json
```

`inspect` only reads the file, so it works with models that are far too big for the machine. Report every file it refuses or describes wrongly. If you write code: `T1` `T4` `D2`.

### Check the server

```sh
curl http://localhost:8080/v1/models
curl http://localhost:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "NAME FROM THE LINE ABOVE", "messages": [{"role": "user", "content": "What is 17 + 25?"}]}'
```

Then try the app you use every day (`A4`). An app that runs in the browser also needs `--allowed-origin` with its address, otherwise it gets a 403.

### What to send back

[Open an issue](https://github.com/jjang-ai/bloodengine/issues/new) with the job number and the machine in the title, for example `V9: RX 7900 XTX, Windows 11`. Failed tries count. Look through the output first and take out names, paths and keys that you don't want public.

```text
Job:
Machine: card or chip, memory, number of cards
System: version, driver, CUDA if used
Commit: git rev-parse --short HEAD
Model: exact file name and where it's from
Commands: as typed
Output: whole text, or as an attached file
What you expected, if it went wrong:
```

---

## Priority 1: it starts and answers on every supported machine

| # | Job | Needs | Status | Done when |
|---|---|---|---|---|
| A1 | **Mac build steps.** The quickstart builds the shader libraries, but `run` and `serve` also look for `libbloodengine_metal.dylib`, and no script or document here builds it. | mac | open | A new Mac goes from clone to first answer with the README's commands only |
| A2 | **Install guide per machine:** Mac, DGX Spark, RTX 50 / PRO 6000, Windows through WSL. [Find your machine](#find-your-machine) has first steps; missing are the usual errors and their fixes. | any | part | Someone else follows each guide on a clean machine without help |
| A3 | **Chat server on single Blackwell cards** (RTX 50, RTX PRO). The full model runner is in the Spark library; `serve` now finds and starts it there, tried on an RTX 5090. Reports from other cards are missing. | bw | part | `serve` answers a chat on an RTX 5090 and an RTX PRO 6000 |
| A4 | **App reports.** Try the server with Open WebUI, Claude Code, Cline, Continue, llauncher, the OpenAI and Anthropic SDKs: chat, streaming, tools, pictures, cancel. | any GPU | open | One report per app: what works, what breaks, settings used |
| A5 | **Ready-made downloads:** the CLI and GPU libraries as release files for macOS arm64, Linux arm64 and Linux x86-64, with checksums. | mac, spark, bw | open | Install needs no compiler |

## Priority 2: Vulkan, the fourth engine

`main` has Metal and CUDA only, so AMD, Intel and older NVIDIA cards can't run BloodEngine. Vulkan opens all of them, on Linux and later Windows. The engine is open as pull request [138](https://github.com/jjang-ai/bloodengine/pull/138): it covers `V1`, `V2` and parts of `V6` and `V7`. Testing it on real cards (`V3`) helps most now.

| # | Job | Needs | Status | Done when |
|---|---|---|---|---|
| V1 | **Backend behind the same C ABI:** find devices, memory and queues, load Vulkan at run time, shaders compiled ahead of time. | any | busy, in [138](https://github.com/jjang-ai/bloodengine/pull/138) | `discover` lists Vulkan devices; machines without Vulkan are unaffected |
| V2 | **Small dense model end to end,** checked against the CPU reference on a software Vulkan driver, so no graphics card is needed. | any | busy, in [138](https://github.com/jjang-ai/bloodengine/pull/138) | Logits and words match at odd prompt lengths |
| V3 | **Real cards.** Run the checks on AMD (RDNA 2 to 4), Intel Arc and NVIDIA RTX 20 to 40, and report driver, limits and results. Steps: [Cards without an engine](#cards-without-an-engine). | vk | open, test [138](https://github.com/jjang-ai/bloodengine/pull/138) | One passing report per vendor |
| V4 | **Formats people already have:** GGUF `Q4_K_M` and `Q8_0`, then affine 4-bit. | vk | open, after V2 | A public GGUF gives the same words as the other engines |
| V5 | **Speed:** cooperative matrices, 8-bit dot products and 16-bit floats where the card has them, with a plain path where it doesn't. | vk | open, after V3 | Before and after figures per vendor, same words |
| V6 | **`run`, `serve` and `--backend vulkan`** with the same flags as the other engines. | vk | busy, in [138](https://github.com/jjang-ai/bloodengine/pull/138) | The `A4` app checks pass on an AMD card |
| V7 | **Expert models and split memory:** expert layers first, then part of the model in system RAM for 8 to 16 GB cards. | vk | open, after V4 | A model larger than the card's memory answers correctly |
| V8 | **Vulkan in CI** on a software driver. | any | open, after V2 | Every pull request runs the `V2` check |
| V9 | **Cards and targets.** The `vulkaninfo` file of your card, and how fast it runs models today in llama.cpp or LM Studio. Steps: [Cards without an engine](#cards-without-an-engine). | vk | open | One report per card; the list of supported cards and the speed to beat follow from them |

## Priority 3: nothing breaks without us noticing

| # | Job | Needs | Status | Done when |
|---|---|---|---|---|
| T1 | **One command for the host tests.** `native/cuda/tests/*.py` run on a CPU, but some need the CUDA headers and nothing says how to set that up. | any | open | One documented command runs them all, or says what is missing |
| T2 | **Host tests and a CUDA compile in CI.** CI builds and tests the Blood packages only. | any | open, after T1 | A pull request that breaks the Spark build fails its check |
| T4 | **Broken-file fuzzing** for the safetensors, GGUF, tokenizer and JSON readers. | any | open | No crash or hang after a long run; each find becomes a test |
| T5 | **Answer-quality check** per model and format against the original weights: distance between predictions plus a small question set. | any GPU | open | One table per release; a worse result blocks it |
| T6 | **Same benchmark for everyone:** one command that records machine, commit, model, flags and the median. | any GPU | done | Results from two people can be compared directly |
| T7 | **State-machine checks** (`pkg/verify`) for the batch scheduler, prefix cache and both SSD pools. | any | open | The checker covers every state change |
| T8 | **24-hour soak test:** many users, cancels, long chats, SSD cache full. | any GPU | open | Memory and speed stay level; answers stay right |
| T9 | **Model files people really have.** Run `inspect` on your GGUF and safetensors files and report the ones it refuses or describes wrongly. | any | open | Each find becomes a test |

## Priority 4: frontier models, complete and fast

| # | Job | Needs | Status | Done when |
|---|---|---|---|---|
| M1 | **Full runs of GLM-5.4 and Kimi K3.1** on several Sparks. Their kernels are checked; whole checkpoints aren't yet. | spark | part | Published figures and correct answers |
| M2 | **Shared-step batching for the large hybrid models,** so several users don't wait in line. Hy4.1 shares steps for up to 16 chats. DeepSeek V4.1 has batch code, but the server still gives it and the other hybrids one place. | spark | part | 4 users get the same words as 1, at higher total speed |
| M3 | **Saved prompts for every frontier model,** so a longer chat never reads its whole history again. | spark, mac | part | Second turn is fast and exact for each family |
| M4 | **Guessing ahead at temperature above 0** for every drafter, with the same spread of answers. The Spark chat server does this for Qwen4 only, the others draft for greedy replies. | spark, mac | part | A statistical test passes; speed shown |
| M5 | **Remaining drafters:** Eagle-3 and LiLiCorr model loading. | spark, mac | open | Each runs a public drafter exactly |
| M6 | **1M-token proof:** find-the-fact tests and saved-prompt replay at 128K, 512K and 1M. | spark, mac | open | Published recall and speed per model |
| M7 | **Pictures in chat on Spark** for every model family that has a vision part. | spark | part | Same answers as the reference code |
| M8 | **`Kimi`, `GLM` and `DeepSeek` tool-call formats tested with real agents.** | any GPU | open | Long agent runs without a broken call |

## Priority 5: more than one machine

| # | Job | Needs | Status | Done when |
|---|---|---|---|---|
| N1 | **Two or four Macs over Thunderbolt 5.** The network and planning code is in `main`; the engine and the CLI don't use it yet. | 2 macs | part | One model split over two Macs, same words |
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
| X6 | **Sleep and wake:** free the GPU when idle and come back in seconds. An Ollama request with `keep_alive: 0` frees it; doing so by itself after a quiet time is missing. | any GPU | part | Exact answers after wake-up |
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
- [x] [Server test with a small real model](SERVER-TEST.md): start, chat, stream, tool call, JSON schema, cancel, restart
- [x] Drafters with exact greedy output: DFlash2, DFly2, DSpark, MTP and copying from the text
- [x] Saved prompts in RAM and on SSD; expert layers streamed from SSD
- [x] Pictures, video, speech in and out, embeddings and reranking
- [x] Clear start-up errors: `serve` names what is missing and the next step when the engine library or the model can't be loaded

Measured figures are in the [README](../README.md#live-benchmarks) and [`CAMPAIGN-MATRIX.md`](CAMPAIGN-MATRIX.md).
