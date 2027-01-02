# BloodEngine Roadmap

What is left to build, most important first. Checked against `main` at `41cff49` on 3 January 2027.

**New here?** You don't need to write code to help.

1. Look up your computer in [Find your machine](#find-your-machine). It says what runs on it today and which steps to follow.
2. Run [All machines](#all-machines-get-the-code) first, then the steps for your card or system.
3. Post what happened [as an issue](#what-to-send-back), also if it failed. That needs a free GitHub account. You don't have to ask first.

Want to write code? Go to [Take a job](#take-a-job), and open an issue before you start.

**Status:** `open` = free to take · `part` = some of it is in `main`, the line says what is missing · `busy` = someone is on it, ask in an issue before you start.
**Needs:** `any` = any computer, no GPU · `mac` = Apple Silicon · `spark` = DGX Spark · `bw` = RTX 50, RTX PRO or other Blackwell card · `vk` = AMD, Intel or older NVIDIA card with a Vulkan driver.

## What we're working towards

BloodEngine runs AI models on your own hardware: one engine and one chat server, written in Blood, with native code for each kind of graphics chip. Two goals lead everything below.

**1. In as many hands as possible.** We want people to run it, test it and fix it on the devices they own. A report from a machine we don't have is worth as much as code, so [find your machine](#find-your-machine) and take a job.

**2. Every model, every format, every device, at top speed.** Text, vision, image, video, speech to text and text to speech, in as many quantized formats as we can support, as fast as each device allows, without worse answers.

What that means in practice:

| Aim | Where it stands | What's left |
|---|---|---|
| **Works on every machine** | Mac, DGX Spark and RTX 50 answer chats. AMD, Intel and older NVIDIA cards run their first small models through Vulkan. | Vulkan with more model families in GGUF, and at speed; installing without a compiler, more of Windows, tests with the apps people use (`A1` to `A5`, `V4` to `V9`, `X3`) |
| **Runs the models and files people have** | Safetensors and GGUF with many quantized formats. Chat, pictures, video, speech in and out, embeddings. Not every kind runs on every device. | Testing real files, pictures in chat on Spark, making images and video from your own words and on more cards, adapters, voice chat (`T9`, `M7`, `M10`, `V4`, `X1`, `X8`, `X13`, `X14`) |
| **Top speed, without worse answers** | The big open models Qwen4, DeepSeek V4.1, Hy4.1 and Ling 3.3 have their own code for Mac and DGX Spark. | More speed, the largest models in full, a check that answers stay as good (`M1` to `M6`, `M9`, `T5`) |
| **Fast with several users at once** | Many models share the work between chats. On DGX Spark, DeepSeek V4.1 does too now; the other large hybrid ones answer one chat at a time. | Shared steps and saved prompts for all of them (`M2`, `M3`, `T8`) |

After that: one model over more machines (Priority 5) and ideas nobody has started (Priority 6).

## Take a job

1. Testing: just run the steps and post the result. Code: first look through the [open issues](https://github.com/jjang-ai/bloodengine/issues) for the job's number (for example `T4`). If nobody has it, open an issue with that number, so two people don't do the same work. Bigger jobs: agree on the shape there first.
2. Work on your own fork, one job per pull request. The rules and the checks to run are in [`AGENTS.md`](../AGENTS.md).
3. Fixes come with a test that fails without them. Speed changes come with before and after figures from the same machine and prompt, median of 3 or more.
4. Testing counts as much as code. A report with hardware, model, exact command and full output is a finished job.
5. Keep this file true: a pull request that finishes a line also moves it to [Done](#done).

**First jobs, no GPU code:** `A1` `A2` `A4` `T1` `T9` `V9` `D1` `D3`

**Looking for something specific?**

| You like | Jobs |
|---|---|
| Images and video | Test it on your machine: [steps](#images-and-video), `X14`. Code: `X13` (from your own words to a picture), `X14` (Vulkan, Windows), `X1` (adapters) |
| Speech | `X8` |
| Windows | Help is wanted. Test: [RTX 50 in Windows itself](#rtx-50-in-windows-itself), or `V9` on any other card. Code: `X3`, the Windows part of `V6` |
| Code without a graphics card | `T1` `T4` `T7` `X9` `D2` `D4` |
| Code for AMD, Intel or older NVIDIA cards | `V4` `V7`, and figures for `V5` |

---

## Find your machine

What your computer can do for the project today. `main` runs models on Apple Silicon, DGX Spark and NVIDIA Blackwell. AMD, Intel and older NVIDIA cards have a new Vulkan engine: it runs small models correctly, but it's slow so far, and the only GGUF files it reads are Qwen3 in `Q8_0` and `Q4_K_M`. There is **no engine yet** for a plain CPU, and Windows itself is new: it works for RTX 50 cards and, with one extra flag, through Vulkan.

| You have | Runs models today? | Do this now | Later |
|---|---|---|---|
| Mac with M1, M2, M3 or M4 | Yes. Newest speed report: an M2 Pro with 16 GB ([235](https://github.com/jjang-ai/bloodengine/issues/235)) | [Mac steps](#mac), then `A1` `A4` | `A5` `X11` |
| Mac with M5 or newer | Yes, with extra code for these chips. Newest report: an M6 with 16 GB ([293](https://github.com/jjang-ai/bloodengine/issues/293)) | The same, and name the chip in your report | `A5` |
| Mac with 128 GB or more | Yes | Large models: `M3` `M6` | `N1`, with two Macs |
| DGX Spark, or another GB10 machine | Yes. An ASUS Ascent GX10 works the same way ([304](https://github.com/jjang-ai/bloodengine/issues/304)) | [Spark steps](#dgx-spark), then `A4` `T8` | `M6` `M7` |
| DGX Spark, two to four | Yes | `M1` `N5` | `N4` |
| RTX 50 series, laptop or desktop | Yes, tried on an RTX 5090, 5080, 5070 Ti, 5060 Ti and 5060, and a 5080 Laptop | [RTX 50 steps](#rtx-50-and-rtx-pro-6000), or [in Windows itself](#rtx-50-in-windows-itself), then `A4` | `N2` |
| RTX PRO Blackwell cards, such as the PRO 5000 and 6000 | Yes, tried on a PRO 6000 Server Edition | The same steps, then `A4`. Other PRO cards: nobody has reported one yet | `N2` |
| DGX Station GB300 | Not tried with a full model yet | [GB300 steps](#dgx-station-gb300), `N3` | |
| B200, B300 | Not tried with a full model yet | `N3` | |
| RTX 20, 30, 40, RTX A series, RTX Ada series, Quadro RTX | First small models, through Vulkan. An RTX 3090 ([317](https://github.com/jjang-ai/bloodengine/issues/317)) and an RTX 2060 ([361](https://github.com/jjang-ai/bloodengine/issues/361)) pass the checks on Windows 11 | [Vulkan steps](#amd-intel-and-older-nvidia-cards): `V9`, `V6` | `V5` |
| H100, H200, L4, A100, V100 | No, older than Blackwell | `V9`, or [no-GPU jobs](#no-graphics-card) on the same machine | `V5` |
| AMD RX 6000, 7000, 9000, Radeon 600M to 800M, Strix Halo (Radeon 8050S, 8060S), BC-250 | First small models, through Vulkan (verified on BC-250 and Strix Halo Radeon 8060S with Linux, and RX 7900 XTX / RX 9060 XT with Windows 11; Strix Halo loads 14B models past its 2 GiB carveout through RADV's device-local GTT heap, [271](https://github.com/jjang-ai/bloodengine/issues/271)) | The same: `V9`, `V6` | `V4` `V5` `V7` `X10` |
| Intel Arc, cards or built-in | First small models, through Vulkan (tried on an Arc 140T and an Arc Pro B70 with Linux). Other Arc cards: nobody has reported one yet | The same: `V9`, `V6` | `V5` |
| AMD Instinct, such as the MI210 | No, an engine for it is being planned ([283](https://github.com/jjang-ai/bloodengine/issues/283)) | `V9` first: the driver file shows whether Vulkan works on it | `X10` |
| GTX 10, Tesla P100, RX 400, 500 and 5000, RX 640, older Quadro and Intel graphics | No, and not promised | `V9` helps to decide where support starts. Its card check is worth a try if the driver has Vulkan 1.1. Nobody has reported a P100 | |
| Android phone | First small model, through Vulkan, on one Galaxy S23 Ultra ([242](https://github.com/jjang-ai/bloodengine/issues/242), speed to beat in [243](https://github.com/jjang-ai/bloodengine/issues/243)). Other phones: nobody has reported one yet | `V9`, built in Termux: [phone steps](VULKAN.md#on-an-android-phone). The program itself builds there too, since [259](https://github.com/jjang-ai/bloodengine/pull/259). On a Snapdragon, `discover` also finds the [NPU](HEXAGON.md) | `V4` `V5` |
| PC or server without a graphics card, also an old one | No | [No-GPU jobs](#no-graphics-card): `T9` `T1` `T4` | `X2` |
| Raspberry Pi, 64-bit system | No | `T9`; nobody has reported a build on one yet | `X2` |

**Which system?**

| System | What works |
|---|---|
| macOS on Apple Silicon | Everything for Mac. Intel Macs: no ready-made toolchain |
| Linux, x86-64 or arm64 | Everything for Spark and Blackwell, and all no-GPU jobs |
| Windows | `V9` runs in Windows itself. RTX 50 cards answer chats [in Windows itself](#rtx-50-in-windows-itself) too, but that is new (`X3`). Chatting through Vulkan works there [with one extra flag](#amd-intel-and-older-nvidia-cards). For everything else, use [Linux inside Windows (WSL)](#windows) |

RTX 6000, RTX 5000 and Quadro are names of several cards. Run `nvidia-smi`: only the ones with **Blackwell** in the name can use the CUDA engine here. The rest use Vulkan.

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

`discover` lists the engines this machine can use. On a machine without a supported GPU, `unavailable` is the right answer. A Vulkan line that says `llvmpipe` is a software driver, not your card. AMD, Intel and older NVIDIA cards show up after you have built the Vulkan engine in [their steps](#amd-intel-and-older-nvidia-cards).

**What's my job?** This script only looks at your machine. It names jobs that fit and prints a report you can post:

```sh
python3 scripts/contribute.py
```

**A first model.** The steps below need a model file. Two small ones to start with:

- Mac, DGX Spark, RTX 50 and RTX PRO: `Qwen3-1.7B-Q8_0.gguf`, about 1.8 GB, from [Qwen/Qwen3-1.7B-GGUF](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF)
- AMD, Intel and older NVIDIA cards: `Qwen3-0.6B-Q8_0.gguf`, about 0.6 GB, from [Qwen/Qwen3-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF)

### Mac

Needs Apple's command line tools (`xcode-select --install`). Build the engine library, then run a model:

```sh
./scripts/build_metal_lib.sh
./bloodengine selftest
./bloodengine run --model /path/to/model.gguf --max-context 4096 --prompt "The capital of France is"
./bloodengine serve --model /path/to/model.gguf --max-batch 1 --max-context 4096 --port 8080
```

`run` continues the text you give it, so a question can get more questions back. To chat, use `serve`. Start with a 1 to 2 GB model. Always set `--max-batch` and `--max-context` on a Mac with 32 GB or less: the server plans for 16 chats by default and can fill the memory. Then [send one chat](#check-the-server).

### DGX Spark

Needs CUDA 13 and CMake.

```sh
cmake -S native/cuda -B native/cuda/build -DBE_SPARK_ARCHS=121a -DBE_BUILD_BLACKWELL=OFF
cmake --build native/cuda/build -j
./bloodengine selftest
./bloodengine serve --model /path/to/model --port 8080
```

[Issue 109](https://github.com/jjang-ai/bloodengine/issues/109) and [issue 289](https://github.com/jjang-ai/bloodengine/issues/289) are good examples of a full report.

If a Qwen2.5 writes nonsense on a Spark, update first: older copies gave these models too small a chat memory ([285](https://github.com/jjang-ai/bloodengine/issues/285)). `--kv-cache bf16` helps there too.

### RTX 50 and RTX PRO 6000

`serve` finds the engine on these cards since 2 January ([130](https://github.com/jjang-ai/bloodengine/pull/130)), so update an older copy first. Testers have run it on an RTX PRO 6000 and an RTX 5080 Laptop ([231](https://github.com/jjang-ai/bloodengine/issues/231)), on an RTX 5080 and an RTX 5060 Ti ([229](https://github.com/jjang-ai/bloodengine/issues/229)) and on an RTX 5070 Ti ([235](https://github.com/jjang-ai/bloodengine/issues/235), with code that isn't in `main` yet). An RTX 5060 with 8 GB runs a 4B model ([261](https://github.com/jjang-ai/bloodengine/issues/261)). We have run it on an RTX 5090. Needs Linux, CUDA 13 and CMake.

```sh
blood build bloodengine.cli.main -o ./bloodengine
cmake -S native/cuda -B native/cuda/build -DBE_SPARK_ARCHS=120a -DBE_BLACKWELL_ARCHS=120a
cmake --build native/cuda/build -j
./bloodengine serve --model /path/to/model --max-batch 1 --max-context 4096 --port 8080
```

For a CUDA toolkit outside the default installation paths, use a fresh build directory and pass `-DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc` (adjust to your installation), plus `-DCMAKE_CUDA_HOST_COMPILER=/path/to/g++` if the default host compiler is not supported by that toolkit. CMake discovers the include paths and optional cuBLASLt library from the selected toolkit.

Choose a model clearly smaller than the card's memory: on an 8 GB card, 1 to 4 GB. `discover` and `selftest` output is useful even when `serve` fails. One model can't be split over two cards yet (`N2`).

A 16 GB card can hold more than that suggests: a tester runs a Qwen4-35B of about 2 bits whole on an RTX 5080, with `--vision off --spec off` and a context of 4096 ([241](https://github.com/jjang-ai/bloodengine/issues/241)). A Qwen4 GGUF that doesn't fit keeps its experts in normal memory and the busy ones on the card (`M9`); it needs about as much free normal memory as its experts are large, 17 GB for a 4-bit file. See [the expert cache](EXPERT-CACHE-TEST.md).

If CMake's CUDA check stops with an error about `rsqrt` and `rsqrtf`, your system's C library is newer than that CUDA version expects. Seen with CUDA 13.0 on Ubuntu 26.04 (glibc 2.43); [229](https://github.com/jjang-ai/bloodengine/issues/229) has the small change to a CUDA header that fixed it. CUDA 13.2.1 or newer may not need it; nobody has reported trying.

If the server says there is not enough memory for scratch buffers, first check with `nvidia-smi` that no other program is using the card.

### DGX Station GB300

Nobody has reported this yet, so it may fail, and the error text is useful too. It's the RTX 50 recipe with this chip's number. Needs CUDA 13 and CMake.

```sh
cmake -S native/cuda -B native/cuda/build -DBE_SPARK_ARCHS=103a -DBE_BLACKWELL_ARCHS=103a
cmake --build native/cuda/build -j
./bloodengine discover
./bloodengine selftest
./bloodengine serve --model /path/to/model --max-batch 1 --max-context 4096 --port 8080
```

Start with a small model. Large ones come after that works.

### Windows

For AMD, Intel and older NVIDIA cards, go to [their own steps](#amd-intel-and-older-nvidia-cards): those run in Windows itself. RTX 50 cards can [do the same](#rtx-50-in-windows-itself). This part is the way through Linux, for RTX 50 cards and the no-GPU jobs.

In PowerShell as administrator, then restart and open Ubuntu:

```powershell
wsl --install -d Ubuntu-24.04
```

Inside Ubuntu, run `sudo apt update && sudo apt install -y git curl clang cmake`, then follow [All machines](#all-machines-get-the-code). Your `C:` drive is at `/mnt/c`. RTX 50 owners can go on with the steps above: install the NVIDIA driver in Windows only, and CUDA 13 inside Ubuntu. One tester has measured an RTX 5070 Ti that way ([235](https://github.com/jjang-ai/bloodengine/issues/235), with code that isn't in `main` yet). If a step fails or is missing here, a note about it is a finished job.

### RTX 50 in Windows itself

New, and tried on one machine so far: Windows 11, an RTX 5070 Ti, CUDA 13.4 and Qwen3-1.7B (Q8_0, 1.8 GB). You need:

- Visual Studio 2022 or newer, or its Build Tools, with "Desktop development with C++" (that brings CMake and Ninja). Tried with the 14.44 compiler.
- CUDA 13, and Git
- [Blood 0.0.30](https://github.com/anomalyco/blood/releases/tag/v0.0.30) (`blood-0.0.30-windows-x86_64.zip`) and a [Clang](https://github.com/llvm/llvm-project/releases) archive for Windows, version 18 or newer, each unpacked into a folder of its own. Tried with Clang 23.

Then, in the "x64 Native Tools Command Prompt", with your own two folders in the first line:

```bat
set PATH=C:\tools\blood\bin;C:\tools\llvm\bin;%PATH%
set BLOOD_CC=C:\tools\llvm\bin\clang.exe
set NVCC_APPEND_FLAGS=--use-local-env

git clone https://github.com/jjang-ai/bloodengine.git
cd bloodengine
blood build bloodengine.cli.main -o bloodengine.exe
cmake -G Ninja -S native/cuda -B native/cuda/build -DCMAKE_BUILD_TYPE=Release -DBE_SPARK_ARCHS=120a -DBE_BLACKWELL_ARCHS=120a
cmake --build native/cuda/build -j 4

bloodengine discover
native\cuda\build\be_blackwell_verify.exe
bloodengine serve --model C:\models\model.gguf --max-batch 1 --max-context 4096 --port 8080
```

What to know:

- **Works:** `discover`, `serve` with chats, streaming, tool calls and JSON answers, and the card's own checks.
- **The first answer to a question can differ from a repeated one**, because the repeated one comes from the prompt cache. Both are sensible, but the stream step of [`server_test.py`](SERVER-TEST.md) can fail for it when the cache starts empty. With `--prefix-cache off` every step passes.
- **Not there:** RoCE and io_uring (Linux only), and the image, video and sound programs. Model folders and models over 4 GB haven't been tried.
- **46 of 2,726 kernels use stack memory or spill registers** when built with CUDA 13.4. With CUDA 13.0 on Linux none do. The ones traced so far come from CUDA 13.4's compiler: for example, its `__ldg`, now a built-in, lets loops unroll 16 times. CUDA 13.4 on Linux wasn't compared.

### AMD, Intel and older NVIDIA cards

These cards use the Vulkan engine. Testers have passed its checks on an AMD BC-250, an RTX A4500 ([157](https://github.com/jjang-ai/bloodengine/issues/157)), an Intel Arc 140T ([201](https://github.com/jjang-ai/bloodengine/issues/201)), an AMD Strix Halo Radeon 8060S ([271](https://github.com/jjang-ai/bloodengine/issues/271), [273](https://github.com/jjang-ai/bloodengine/issues/273)) and an Arc Pro B70 ([351](https://github.com/jjang-ai/bloodengine/issues/351)) with Linux, and on an RX 7900 XTX ([178](https://github.com/jjang-ai/bloodengine/issues/178)), a Quadro RTX 4000 ([198](https://github.com/jjang-ai/bloodengine/issues/198)), an RX 9060 XT ([255](https://github.com/jjang-ai/bloodengine/issues/255)) and an RTX 4070 Laptop with a Radeon 610M ([290](https://github.com/jjang-ai/bloodengine/issues/290)) with Windows 11. Small published models gave the reference's words on the Linux cards and the RX 7900 XTX. Early speed work is underway (`V5`), so don't judge it by speed yet.

1. **Test your card (`V9`).** A pass or a failure on a card that isn't named above helps most. On Linux, in your clone:

```sh
sudo apt install cmake g++ glslang-tools spirv-tools vulkan-tools mesa-vulkan-drivers
cmake -S native/vulkan -B native/vulkan/build && cmake --build native/vulkan/build
BE_VULKAN_CPU_ONLY=0 BE_VULKAN_DEVICE=0 native/vulkan/build/be_vulkan_ops_test
```

The output must name your card, not `llvmpipe`. With two cards, run it again with `BE_VULKAN_DEVICE=1`. Then do the model checks in [`VULKAN.md`](VULKAN.md#on-a-real-card-amd-intel-or-nvidia-linux). On Windows, follow [On Windows](VULKAN.md#on-windows) in the same file, for both kinds of check.

2. **Chat with it (`V6`).** Use the small Qwen3 GGUF from [A first model](#all-machines-get-the-code), or a small model as a folder of safetensors files, for example Qwen2.5 0.5B. Qwen3 in `Q4_K_M` works too; other GGUF files are refused for now. [`VULKAN.md`](VULKAN.md#what-runs) lists what else runs.

```sh
./bloodengine discover
./bloodengine serve --backend vulkan --model /path/to/model --max-batch 1 --max-context 4096 --port 8080
```

On Windows, build `bloodengine.exe` [as for RTX 50](#rtx-50-in-windows-itself), without the two `cmake` lines there. Then `serve` finds `native/vulkan/build/bloodengine_vulkan.dll` by itself, so `--engine-lib` isn't needed ([286](https://github.com/jjang-ai/bloodengine/issues/286)).

Then [check the server](#check-the-server).

3. **The speed to beat (`V9`).** With the Vulkan build of [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) and a model that you use anyway:

```sh
llama-bench -m model.gguf -ngl 99 -p 512,4096 -n 128
```

With two cards, run it on one and on both. An LM Studio result is fine too: give the model file, context length, reading and writing speed. Add what your card can do: `vulkaninfo > vulkaninfo.txt` (on Windows, most graphics drivers bring it along, otherwise install the Vulkan SDK).

### Images and video

BloodEngine has its own programs for FLUX.2 Klein 4B (images) and Wan 2.1 1.3B (video), on Mac and DGX Spark. There's no Vulkan version, and they don't build in Windows itself. Each has a self-test that needs no model file.

On a DGX Spark or an RTX 50 card with Linux, the `cmake` steps above build it, if CMake finds cuBLASLt (part of the CUDA toolkit). Nobody has reported it from an RTX 50 card yet:

```sh
native/cuda/build/be_diffusion_cli --self-test
```

On a Mac, after the [Mac steps](#mac):

```sh
clang++ -std=c++17 -O3 -fobjc-arc -framework Metal -framework Foundation \
  native/metal/metal_diffusion.mm -o native/metal/build/be_metal_diffusion
native/metal/build/be_metal_diffusion --selftest
```

Post the whole output with your machine (`X14`), also if it doesn't build.

**Not there yet:** a picture from your own words. Both programs take the text as token numbers (`--tokens`), and the server doesn't turn a prompt into those. That's job `X13`.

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

Two scripts do more. Both start and stop their own server and need only Python 3.9:

```sh
python3 scripts/server_test.py --model /path/to/model.gguf   # does chat work? See SERVER-TEST.md
python3 scripts/benchmark.py --model /path/to/model          # how fast is it? See BENCHMARK.md
```

For answers compared with the original model, there is also `scripts/accuracy_test.py` ([how](ACCURACY-TEST.md)).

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
| A1 | **Mac build steps.** `scripts/build_metal_lib.sh` builds the engine library, and the README and [`INSTALL.md`](../INSTALL.md) use it. Missing: someone who follows them from a fresh clone and says what was unclear. An M5 Max is being tried in [277](https://github.com/jjang-ai/bloodengine/issues/277); other Macs are welcome. | mac | part | A new Mac goes from clone to first answer with the README's commands only |
| A2 | **Install guide per machine:** Mac, DGX Spark, RTX 50 / PRO 6000, Windows through WSL. The steps are here and in [`INSTALL.md`](../INSTALL.md), with the usual errors and their fixes. Missing: people who follow them. | any | part | Someone else follows each guide on a clean machine without help |
| A4 | **App reports.** Try the server with Open WebUI, Claude Code, Cline, Continue, llauncher, the OpenAI and Anthropic SDKs: chat, streaming, tools, pictures, cancel. | any GPU | open; DGX Spark is taken ([203](https://github.com/jjang-ai/bloodengine/issues/203)) | One report per app: what works, what breaks, settings used |
| A5 | **Ready-made downloads:** the CLI and GPU libraries as release files for macOS arm64, Linux arm64 and Linux x86-64, with checksums. The [releases](https://github.com/jjang-ai/bloodengine/releases) have Metal and Vulkan. Missing: CUDA, and reports on how the install goes. | mac, spark, bw, vk | part | Install needs no compiler |

## Priority 2: Vulkan, the fourth engine

Vulkan opens BloodEngine to AMD, Intel and older NVIDIA cards. The engine is in `main` since 2 January ([138](https://github.com/jjang-ai/bloodengine/pull/138)) and gives correct words on small models across NVIDIA, AMD and Intel. What it needs most now: speed, and more model families in GGUF.

| # | Job | Needs | Status | Done when |
|---|---|---|---|---|
| V4 | **Formats people already have:** GGUF. Qwen3 works in `Q8_0` ([193](https://github.com/jjang-ai/bloodengine/pull/193)) and `Q4_K_M` ([226](https://github.com/jjang-ai/bloodengine/pull/226)). In review: Qwen3 in `Q6_K`, `Q5_K_M` and `Q5_0`, and Qwen2 in `Q8_0` ([355](https://github.com/jjang-ai/bloodengine/pull/355) to [358](https://github.com/jjang-ai/bloodengine/pull/358)). Missing: other model families and formats. Plan: [175](https://github.com/jjang-ai/bloodengine/issues/175). | vk | part; ask in the plan first | A public GGUF gives the same words as the other engines |
| V5 | **Speed:** cooperative matrices, 8-bit dot products and 16-bit floats where the card has them, with a plain path where it doesn't. Several faster matrix shaders are in ([227](https://github.com/jjang-ai/bloodengine/pull/227), [247](https://github.com/jjang-ai/bloodengine/pull/247), [253](https://github.com/jjang-ai/bloodengine/pull/253), [274](https://github.com/jjang-ai/bloodengine/pull/274), [275](https://github.com/jjang-ai/bloodengine/pull/275)). Cooperative matrices for reading are in as a switch, `BE_VULKAN_COOPMAT=1` ([316](https://github.com/jjang-ai/bloodengine/pull/316)). Wanted: figures with and without it from an RX 7000 or 9000. Plan: [206](https://github.com/jjang-ai/bloodengine/issues/206). | vk | busy; before and after figures from your card help | Before and after figures per vendor, same words |
| V6 | **`run`, `serve` and `--backend vulkan`** with the same flags as the other engines. They work on Linux; `server_test.py` (0.6B/4B/14B) and OpenAI/Anthropic SDK + Ollama checks passed on AMD Strix Halo ([273](https://github.com/jjang-ai/bloodengine/issues/273)), and Windows finds the engine library by itself ([286](https://github.com/jjang-ai/bloodengine/issues/286)). Missing: desktop/editor apps (Open WebUI, Claude Code, Cline, Continue) on an AMD card. | vk | part | The `A4` app checks pass on an AMD card |
| V7 | **Expert models and split memory.** Qwen3 expert models that fit on the card run. Qwen4 is being worked on ([192](https://github.com/jjang-ai/bloodengine/issues/192)): its attention shaders are in, the model is in review ([238](https://github.com/jjang-ai/bloodengine/pull/238)), and normal Qwen4 files need one more kind of attention layer after that. Missing: other families, and part of the model in system RAM for 8 to 16 GB cards. | vk | part | A model larger than the card's memory answers correctly |
| V9 | **Cards and targets.** The engine's checks on your card, its `vulkaninfo` file, and how fast it runs models today in llama.cpp or LM Studio. [Steps](#amd-intel-and-older-nvidia-cards). | vk | open | One report per card; the list of supported cards and the speed to beat follow from them |

## Priority 3: nothing breaks without us noticing

| # | Job | Needs | Status | Done when |
|---|---|---|---|---|
| T1 | **One command for the host tests.** `native/cuda/tests/*.py` run on a CPU, but some need the CUDA headers and nothing says how to set that up. | any | open | One documented command runs them all, or says what is missing |
| T2 | **Host tests and a CUDA compile in CI.** CI builds and tests the Blood packages only. | any | open, after T1 | A pull request that breaks the Spark build fails its check |
| T4 | **Broken-file fuzzing** for the safetensors, GGUF, tokenizer and JSON readers. | any | open | No crash or hang after a long run; each find becomes a test |
| T5 | **Answer-quality check** per model and format against the original weights: distance between predictions plus a small question set. [A first test](ACCURACY-TEST.md) covers one small model in two formats. A script with real questions is in review ([320](https://github.com/jjang-ai/bloodengine/pull/320)). Plan: [309](https://github.com/jjang-ai/bloodengine/issues/309). | any GPU | busy | One table per release; a worse result blocks it |
| T7 | **State-machine checks** (`pkg/verify`) for the batch scheduler, prefix cache and both SSD pools. | any | open | The checker covers every state change |
| T8 | **24-hour soak test:** many users, cancels, long chats, SSD cache full. | any GPU | open; DGX Spark is taken ([204](https://github.com/jjang-ai/bloodengine/issues/204)) | Memory and speed stay level; answers stay right |
| T9 | **Model files people really have.** Run `inspect` on your GGUF and safetensors files and report the ones it refuses or describes wrongly. [228](https://github.com/jjang-ai/bloodengine/issues/228), [291](https://github.com/jjang-ai/bloodengine/issues/291) and [310](https://github.com/jjang-ai/bloodengine/issues/310) are good examples. | any | open | Each find becomes a test |

## Priority 4: frontier models, complete and fast

| # | Job | Needs | Status | Done when |
|---|---|---|---|---|
| M1 | **Full runs of GLM-5.4 and Kimi K3.1** on several Sparks. Their kernels are checked; whole checkpoints aren't yet. | spark | part | Published figures and correct answers |
| M2 | **Shared-step batching for the large hybrid models,** so several users don't wait in line. DeepSeek V4.1 does it since [217](https://github.com/jjang-ai/bloodengine/pull/217). Missing: Hy4.1, where the code is there but switched off until each chat has its own memory, then Qwen4 and the other hybrids, which take one chat at a time. | spark | part | 4 users get the same words as 1, at higher total speed |
| M3 | **Saved prompts for every frontier model,** so a longer chat never reads its whole history again. In the works: smaller saved prompts for Qwen4 ([232](https://github.com/jjang-ai/bloodengine/issues/232); a new file format gets agreed there first), with the first two changes in ([312](https://github.com/jjang-ai/bloodengine/pull/312), [313](https://github.com/jjang-ai/bloodengine/pull/313)), and faster exact repeats ([244](https://github.com/jjang-ai/bloodengine/pull/244)). | spark, mac | part; ask in those issues first | Second turn is fast and exact for each family |
| M4 | **Guessing ahead at temperature above 0** for every drafter, with the same spread of answers. On Spark the code for this now covers more drafters and models than Qwen4; each still needs its test ([210](https://github.com/jjang-ai/bloodengine/pull/210) is open). | spark, mac | part | A statistical test passes; speed shown |
| M5 | **Remaining drafters:** Eagle-3 and LiLiCorr model loading. | spark, mac | open | Each runs a public drafter exactly |
| M6 | **1M-token proof:** find-the-fact tests and saved-prompt replay at 128K, 512K and 1M. | spark, mac | open | Published recall and speed per model |
| M7 | **Pictures in chat on Spark** for every model family that has a vision part. | spark | part | Same answers as the reference code |
| M8 | **`Kimi`, `GLM` and `DeepSeek` tool-call formats tested with real agents.** | any GPU | open | Long agent runs without a broken call |
| M9 | **Qwen4 on NVIDIA cards it doesn't fit,** such as 16 GB ones: busy experts on the card, the rest in normal memory. A first version is in review ([348](https://github.com/jjang-ai/bloodengine/pull/348)). Plan and progress: [182](https://github.com/jjang-ai/bloodengine/issues/182). | bw | busy | Faster than reading them from the SSD, same words |
| M10 | **Gemma 4 on DGX Spark and RTX 50.** It runs on a Mac; the CUDA engine knows Gemma 2 and 3 only. | spark, bw | open | Same words as the reference code |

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
| X3 | **Windows build of the whole program.** `discover`, `serve` and the CUDA engine work on an RTX 5070 Ti ([steps](#rtx-50-in-windows-itself)). Missing: other cards and models, the image, video and sound programs, and no stack use with CUDA 13.4. Plan and progress: [162](https://github.com/jjang-ai/bloodengine/issues/162). | any | busy, and help is wanted; ask in the plan | `discover` runs, then `serve` answers a chat |
| X4 | **Speed per watt:** energy per token next to tokens per second. In review: [321](https://github.com/jjang-ai/bloodengine/pull/321). Plan: [308](https://github.com/jjang-ai/bloodengine/issues/308). | any GPU | busy; you can join there | [The benchmark](BENCHMARK.md) reports it |
| X5 | **Tune itself to the machine:** measure once at first start, keep the best settings. | any GPU | open | Never slower than the defaults |
| X6 | **Sleep and wake:** free the GPU when idle and come back in seconds. An Ollama request with `keep_alive: 0` frees it; doing so by itself after a quiet time is missing. | any GPU | part | Exact answers after wake-up |
| X7 | **Several models at once** on one GPU with a shared memory limit: chat, embeddings, speech. | any GPU | open | Real load and unload through the API |
| X8 | **Live voice chat:** listen, think and speak as one stream, and stop when interrupted. | mac, spark | open | First sound in under a second |
| X9 | **Small chat page** built into the server, off by default. | any | open | First chat without another app |
| X10 | **AMD's own path (HIP / ROCm),** as an engine next to Vulkan. It starts with one kernel on an MI210; the plan is agreed in [283](https://github.com/jjang-ai/bloodengine/issues/283). | vk | busy; other AMD cards can help, ask there | Qwen4 answers correctly on an MI210, faster than through Vulkan |
| X11 | **Phones and tablets:** the Metal engine on iPad and iPhone. | mac | open | A small model answers on the device |
| X12 | **The NPU in Snapdragon phones** as an engine of its own. A prototype runs one small model. The plan is agreed ([270](https://github.com/jjang-ai/bloodengine/issues/270)), `discover` finds the NPU ([how](HEXAGON.md)), and its matrix multiplication is in review ([299](https://github.com/jjang-ai/bloodengine/pull/299)). | any | busy | `serve` answers a chat on the phone's NPU |
| X13 | **Images and video from your own words.** The image and video programs on Mac and Spark take token numbers, and the server hands them the prompt as text. On a Mac it's ignored, and on a Spark the program doesn't know that setting or `--model`. Missing: turn the prompt into tokens with the model's tokenizer, and the same settings for both programs. | mac, spark; the first half on any | open | `/v1/images/generations` and `/v1/videos` draw what the prompt says, on both |
| X14 | **Images and video on more machines.** First a report from an RTX 50 card with Linux ([steps](#images-and-video)), then the Windows build, then Vulkan for AMD, Intel and older NVIDIA cards. | bw, vk | open; tests need no issue first | A picture that matches a Mac's or Spark's from the same seed |

## Priority 7: server and language polish

| # | Job | Needs | Status | Done when |
|---|---|---|---|---|
| D1 | **Examples:** curl, Python, JavaScript for chat, tools, pictures, speech. | any GPU | open | Each one runs as written |
| D2 | **HTTPS and HTTP/2,** or a tested reverse-proxy guide. | any | open | Safe use outside the local machine is documented |
| D3 | **Container files** for Spark and x86-64 with Blackwell. They're in [`packaging/docker`](../packaging/docker). Missing: a report from someone who built and ran one. | spark, bw | part | One command starts `serve` |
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
- [x] Vulkan engine for AMD, Intel and older NVIDIA cards: small dense models end to end, checked against a reference ([`VULKAN.md`](VULKAN.md))
- [x] Vulkan real-card verification across NVIDIA, AMD and Intel ([157](https://github.com/jjang-ai/bloodengine/issues/157), [178](https://github.com/jjang-ai/bloodengine/issues/178), [198](https://github.com/jjang-ai/bloodengine/issues/198), [201](https://github.com/jjang-ai/bloodengine/issues/201))
- [x] Vulkan in CI on Mesa lavapipe: config, GGUF, shader, model and CLI checks when `native/vulkan` or the workflow changes ([202](https://github.com/jjang-ai/bloodengine/issues/202))
- [x] Blackwell kernels for B200, B300 / GB300 and RTX PRO 6000
- [x] Chat server on single Blackwell cards: `serve` answers on RTX 50 cards and on an RTX PRO 6000, where the whole server test passed ([231](https://github.com/jjang-ai/bloodengine/issues/231))
- [x] Tokenizer from `tokenizer.json` and from inside GGUF files
- [x] HTTP/1.1 server with streaming: OpenAI, Responses, Anthropic and Ollama APIs, API keys, metrics
- [x] Tool calls, reasoning blocks, JSON schema output, full sampler set
- [x] [Server test with a small real model](SERVER-TEST.md): start, chat, stream, tool call, JSON schema, cancel, restart
- [x] [Same benchmark for everyone](BENCHMARK.md): one command that records machine, commit, model, flags and the median
- [x] Drafters with exact greedy output: DFlash2, DFly2, DSpark, MTP and copying from the text
- [x] Saved prompts in RAM and on SSD; expert layers streamed from SSD
- [x] Pictures, video, speech in and out, embeddings and reranking
- [x] Clear start-up errors: `serve` names what is missing and the next step when the engine library or the model can't be loaded

Measured figures are in the [results tables](RESULTS.md) and [`CAMPAIGN-MATRIX.md`](CAMPAIGN-MATRIX.md).
