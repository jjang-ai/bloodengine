# Vulkan engine

The fourth engine, for graphics cards that have a Vulkan 1.1 driver. It plugs in through the same C ABI v2 (`be_engine_v2_*`) as the CUDA engines.

**Status:** every shader and model check passes on real hardware across all three GPU vendors: NVIDIA's GB10 and an RTX A4500 on Linux, an AMD BC-250 on Linux, an Intel Arc 140T and an Arc Pro B70 on Linux, and an RX 7900 XTX and a Quadro RTX 4000 on Windows 11. All but the GB10 were run by testers ([157](https://github.com/jjang-ai/bloodengine/issues/157), [178](https://github.com/jjang-ai/bloodengine/issues/178), [198](https://github.com/jjang-ai/bloodengine/issues/198), [201](https://github.com/jjang-ai/bloodengine/issues/201), [351](https://github.com/jjang-ai/bloodengine/issues/351)). Qwen2-0.5B gives the reference's words on the four Linux machines (plus Qwen3-1.7B server checks on the Arc 140T), and Qwen2.5-0.5B and Qwen3-0.6B do on the RX 7900 XTX. Early speed work has started (16-byte weight reads in #227; `V5` plan in #206).

## What runs

| | Supported | Refused with a message |
|---|---|---|
| Models | Llama, Mistral, Qwen2, Qwen3, OLMo 2, Granite, the text part of Gemma 3, Qwen3 expert models with all experts in device memory (safetensors, one or more files); dense Qwen2 Q8_0, dense Qwen3 Q8_0, Q4_K_M, Q5_0, Q5_K_M or Q6_K, `qwen3moe` Q8_0 or Q4_K_M (single GGUF v3 file) | other GGUF architectures or quantizations; every other `model_type` |
| Weights | BF16, FP16, FP32, FP8 (E4M3, one per-tensor or per-row weight scale), affine 2, 3, 4, 5, 6 and 8 bits; Q8_0 for dense Qwen2/Qwen3, mixed Q4_K/Q6_K or Q5_0/Q6_K or Q5_K/Q6_K or Q6_K GGUF for dense Qwen3; Q8_0 or mixed Q4_K/Q6_K GGUF for `qwen3moe` | block FP8 scales, other quantizations |
| Positions | default, `linear`, `llama3` and `yarn` rope, sliding windows | other rope types |
| Running | `run`, `serve`, up to 64 chats, greedy and temperature / top-k / top-p, prompt reuse within a chat | draft models (ignored), SSD prefix cache |

The chat memory is FP32, or FP16 with `BE_VULKAN_KV_FP16=1`: half the memory and twice the context a buffer can hold, for small differences in the logits. A model that has tensors the engine doesn't know is refused, because skipping them gives wrong text.

The first V4 GGUF path ([#175](https://github.com/jjang-ai/bloodengine/issues/175)) reads a single dense Qwen3 Q8_0 file. The original signed bytes and FP16 block scale are losslessly repacked into the existing 8-bit affine shader layout (32 code bytes and two FP32 values per 32 weights, instead of the GGUF's 34 bytes). This is a correctness-first implementation, not the final compact or fast kernel. The Q4_K_M path handles Q4_K and Q6_K tensors with lossless repacking into existing packed affine4 and affine6 shaders: 192 and 320 bytes per 256 weights, respectively (versus 144 and 210 in the file). The Q5_K_M path handles Q5_K and Q6_K tensors using the existing affine5 and affine6 kernels, respectively: 224 and 320 bytes per 256 weights (versus 176 and 210 in the file). Q5_0 uses packed affine5 (28 bytes per 32 values versus 22 in GGUF) and permits Q6_K embedding/output. Q6_K files use the same affine6 repacker. Dense Qwen2 Q8_0 uses existing Qwen2 execution with Q/K/V biases and split-half RoPE; no Qwen2 K-quant support. No shared shader changes. Other GGUF formats, split files, partial RoPE, and sparse or sliding-window Qwen3 are rejected rather than guessed.

Single-file `qwen3moe` GGUF models (Q8_0 and Q4_K_M, including its Q6_K tensors) use the same repackers and the existing `qwen3_moe` execution path. GGUF stores each layer's experts one after another, as that path expects. An expert tensor over the 1 GiB buffer limit is cut between experts. The chosen experts' weights are normalized, as in llama.cpp. Before allocating, the loader adds up repacked weights, one chat's memory and scratch. When that estimate is larger than the device-local memory, it prints a warning naming both sizes and loads the model anyway. Experts use the same allocator as dense weights, so what doesn't fit in device memory goes to host memory. Qwen3-30B-A3B needs about 23.8 GiB (Q4_K_M) or 35.6 GiB (Q8_0) for weights, plus 1.5 GiB per 8,192-token chat in FP32. Split files, expert offloading, MXFP4, `qwen35moe`, shared experts and rope scaling aren't supported. Qwen3-30B-A3B Q4_K_M GGUF has been verified on AMD Radeon 8060S (Strix Halo) against an FP64 reference.

Qwen4 support ([#192](https://github.com/jjang-ai/bloodengine/issues/192)) currently runs only safetensors models made entirely of `linear_attention` layers (single chat). Standard Qwen4 checkpoints use `indexed_attention` on every fourth layer by default (and may include PLE layers), which are refused until those layers are implemented.

## Build and use

Needs CMake, `glslangValidator` and `spirv-val` to build. Running it only needs the system's Vulkan loader.

```sh
cmake -S native/vulkan -B native/vulkan/build && cmake --build native/vulkan/build
bloodengine discover
bloodengine run --backend vulkan --model path/to/model --prompt "Hello"
```

The engine library is looked for in `--engine-lib`, `BLOODENGINE_VULKAN_LIB`, next to the program, in `native/vulkan/build` and `build` there, in `~/.bloodengine/lib`, `/usr/local/lib`, and then where the system looks. `--backend auto` uses Vulkan only when no other engine is there and the device isn't a software driver.

Windows: see [On Windows](#on-windows). `serve --backend vulkan` has answered chats there on an RTX 4070 Laptop ([290](https://github.com/jjang-ai/bloodengine/issues/290)), started with `--engine-lib native/vulkan/build/bloodengine_vulkan.dll`. On Windows it now finds `bloodengine_vulkan.dll` and `libbloodengine_vulkan.dll` by itself ([286](https://github.com/jjang-ai/bloodengine/issues/286)).

| Variable | Meaning |
|---|---|
| `BE_VULKAN_DEVICE=N` | use device N of `discover` |
| `BE_VULKAN_CPU_ONLY=1` | software drivers only |
| `BE_PREFILL_CHUNK=N` | prompt tokens per step; without it the engine starts at 32 and goes up to 256 as the measured time allows |
| `BE_VULKAN_KV_FP16=1` | FP16 chat memory |
| `BE_VULKAN_COOPMAT=1` | opt-in `VK_KHR_cooperative_matrix` prefill (multiplies in FP16 with FP32 accumulation, so outputs differ slightly from default and can vary with `BE_PREFILL_CHUNK` since steps under 16 tokens use the other shaders; inputs and BF16 weights above `65,504` in magnitude are clamped silently to `[-65504, 65504]`) |
| `BE_VULKAN_SDPA_PARTS=N` | attention cuts a chat into up to N pieces (default 32), which run side by side when a step has one token per chat; 0 keeps one workgroup per head |
| `BE_VULKAN_PLAIN=1` | only the plain shaders, to compare speed or results |
| `BE_VULKAN_VERBOSE=1` | print how many steps were replayed |
| `BE_VULKAN_REPLAY=0`, `BE_VULKAN_FORCE_STAGING=1`, `BE_VULKAN_MAX_BUFFER=BYTES` | for tests |
| `BE_VULKAN_MOE_MEMORY=BYTES` | memory the `qwen3moe` GGUF memory warning takes as available, instead of the device-local heaps; it only affects the warning |

## Tests

```sh
ctest --test-dir native/vulkan/build --output-on-failure     # config and GGUF CPU-only checks
native/vulkan/build/be_vulkan_ops_test                      # every shader against FP64, under a second
native/vulkan/build/be_vulkan_qwen4_gdn_test                # Qwen4 conv1d/GDN gated RMSNorm and hyper-connection shaders against FP64
cd native/vulkan/tests
python3 vulkan_qwen4_model_test.py ../build/libbloodengine_vulkan.so  # Qwen4 linear-attention models, needs torch and transformers
python3 vulkan_models_test.py ../build/libbloodengine_vulkan.so   # needs torch and transformers
python3 vulkan_gguf_q8_models_test.py ../build/libbloodengine_vulkan.so   # synthetic Q8_0, FP64 parity
python3 vulkan_gguf_q8_models_test.py ../build/libbloodengine_vulkan.so --qwen2  # Qwen2 biased QKV, FP64 parity
python3 vulkan_gguf_q4_models_test.py ../build/libbloodengine_vulkan.so   # mixed Q4_K/Q6_K, FP64 parity
python3 vulkan_gguf_q4_models_test.py ../build/libbloodengine_vulkan.so --q6-only  # Q6_K, FP64 parity
# Optional pinned published-model test (uses a real Vulkan GPU, no download):
python3 vulkan_gguf_q8_live.py --model /path/to/Qwen3-0.6B-Q8_0.gguf --library ../build/libbloodengine_vulkan.so --device 0
python3 vulkan_gguf_qwen2_live.py --model /path/to/qwen2.5-0.5b-instruct-q8_0.gguf --library ../build/libbloodengine_vulkan.so --device 0
python3 vulkan_gguf_qwen2_reference.py --model /path/to/qwen2.5-0.5b-instruct-q8_0.gguf --output /path/to/new/qwen2-reference-dir
python3 vulkan_gguf_qwen2_live.py --variant 1.5b --model /path/to/qwen2.5-1.5b-instruct-q8_0.gguf --library ../build/libbloodengine_vulkan.so --device 0
# Optional real-model Linux CLI and loopback server validation, using embedded GGUF tokenizer.
python3 vulkan_gguf_qwen2_cli.py --model /path/to/qwen2.5-0.5b-instruct-q8_0.gguf --library ../build/libbloodengine_vulkan.so --cli /path/to/bloodengine --device 0
python3 vulkan_gguf_q4_live.py --model /path/to/Qwen3-4B-Q4_K_M.gguf --library ../build/libbloodengine_vulkan.so --device 0
python3 vulkan_gguf_q6_live.py --model /path/to/Qwen3-4B-Q6_K.gguf --library ../build/libbloodengine_vulkan.so --device 0
# Optional independent FP64 reference: needs gguf and PyTorch, same pinned file.
python3 vulkan_gguf_q4_reference.py --model /path/to/Qwen3-4B-Q4_K_M.gguf --output /path/to/new/reference-dir
python3 vulkan_gguf_q4_reference.py --q6-only --model /path/to/Qwen3-4B-Q6_K.gguf --output /path/to/new/q6-reference-dir
python3 vulkan_gguf_q4_models_test.py ../build/libbloodengine_vulkan.so --q5  # mixed Q5_K/Q6_K, FP64 parity
python3 vulkan_gguf_q5_live.py --model /path/to/Qwen3-4B-Q5_K_M.gguf --library ../build/libbloodengine_vulkan.so --device 0
python3 vulkan_gguf_q4_reference.py --q5 --model /path/to/Qwen3-4B-Q5_K_M.gguf --output /path/to/new/q5-reference-dir
python3 vulkan_gguf_q4_models_test.py ../build/libbloodengine_vulkan.so --q50  # mixed Q5_0/Q6_K, FP64 parity
python3 vulkan_gguf_q50_live.py --model /path/to/Qwen3-4B-Q5_0.gguf --library ../build/libbloodengine_vulkan.so --device 0
python3 vulkan_gguf_q4_reference.py --q50 --model /path/to/Qwen3-4B-Q5_0.gguf --output /path/to/new/q50-reference-dir
python3 vulkan_gguf_moe_models_test.py ../build/libbloodengine_vulkan.so   # synthetic qwen3moe Q8_0 and Q4_K_M, FP64 parity, needs NumPy
python3 vulkan_gguf_moe_live.py --model /path/to/Qwen3-30B-A3B-Q4_K_M.gguf --library ../build/libbloodengine_vulkan.so --device 0 --safetensors /path/to/Qwen3-30B-A3B
python3 vulkan_gguf_moe_expert_order_check.py --model /path/to/Qwen3-30B-A3B-Q4_K_M.gguf --safetensors /path/to/Qwen3-30B-A3B  # CPU only; one shard is enough
python3 vulkan_cli_test.py path/to/bloodengine ../build/libbloodengine_vulkan.so
```

### On a real card (AMD, Intel or NVIDIA, Linux)

The Python tests use the software driver unless told otherwise. The test models are small and random, and need under 1 GB of card memory.

```sh
# Debian/Ubuntu: cmake g++ glslang-tools spirv-tools vulkan-tools, plus mesa-vulkan-drivers for AMD and Intel
vulkaninfo --summary                                        # the card must be listed, note its number
export BE_VULKAN_CPU_ONLY=0 BE_VULKAN_DEVICE=0              # with two cards, run once with 0 and once with 1
native/vulkan/build/be_vulkan_ops_test
cd native/vulkan/tests
python3 -m venv /tmp/vk && /tmp/vk/bin/pip install torch transformers safetensors numpy
/tmp/vk/bin/python vulkan_models_test.py ../build/libbloodengine_vulkan.so
```

The plain CPU build of torch is enough: it only works out the reference. The output must name the card, not `llvmpipe`. A useful report has the `vulkaninfo --summary` text (card, driver name and version) and the whole output of both tests, passed or failed. One model runs on one card: two cards don't share a model yet.

### On an Android phone

One tester has run the checks on a Galaxy S23 Ultra (Adreno 740, Android 16): all shader and model checks pass ([242](https://github.com/jjang-ai/bloodengine/issues/242)). In [Termux](https://termux.dev), from the top of the clone:

```sh
pkg install clang cmake ninja glslang spirv-tools
cmake -G Ninja -S native/vulkan -B native/vulkan/build && cmake --build native/vulkan/build -j 4
BE_VULKAN_CPU_ONLY=0 BE_VULKAN_DEVICE=0 native/vulkan/build/be_vulkan_ops_test
```

The output must name the phone's GPU. Without `-G Ninja`, CMake looks for `make`, which Termux doesn't install with it. The engine uses Android's own Vulkan driver, so no driver package is needed.

- **Model checks:** they need PyTorch. The tester ran them on a computer that passed each engine call on to the phone; that bridge isn't in this repository.
- **The `bloodengine` program:** it builds on that phone too, with `--target aarch64-unknown-linux-android28` ([259](https://github.com/jjang-ai/bloodengine/pull/259)). Blood has no Android release, so its Linux one needs extra setup in Termux that isn't written down here yet.
- **Speed to beat (`V9`):** llama.cpp's Vulkan build crashed on this phone until `GGML_VK_SPIRV_OPT=0` was set. [243](https://github.com/jjang-ai/bloodengine/issues/243) has the figures and the `vulkaninfo`.

### On Windows

Testers have run all of this on Windows 11: with an RX 7900 XTX, once built with Visual Studio 2026 by the steps below and once with LLVM-MinGW, and with a Quadro RTX 4000, built with Visual Studio 2022.

Install these first, all 64-bit:

- Visual Studio 2022 or newer, or its Build Tools, with "Desktop development with C++" (that brings CMake and Ninja)
- the Vulkan SDK from vulkan.lunarg.com, which has `glslangValidator`, `spirv-val` and `vulkaninfo`
- Python 3.11 or newer, and Git
- the newest graphics driver from the card's maker

Then, in the "x64 Native Tools Command Prompt", from the top of the clone:

```bat
vulkaninfo --summary
cmake -G Ninja -S native/vulkan -B native/vulkan/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/vulkan/build

set BE_VULKAN_CPU_ONLY=0
set BE_VULKAN_DEVICE=0
native\vulkan\build\be_vulkan_ops_test.exe

py -3 -m venv %TEMP%\vk
%TEMP%\vk\Scripts\pip install torch transformers safetensors numpy
%TEMP%\vk\Scripts\python native\vulkan\tests\vulkan_models_test.py native\vulkan\build\bloodengine_vulkan.dll
```

With MinGW (GCC or Clang) the same two `cmake` lines work in its own shell. The library is then called `libbloodengine_vulkan.dll`, and needs the compiler's runtime DLLs next to it, or `-DCMAKE_SHARED_LINKER_FLAGS=-static` in the first line.

`BE_VULKAN_DEVICE` is the number from `vulkaninfo --summary`. Without `BE_VULKAN_CPU_ONLY=0` the model checks look for a software driver, and Windows has none. To run only some of the checks, put their names at the end, for example `llama qwen3-affine4 sessions`. A useful report has the `vulkaninfo --summary` text, the compiler version and the whole output of the build and both tests.
