# Vulkan engine

The fourth engine, for graphics cards that have a Vulkan 1.1 driver. It plugs in through the same C ABI v2 (`be_engine_v2_*`) as the CUDA engines.

**Status:** every shader and model check passes on a real NVIDIA GB10 (Linux, driver 580.196.11), with small random models against FP64 references. One published model, Qwen2-0.5B, also writes sensible text there through `bloodengine run`, but its words weren't compared with a reference. AMD and Intel cards haven't been tried, and no speed work has been done.

## What runs

| | Supported | Refused with a message |
|---|---|---|
| Models | Llama, Mistral, Qwen2, Qwen3, OLMo 2, Granite, the text part of Gemma 3, Qwen3 expert models with all experts in device memory (safetensors, one or more files) | every other `model_type`, GGUF |
| Weights | BF16, FP16, FP32, FP8 (E4M3, one per-tensor or per-row weight scale), affine 2, 3, 4, 5, 6 and 8 bits | block FP8 scales, other quantizations |
| Positions | default, `linear`, `llama3` and `yarn` rope, sliding windows | other rope types |
| Running | `run`, `serve`, up to 16 chats, greedy and temperature / top-k / top-p, prompt reuse within a chat | draft models (ignored), SSD prefix cache |

The chat memory is FP32, or FP16 with `BE_VULKAN_KV_FP16=1`: half the memory and twice the context a buffer can hold, for small differences in the logits. A model that has tensors the engine doesn't know is refused, because skipping them gives wrong text.

## Build and use

Needs CMake, `glslangValidator` and `spirv-val` to build. Running it only needs the system's Vulkan loader.

```sh
cmake -S native/vulkan -B native/vulkan/build && cmake --build native/vulkan/build
bloodengine discover
bloodengine run --backend vulkan --model path/to/model --prompt "Hello"
```

The engine library is looked for in `--engine-lib`, `BLOODENGINE_VULKAN_LIB`, next to the program, `native/vulkan/build`, `build`, `/usr/local/lib`, and then where the system looks. `--backend auto` uses Vulkan only when no other engine is there and the device isn't a software driver.

Windows: the engine library also builds with MinGW, and that build gave the same logits as the Linux one under Wine, from a model folder with a non-ASCII name. A build with Visual Studio has flags but hasn't been tried, and neither has a real Windows machine or the `bloodengine` program there.

| Variable | Meaning |
|---|---|
| `BE_VULKAN_DEVICE=N` | use device N of `discover` |
| `BE_VULKAN_CPU_ONLY=1` | software drivers only |
| `BE_PREFILL_CHUNK=N` | prompt tokens per step, 256 by default |
| `BE_VULKAN_KV_FP16=1` | FP16 chat memory |
| `BE_VULKAN_VERBOSE=1` | print how many steps were replayed |
| `BE_VULKAN_REPLAY=0`, `BE_VULKAN_FORCE_STAGING=1`, `BE_VULKAN_MAX_BUFFER=BYTES` | for tests |

## Tests

```sh
native/vulkan/build/be_vulkan_ops_test                      # every shader against FP64, under a second
cd native/vulkan/tests
python3 vulkan_models_test.py ../build/libbloodengine_vulkan.so   # needs torch and transformers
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
