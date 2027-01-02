# AMD HIP engine

Engine 6 discovers AMD GPUs on Linux and connects an explicitly selected HIP library to the BloodEngine C ABI v2.

## Discover devices

```sh
bloodengine discover
```

Discovery loads the installed ROCm HIP runtime at run time, so building the CLI needs no ROCm SDK. The probe reads device properties without selecting a GPU or allocating GPU memory. On a host with an MI210, a discovery line can look like this:

```text
[6] AMD HIP [dev0]:        FOUND  | AMD Instinct MI210 (gfx90a, 104 CUs, mem=64.0 GiB)
```

`FOUND` reports hardware discovery only.

## What runs today

The HIP engine runs dense Qwen3, Qwen2 (without attention biases) and Llama models stored as a single-file `Q8_0` GGUF. Matrices stay `Q8_0` on the GPU; norms, activations and the KV cache are FP32. `--model` takes the `.gguf` file, or a directory that holds exactly one `.gguf` file.

- Each prompt or decode step runs one token at a time on a single GPU. Set `BE_HIP_DEVICE=N` to pick the device (default `0`).
- Chats get one KV slot each. `--max-batch` sets the slot count (default 1, at most 64). When every slot is taken, the chat that has waited longest is dropped.
- The context is `--max-context`, capped at the model's training context. If you don't set it, it is the training context, up to 4096 tokens.
- Within a chat, a new prompt reuses the rows it shares with the previous prompt (`--prefix-cache auto`, `ram` or `off`). SSD prefix caching is rejected.
- Greedy decoding, seeded temperature/top-k/top-p sampling and full-vocabulary logits (used by JSON-schema constrained output) are supported.
- Not supported: split GGUF files, other quantizations, attention biases, MoE, draft models, batched decode across chats, and weights larger than GPU memory.

Llama GGUF files store Q/K rows in the interleaved-pair RoPE order. The loader reorders those rows per head so the split-half RoPE kernel gives the same attention scores.

## Build and test

```sh
cmake -S native/hip -B native/hip/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/hip/build -j
ctest --test-dir native/hip/build --output-on-failure
```

When `hipcc` and `libamdhip64` are found, `libbloodengine_hip.so` links the `gfx90a` kernels (`kernels/q8_0_gemv.hip`, `kernels/dense_ops.hip`) and the model (`hip_dense_model.hip`), with an `RPATH` to the ROCm library directory. Set the target GPUs with `-DBE_HIP_ARCHS`. Pass `-DBE_HIP_BUILD_GPU=OFF`, or build without ROCm, to get a CPU-only library: the ABI loads, and creating an engine returns `BE_ERR_UNSUPPORTED`.

The `ctest` suite needs no GPU:

- `be_hip_config_test` — runs the real C ABI layer against a CPU stand-in for the model. It covers configuration checks, error mapping, slots and eviction, prefix reuse, re-running the prompt's last row for logits, sampling and context limits.
- `be_hip_q8_0_host_test`, `be_hip_gguf_reader_test`, `be_hip_gguf_split_test` — host `Q8_0` layout, single-file GGUF reader, and multi-shard GGUF v2/v3 reader (3D MoE experts, BF16, O(1) `IQ4_NL` PLE row lookup).
- `be_hip_zero_spill_self_test` — self-test of the spill checker.
- With `hipcc`: `be_hip_zero_spill_check` (`q8_0_gemv.hip`: `0` spills, `0` scratch, `0` LDS), `be_hip_dense_ops_zero_spill_check` (`dense_ops.hip`: `0` spills, `0` scratch), and `be_hip_qwen4_ops_zero_spill_check` (`qwen4_ops.hip`: `0` spills, `0` scratch across all 25 kernels).

The GPU binaries are built but not run by `ctest`:

- `be_hip_stream_bench` — STREAM HBM bandwidth ceiling probe.
- `be_hip_q8_0_gemv_test` — `Q8_0` GEMV against CPU FP64 (`--bench` measures HBM bandwidth).
- `be_hip_dense_ops_test` — each dense operator against CPU FP64.
- `be_hip_qwen4_ops_test` — Qwen4 / MoE / Gated DeltaNet / mHC operator suite (`F32`/`BF16` GEMV, top-K router, grouped `Q8_0` MoE GEMV, weighted reduce + shared expert, causal conv1d+SiLU, GDN recurrence, gated RMSNorm, 4-stream mHC collapse/inject, gated-Q scale) against CPU FP64 (`--bench` measures `256E top-8` MoE `Q8_0` GEMV and GDN recurrence on MI210).
- `be_hip_e2e_parity_test` — writes synthetic 2-layer GGUF files (Qwen3 untied, Qwen3 tied, Llama with partial RoPE) and checks prefill, decode, logits, prefix reuse, slot isolation, eviction, sampling and context limits through `libbloodengine_hip.so` against an FP64 reference. `--keep` leaves the GGUF files in the temporary directory.

## Select the native engine

```sh
bloodengine run --backend hip --model path/to/model --prompt "Hello"
```

Use `--backend hip` with `run` or `serve`. Specify the native library with `--engine-lib` or `BLOODENGINE_HIP_LIB`. The loader also searches next to the program, in `native/hip/build` and `build` there, in `~/.bloodengine/lib`, `/usr/local/lib`, and then standard library locations. `--backend auto` is unchanged during bring-up.
