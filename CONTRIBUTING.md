# Contributing to BloodEngine

> **You do not need to write GPU kernels to help.** Hardware verification reports, benchmarks, and model-file compatibility tests from machines we don't own are just as valuable as code PRs. Every verified contributor (PRs and hardware reports) is automatically credited on [`bloodengine.ai/contributors`](https://bloodengine.ai/contributors/) on each release tag.

Canonical URL: `https://bloodengine.ai/contribute.md`
Live Roadmap & Open Jobs: [`docs/ROADMAP.md`](docs/ROADMAP.md)
Engineering Rules: [`AGENTS.md`](AGENTS.md)

---

## 1. Fastest Way to Analyze Your Machine & Start (One Command)

Run the zero-dependency contributor helper from the repo root (Python 3.9+ stdlib only):

```sh
python3 scripts/contribute.py
```

What it does automatically:
1. Probes your OS, CPU, RAM, GPU (`Apple Silicon`, `NVIDIA CUDA`, `Vulkan`), driver versions, and BloodEngine binary/libraries.
2. Matches your exact hardware against open jobs in [`docs/ROADMAP.md`](docs/ROADMAP.md).
3. Optionally runs non-destructive checks (`--run-selftest`, `--model /path/to/model.gguf` for `server_test.py` + `benchmark.py`).
4. Prints a **privacy-sanitized Markdown report** (stripping `$HOME` paths and hostnames) and a ready-to-open GitHub Issue link (or pass `--submit` if `gh` CLI is logged in).

---

## 2. Three Ways to Contribute

### A. Run Hardware Checks & Benchmarks (No Code Needed)
1. Install or build BloodEngine via [`INSTALL.md`](INSTALL.md).
2. Run our three standard verification tools:
   - **Smoke test (8 checks):** `python3 scripts/server_test.py --model /path/to/Qwen3-1.7B-Q8_0.gguf` ([`docs/SERVER-TEST.md`](docs/SERVER-TEST.md))
   - **Shared benchmark (`T6`):** `python3 scripts/benchmark.py --model /path/to/model` ([`docs/BENCHMARK.md`](docs/BENCHMARK.md))
   - **Accuracy parity (`T5`):** `python3 scripts/accuracy_test.py --model /path/to/qwen2-0.5b` ([`docs/ACCURACY-TEST.md`](docs/ACCURACY-TEST.md))
   - **Vulkan card check (`V9`):** `BE_VULKAN_CPU_ONLY=0 BE_VULKAN_DEVICE=0 native/vulkan/build/be_vulkan_ops_test` ([`docs/VULKAN.md`](docs/VULKAN.md))
3. Open a **Hardware Report** issue using our [Hardware Report form](https://github.com/jjang-ai/bloodengine/issues/new?template=hardware_report.yml).

### B. Test Real Model Files (`T9` — No GPU Needed)
```sh
./bloodengine inspect /path/to/any-model.gguf
./bloodengine inspect /path/to/any-model.safetensors
```
`inspect` reads headers only, so even huge checkpoints work on a laptop. Report any valid file it refuses or describes inaccurately.

### C. Claim a Code Job from `docs/ROADMAP.md`
1. Check [open issues](https://github.com/jjang-ai/bloodengine/issues) for the job ID (e.g. `V4`, `V5`, `T1`, `A4`, `M3`). If unclaimed, open a [Job Claim issue](https://github.com/jjang-ai/bloodengine/issues/new?template=job_claim.yml) first so two contributors don't duplicate work.
2. Follow the non-negotiable engineering boundaries in [`AGENTS.md`](AGENTS.md):
   - Core engine logic (`pkg/core`, `pkg/formats`, `pkg/runtime`, `pkg/serve`, `pkg/cli`) is written in Blood (`v0.0.30`).
   - Native Metal / CUDA / Vulkan code stays behind the C11 FFI boundary (`native/include/bloodengine_abi.h`, `bloodengine_engine_abi.h`).
   - Memory estimators are strictly advisory (`blocks_load == false`) — never refuse to load a model.
   - Test odd, unaligned shapes (`137`, `317`, `1025`, `4097` tokens) against FP64 references.
   - CUDA kernels must compile with `-Werror=all-warnings` and `0` stack frame / `0` register spills; Metal 4 NAX kernels must keep verified Metal 3 (`M1–M4`) parity.
3. Run the verification gate before opening a PR:

```sh
blood check
blood lint
blood test --show-output
blood build bloodengine.cli.main -o /tmp/bloodengine-check && rm -f /tmp/bloodengine-check
```

4. Keep PR titles concise (`< 70` chars), include a test that fails without the fix (or `>= 3`-probe median before/after figures for speed PRs), and update [`docs/ROADMAP.md`](docs/ROADMAP.md) if your PR completes a roadmap item.

---

## 3. Codebase Map (60-Second Orientation)

| Path | Ownership |
|---|---|
| `pkg/core/` | Hardware profiles, roofline math, model config, advisory memory planner (`caps: []`) |
| `pkg/formats/` | Binary GGUF v2/v3 & safetensors parsers, per-tensor format detection (`caps: [.Fs]`) |
| `pkg/runtime/` | Native sequence state, MFlashKV prefix cache, Rule-0 SpecDec, continuous batcher, Strata SSD offload |
| `pkg/serve/` | 5-door HTTP/1.1 + SSE server (OpenAI, Responses, Anthropic, Ollama), BPE tokenizer, JSON Schema FSM, tool/reasoning parsers |
| `pkg/cli/` | Unified CLI (`discover`, `inspect`, `plan`, `roofline`, `selftest`, `run`, `serve`) |
| `pkg/{metal,cuda_spark,cuda_blackwell,vulkan}/` | Thin Blood FFI wrappers + C/ObjC bridges |
| `native/{metal,cuda,vulkan,common,include}/` | Native GPU kernels & C11 Engine ABI v2 shared libraries |
| `scripts/` | Verification harnesses (`server_test.py`, `benchmark.py`, `accuracy_test.py`, `contribute.py`, `generate_contributors.py`) |
| `website/` | 5-locale static site templates, Hardware Picker, and dynamic release-driven `/contributors/` page |
