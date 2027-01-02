# Useful-output and needle-recall quality gate (T5)

`scripts/quality_test.py` complements [the strict parity test](ACCURACY-TEST.md) (`scripts/accuracy_test.py`). Where `accuracy_test.py` verifies exact greedy text parity against a pinned BF16 CPU reference fixture, `quality_test.py` verifies that **any** chat model (GGUF or safetensors, any quantization, any backend) produces genuinely useful, non-degenerate answers across short and long contexts.

## Quick start

```sh
python3 scripts/quality_test.py --model /path/to/model.gguf
python3 scripts/quality_test.py --model /path/to/model.gguf --backend vulkan --max-context 16384 --json
```

Compare directly against a second OpenAI-compatible server (for example `llama.cpp` serving the same model file) or against a saved `--json` report so small-model limitations are distinguished from engine bugs:

```sh
python3 scripts/quality_test.py --model /path/to/model.gguf --reference-url http://127.0.0.1:8081
python3 scripts/quality_test.py --model /path/to/model.gguf --reference-report baseline.json
```

When a reference is provided, a case where the reference passed and BloodEngine failed is a **regression** (exit code `1`), whereas a case where both failed is reported as `both_failed` without failing the run.

## Checks

All prompts use a fixed nonce list (`Q1-7A3F` through `Q11-3B8E`) so two runs on different engines or commits remain directly comparable while preventing prompt-cache reuse between cases.

- **`reasoning_math`**: Multi-step arithmetic word problem requiring `FINAL: 320`.
- **`json_extract_schema`**: Strict JSON extraction checking exact keys, types (rejecting stringified numbers or booleans), and values.
- **`needle_1k_mid`**: ~1K-token needle-in-a-haystack passkey recall at 50% depth.
- **`needle_2p8k_late`**: ~2.8K-token needle-in-a-haystack passkey recall at 70% depth.
- **`needle_8k_{start,mid,end}`**: Added automatically when `--max-context >= 10240` (facts at 15%, 50%, and 88% depth).
- **`needle_16k_{start,mid,end}`**: Added automatically when `--max-context >= 20480` (facts at 15%, 50%, and 88% depth).
- **`coding_merge_intervals`** (opt-in via `--run-code`): Pure-Python interval-merging task verified against 6 deterministic test cases (empty, single, unsorted overlapping, touching endpoints, nested, negative/duplicate intervals). Runs in a fresh `python -I` subprocess inside an empty temporary directory with a cleaned environment, AST pre-checks (rejecting imports, dunder attributes, forbidden builtins, and top-level execution), and CPU/memory/file-size/wall-clock limits. **Note:** this is best-effort isolation only, NOT a security sandbox; only pass `--run-code` in environments where running model-generated Python is acceptable.

Every check also enforces:
- Natural EOS termination (`finish_reason == "stop"`).
- Anti-degeneracy checks rejecting both **doubled/tripled adjacent word stutter** and **4-gram repetition collapse**.
- Path-free `--json` reports (never leaks host-local paths or usernames).

## Options

| Flag | Meaning |
|---|---|
| `--model <path>` | Local safetensors folder or `.gguf` file (required). |
| `--engine <path>` | `bloodengine` binary (default `./bloodengine`, then `PATH`). |
| `--backend <name>` | Backend (`auto`, `metal`, `cuda`, `vulkan`). |
| `--engine-lib <path>` | Explicit native engine library path. |
| `--kv-cache <mode>` | KV cache mode (`auto` uses the backend default). |
| `--max-context <N>` | Server context window (default `4096`; `>=10240` adds 8K recall, `>=20480` adds 16K recall). |
| `--seed <int>` | Deterministic seed for greedy decoding (default `0`). |
| `--checks <csv>` | Optional comma-separated subset of checks to run. |
| `--run-code` | Opt-in: enable `coding_merge_intervals` (executes model-written Python with `python -I` in an empty temp dir, clean env, and CPU/memory/time limits; best-effort isolation only, NOT a security sandbox). |
| `--reference-url <url>` | Optional baseline OpenAI-compatible server URL (e.g. `llama.cpp`). |
| `--reference-model <id>` | Model field sent to `--reference-url` (default `reference`). |
| `--reference-report <path>` | Optional saved `--json` report to compare against. |
| `--timeout <seconds>` | Startup and per-request timeout (default `180`). |
| `--json` | Machine-readable, path-free JSON report. |

Exit code `0`: passed with no regressions. Exit code `1`: regression or isolated server failure. Exit code `2`: invalid arguments.

## Host-only regression tests

```sh
python3 -m unittest discover -s scripts/tests -p test_quality_test.py -v
```
