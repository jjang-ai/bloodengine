# Accuracy regression test (T5)

This test answers a different question from [the server smoke test](SERVER-TEST.md): does a loaded model reproduce a reference built from the original checkpoint, with the same tokenization and sampling policy? It doesn't assume that a small model answers factual questions correctly.

The first fixture pins [Qwen/Qwen2-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2-0.5B-Instruct) at revision `c540970f9e29518b1d8f06ab8b24cba66ad77b6d`, its BF16 safetensors and tokenizer/config assets by SHA-256, and one exact BF16 GGUF conversion. Models are not distributed or downloaded by the runner. Build BloodEngine and the native library for your machine first.

```sh
python3 scripts/accuracy_test.py --model /path/to/qwen2-0.5b
python3 scripts/accuracy_test.py --model /path/to/qwen2-0.5b-bf16.gguf --json
```

The runner verifies the artifact manifest before inference, uses a newly owned local server (batch 1, context 4096, speculation off), invokes the raw `/v1/completions` API with the reference's exact ChatML prompt, and stops only its own process. On a machine already serving other workloads, select a free GPU first. Existing endpoints are not reused. It uses Python 3.9+ and standard library only.

Each case checks:

1. Exact prompt **token IDs** from `/tokenize`, not just the length.
2. The actual completion's prompt-token accounting.
3. Exact decoded completion text and finish reason (no stripping whitespace).
4. Optionally the first unpenalized token's raw logprob within a configurable tolerance.

All cases explicitly set temperature 0, top-p 1, top-k 0, min-p 0, typical-p 1, tail-free sampling 1, DRY multiplier 0, XTC probability 0, empty logit bias, presence/frequency penalty 0, a repetition penalty and `repetition_penalty_prompt:true`. The reference's checkpoint has a 1.1 repetition penalty by default, while some model formats or servers default to 1.0. The CPU greedy reference sets top-p and typical-p to 1, top-k to 0 and min-p to disabled (None); Blood-specific DRY/XTC/TFS controls are neutral in the API request. These are **different inference policies** even with greedy decoding. Both are tested here, not mixed together. In particular the CPU reference for the arithmetic prompt is "52" at 1.0 and "32" at 1.1. Neither is the mathematically correct answer (42); this is an exact parity gate, not a model-quality score.

The fixture records generated token IDs for reference provenance (including terminal EOS); the completion API doesn't expose those IDs, so the runner only claims exact decoded text for generated output. The optional unpenalized first-token logprob probe identifies the emitted token and its log probability; it is not a full-logit comparison. A requested missing or unsupported logprob is a failing test, not a pass. Penalized raw-logit comparisons are intentionally not performed because raw logits and processed sampling scores have different meanings.

| Option | Meaning |
|---|---|
| `--model <path>` | Local source checkpoint folder or exact BF16 GGUF (required). |
| `--engine <path>` | BloodEngine executable (repository build, then PATH by default). |
| `--engine-lib <path>` | Native engine library, if necessary for an isolated checkout. |
| `--reference <path>` | JSON fixture; defaults to the pinned Qwen2 reference. |
| `--backend <name>` | Backend (auto by default; e.g. vulkan on the Vulkan development branch). |
| `--kv-cache <mode>` | BF16 by default; use auto if the target backend uses its own default (e.g. FP32 Vulkan). |
| `--policy {all,unpenalized,checkpoint}` | Run both explicit penalties by default. |
| `--logprobs` | Require real unpenalized first-token logprob and token identity. |
| `--logprobs-tolerance <number>` | Optional absolute tolerance (default 0.1). |
| `--timeout <seconds>` | Timeout for startup or request (default 120). |
| `--json` | Structured results, with public checkpoint provenance, hashes, policies, exact synthetic output and statuses; no host-local paths. |

Exit code 0: every requested case passed. Exit 1: regression, required API support missing, or isolated server failed. Exit 2: invalid arguments, fixture or hash mismatch. Do not compare differently quantized weights using this fixture, or regenerate an expected answer from BloodEngine itself. A quantized model needs a separate appropriate reference; this particular GGUF is an unquantized BF16 conversion.

## Reproduce the CPU reference

The checked fixture was generated on CPU with FP32 compute using PyTorch 2.13.0+cu130 (GPU unused) and Transformers 5.17.0. The optional reference generator requires PyTorch and Transformers; the main test runner doesn't. Supply only local model assets, and never substitute a different revision or tokenizer. The included GGUF hash was produced using llama.cpp converter revision `42adf019f76013dac873b5b43950d54d5ab27216`, `convert_hf_to_gguf.py --outtype bf16`, with the pinned original model. Verify the exact GGUF hash, not just the file extension. Different converter versions or metadata can produce different file hashes; use that exact artifact or generate a new, clearly named local reference from the original weights and record converter provenance.

```sh
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python3 scripts/generate_accuracy_reference.py \
  --model /path/to/qwen2-0.5b \
  --model-id Qwen/Qwen2-0.5B-Instruct \
  --revision c540970f9e29518b1d8f06ab8b24cba66ad77b6d \
  --gguf /path/to/qwen2-0.5b-bf16.gguf \
  --output /path/to/local-reference.json
```

The optional GGUF must have been converted from exactly those source weights; the generator records the content hash supplied, not proof of converter equivalence. Compare the newly generated reference against the committed one before adopting it. A future fixture can expand the question set and report predictions across additional architectures; this first fixture is not a complete T5 release gate.

## Host-only regression tests

```sh
python3 -m unittest discover -s scripts/tests -p test_accuracy_test.py -v
```

The integration tests use a synthetic process and localhost HTTP server to prove that strict mismatch, tokenizer, prompt-count, invalid-logprob and hash errors fail the CLI, and that the owned process is cleaned up. They do not prove native GPU execution.
