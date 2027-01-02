# Sampled drafting test

`scripts/sampled_drafting_test.py` checks that speculative drafting keeps most of its speed when a request samples (temperature above 0). Coding agents sample, so a build that drafts only on greedy requests looks fast in a greedy benchmark and slow in use.

It starts `bloodengine serve` with drafting on, sends the same code prompt greedy (temperature 0) and sampled (temperature 1.0, top_p 0.95, top_k 20), takes the median decode speed of each over at least 3 requests after a warm-up, and fails when the sampled speed is below a share of the greedy speed. It also fails when `/health` shows that drafting never ran (`specdec.accept_rate` not above 0).

```sh
python3 scripts/sampled_drafting_test.py --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
```

| Option | Meaning |
|---|---|
| `--model <path>` | `.gguf` file or model folder (required) |
| `--engine <path>` | The `bloodengine` program. Default: the one in the repository folder, then `PATH` |
| `--serve-args="..."` | Arguments for `serve`. Default `--spec mtp`. Keep the `=` |
| `--ratio <r>` | Least sampled/greedy speed. Default 0.85 |
| `--tokens <n>`, `--repeats <n>` | Tokens per request (default 400) and requests per mode (default 3, at least 3) |

The default ratio sits between builds without and with the T>0 drafting commits (`spark(w28d)`), measured on one Qwen4-35B-A3B setup. Other models and machines may need their own `--ratio`.

Exit codes: 0 = passed, 1 = failed, 2 = wrong arguments. The decision itself (`judge`, `median_tokens_per_second`) has host-only tests in `scripts/tests/test_sampled_drafting_test.py` that need no model.
