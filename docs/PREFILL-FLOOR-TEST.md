# Prefill floor test

`scripts/prefill_floor_test.py` checks that a long prompt is prefilled on the fast path. Agents send prompts of tens of thousands of tokens, and a slow path there shows as a long wait before the first token while decode speed looks normal.

It starts `bloodengine serve`, sends one prompt of about 24,500 tokens made of words that each carry a random number (so no prefix cache can hold any of it), streams the reply, and takes the time to the first token. Prompt tokens divided by that time is the cold prefill speed. The test fails below a floor.

```sh
python3 scripts/prefill_floor_test.py --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
```

| Option | Meaning |
|---|---|
| `--model <path>` | `.gguf` file or model folder (required) |
| `--engine <path>` | The `bloodengine` program. Default: the one in the repository folder, then `PATH` |
| `--serve-args="..."` | More arguments for `serve`, for example `--serve-args="--kv-cache fp8"`. Keep the `=` |
| `--floor <n>` | Least prefill tok/s. Default 1500 |
| `--window <n>` | `--max-context` for the server |
| `--timeout <s>` | Seconds to wait for a start or an answer. Default 900 |

It catches a build where the dense GGUF integer path takes chunks larger than it was built for (the missing cap that commit `ce5f2f2`, "GGUF MMQ2 cap", added). The default floor sits between a build with that cap and one without, on one Qwen4-35B-A3B setup. Other models and machines may need their own `--floor`.

Exit codes: 0 = passed, 1 = failed, 2 = wrong arguments. The decision itself has host-only tests in `scripts/tests/test_prefill_floor_test.py` that need no model.
