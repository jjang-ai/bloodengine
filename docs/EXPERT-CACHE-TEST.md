# Expert cache test

When a Qwen4 GGUF doesn't fit on an NVIDIA card, the engine keeps every expert in pinned normal memory and the busy ones on the card as well. In steps of up to 16 tokens, as when writing an answer, each layer first copies the experts it is missing to the card, up to 32 of them. Longer prompt steps read missing experts straight from normal memory. `scripts/expert_cache_test.py` checks that this changes no answer.

It starts `bloodengine serve` twice, without the cache and with it, asks both the same six questions at temperature 0, and compares the texts. Both runs use `BE_QWEN4_STEADY_FP8=1`, because without it two starts can already differ on prompts of more than about 64 tokens. Both also read prompts in steps of 2048 tokens and run with `--spec off`. With drafting, the answer to the longest prompt, about 6,000 tokens, can change from one request to the next without the cache too.

```sh
python3 scripts/expert_cache_test.py --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
```

| Option | Meaning |
|---|---|
| `--model <path>` | Qwen4 `.gguf` file (required) |
| `--engine <path>` | The `bloodengine` program. Default: the one in the repository folder, then `PATH` |
| `--serve-args="..."` | More arguments for `serve`, for example `--serve-args="--spec on"`. Keep the `=` |
| `--reference card\|ram` | What to compare with. `card` (default) loads every expert onto the card. Where that doesn't fit, `ram` reads every expert from normal memory, without moving any |
| `--tokens <n>` | Longest answer. Default 256 |
| `--timeout <s>` | Seconds to wait for a start or an answer. Default 900 |

Exit codes: 0 = passed, 1 = failed, 2 = wrong arguments. The comparison has host-only tests in `scripts/tests/test_expert_cache_test.py`. `native/cuda/tests/spark_qwen4_expert_cache.py` runs the cache itself on the CPU with a mock GPU that does its copies late.

## Settings

`--expert-offload auto` (the default) uses the cache when the model is larger than the free card memory. `ram` always uses it, `off` never does.

It needs as much free normal memory as the experts are large, about 17 GB for a 4-bit file, and 2 GB to spare. With less, `auto` stops with a message that says how much is needed and how much is free. `ram` warns and tries it anyway, which on Linux can freeze the computer. Cards that share memory with the processor, such as in a DGX Spark, never use it on their own.

| Setting | Meaning |
|---|---|
| `BE_EXPERT_VRAM_MB` | Most card memory for the cache. Default: all that is left after the reserve |
| `BE_EXPERT_RESERVE_MB` | Card memory to leave free when the cache is filled. Default 1024 |
| `BE_PREFILL_CHUNK` | Most prompt tokens to read in one step. Default 2048 with the cache on. Less leaves room for more experts: answers come a little faster, long prompts are read more slowly |
| `BE_Q4_FETCH=0` | Compute straight from normal memory instead of copying missing experts to the card first. Slower |
