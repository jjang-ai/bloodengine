# Benchmark (T6)

`scripts/benchmark.py` is the shared benchmark: one command that records
machine, git commit, model, serve flags and the median of N runs, so results
from different machines can be compared directly.

## Quick start

```sh
blood build bloodengine.cli.main -o ./bloodengine   # once
python3 scripts/benchmark.py --model /path/to/model
```

Default tier runs `decode_short` (~64 prompt tokens), `decode_med` (~2k) and
`prefill_8k`, 3 reps each, and prints a header block plus a median table.

## Options

| Flag | Meaning |
|---|---|
| `--model <path>` | Model directory or `.gguf` file (required) |
| `--engine <path>` | `bloodengine` binary (default `./bloodengine`, then `PATH`) |
| `--tier full` | Adds `prefill_29k` and `prefill_58k` (needs ~130k context) |
| `--reps <N>` | Runs per test (default 3; median reported) |
| `--serve-args "..."` | Extra args appended to `bloodengine serve`, e.g. `"--spec mtp --kv-cache tq4"` |
| `--port <N>` | Serve port (default: auto) |
| `--json` | Machine-readable output instead of the table |

## Notes

- The script starts and stops its own `bloodengine serve`; no manual server
  needed. Serve logs go to `/tmp/bloodengine-bench-serve.log`.
- Every request carries a unique nonce prefix, so the prefix cache always
  misses and each rep measures a cold prefill.
- Results are comparable only at the same `--tier`, `--reps`, model and
  serve flags — all of which are printed in the header.
- Decode tok/s is throttle-sensitive on laptops: let the machine cool
  (~10 min idle) before a run, and avoid benchmarking right after another
  GPU-heavy task. Interleaved A/B probes beat single cold runs.
- Python 3.9+, standard library only.
