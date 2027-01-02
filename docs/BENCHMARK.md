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
`prefill_8k`, one discarded warmup plus 3 measured reps each, and prints a
header block plus a median table.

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

- The script starts and stops its own `bloodengine serve` (with
  `--max-batch 1` so small machines don't exhaust memory); no manual server
  needed. Serve logs go to the system temp dir as
  `bloodengine-bench-serve.log` (`$TMPDIR` on macOS).
- Every request carries a unique nonce prefix, so the prefix cache always
  misses and each rep measures a cold prefill.
- The printed `repo_commit` is the git HEAD of the checkout containing the
  script — it identifies the source tree, not necessarily the exact binary
  build; `+dirty` marks uncommitted changes to tracked files.
- The prompt corpus is deliberately repetitive, so drafting/speculative
  decoders can look faster on it than on real text — only compare runs
  made with the same `--spec` settings.
- Results are comparable only at the same `--tier`, `--reps`, model and
  serve flags — all of which are printed in the header.
- Decode tok/s is throttle-sensitive on laptops: let the machine cool
  (~10 min idle) before a run, and avoid benchmarking right after another
  GPU-heavy task. Interleaved A/B probes beat single cold runs.
- Serve is launched with the repo root as working directory so the native
  engine library is found; for non-standard installs pass e.g.
  `--serve-args "--engine-lib /path/to/libbloodengine_metal.dylib"`.
- Python 3.9+, standard library only.
