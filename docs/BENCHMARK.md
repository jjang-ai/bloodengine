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
- Each request starts with its own text (run, test and repetition), so no
  request can reuse another one's prompt, also not across sizes. Fixed
  chat-template tokens can still be cached; `cached_tok` in JSON reports the
  median server-reported cached token count.
- `ttft_s` measures time until the client receives its first content or
  reasoning SSE delta, not necessarily engine prefill. `wall_s` measures
  request start through the completed SSE turn; `completion_e2e_tps` is
  usage completion tokens divided by that wall time (includes prefill).
- `prefill_tps` and `decode_tps` now come only from validated server
  phase durations in the final SSE usage chunk. Prefill counts uncached
  prompt tokens; decode counts reported completion tokens. Missing, zero
  or inconsistent timings result in an unavailable phase rate (`null`
  in JSON, `-` in the table), not an estimate from frame arrival spacing.
  The per-phase medians show how many reps had timings (`p/d` column;
  `prefill_timing_reps` and `decode_timing_reps` in JSON). Short prefill
  probes suppress decode rates as before.
- `burst` counts multi-token reps delivered in a single content frame or
  with a buffered-looking stream (at least eight completion tokens, first
  content after 90% of wall time, content span at most 10% of wall time).
  This is a delivery heuristic, not proof of where buffering occurred.
  A server may complete inference and then send dozens of frames together;
  calculating (tokens - 1) / (last frame - first frame) can produce impossible
  rates. `stream_span_s`, `content_frames`, and `server_timing_status_counts`
  are retained in JSON for diagnostics. Compare the new server-derived
  phase rates only with other reports using the same timing basis.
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
- The engine library is found next to the program, also in the repo's build
  folders; for a program built somewhere else pass e.g.
  `--serve-args "--engine-lib /path/to/libbloodengine_metal.dylib"`.
- Python 3.9+, standard library only. Host-only regression tests:
  `python3 -m unittest discover -s scripts -p test_benchmark.py`.
