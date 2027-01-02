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
| `--power <mode>` | Power/energy telemetry: `auto` (default, best-effort) or `off` (`X4`) |
| `--gpu-index <ID>` | Single GPU index/ID to sample power from (`nvidia-smi -i` or DRM `cardN`; default: `CUDA_VISIBLE_DEVICES` / `0` for NVIDIA, single-card only for DRM) |
| `--idle-power-s <S>` | Seconds to measure baseline `idle_w` before the suite (default `3.0`, `0` to skip) |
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
- `--serve-args "--api-key KEY"` starts serve with a key: the script sends
  it as a Bearer token on every request, prints it as `<api-key>` in the
  header and progress log, and stops at once if serve rejects it.
- Decode tok/s is throttle-sensitive on laptops: let the machine cool
  (~10 min idle) before a run, and avoid benchmarking right after another
  GPU-heavy task. Interleaved A/B probes beat single cold runs.
- The engine library is found next to the program, also in the repo's build
  folders; for a program built somewhere else pass e.g.
  `--serve-args "--engine-lib /path/to/libbloodengine_metal.dylib"`.
- **Speed per watt (`X4`):** In `--power auto` mode (default), the benchmark
  measures a baseline `idle_w` before the suite and probes a single active GPU
  sensor in priority order: a persistent `nvidia-smi -i <gpu> -lms 100` reader,
  Linux DRM `hwmon` (`energy1_input`, `power1_average`, or `power1_input` for
  AMD `amdgpu` and Intel `xe`/`i915`), or Intel RAPL
  (`/sys/class/powercap/intel-rapl:0/energy_uj`, when readable).
  Prefill and decode energy are measured separately: `prefill_*` rows integrate
  only up to the first token (`J/tok` over uncached prompt tokens, `t/s/W` from
  `prefill_tps / power_w`), while `decode_*` rows integrate only after the first
  token (`J/tok` over completion tokens, `t/s/W` from `decode_tps / power_w`).
  Polled gauges require at least 3 samples in the phase window (`pwr_n` column);
  short or buffered requests with fewer samples print `-` instead of fabricating
  an exact figure. Exact hardware energy counters (`intel-rapl`, DRM
  `energy1_input`) report `pwr_n = 2` (start and end counter snapshots). On
  buffered or single-frame streams where delivery hides the prefill/decode
  boundary, both prefill and decode power metrics are suppressed to `-`. On
  multi-card Linux DRM systems where `--gpu-index` is not specified, the sensor
  reports `unavailable` rather than guessing `cardN`. Prefill `J/tok` requires
  a validated cached-token count (from server `timings` or
  `usage.prompt_tokens_details.cached_tokens`) and stays `-` when unknown or
  fully cached. Both `power_sensor` and `idle_w` are printed directly in the
  table and JSON so card power and CPU package power are never compared across
  sensors. Missing or root-only sensors (such as Linux `0400` RAPL) gracefully
  report `null` / `-` and never fail a run.
- Python 3.9+, standard library only. Host-only regression tests:
  `python3 -m unittest discover -s scripts -p test_benchmark.py`.
