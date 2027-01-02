#!/usr/bin/env python3
"""Host-only regressions for the T6 benchmark's SSE timing contract.

Run with python3 -m unittest discover -s scripts -p test_benchmark.py.
No model, GPU, network access beyond the synthetic loopback server, or
third-party dependencies are needed.
"""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import benchmark


def content(piece):
    return {"choices": [{"delta": {"content": piece}}]}


def usage_frame(prompt, completion, timings=None, cached=None):
    usage = {"prompt_tokens": prompt, "completion_tokens": completion,
             "total_tokens": prompt + completion}
    if cached is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    frame = {"choices": [], "usage": usage}
    if timings is not None:
        frame["timings"] = timings
    return frame


def server_timings(pn=94, dn=128, pm=20, dm=600, cache=0):
    return {"prompt_n": pn, "predicted_n": dn, "prompt_ms": pm,
            "predicted_ms": dm, "cache_n": cache}


class TimedResponse:
    def __init__(self, clock, events):
        self.clock = clock
        self.events = events

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def __iter__(self):
        for elapsed, event in self.events:
            self.clock[0] = elapsed
            data = "[DONE]" if event == "[DONE]" else json.dumps(event)
            yield ("data: " + data + "\n").encode()


class BenchmarkTimingTest(unittest.TestCase):
    def request(self, events):
        clock = [0.0]
        response = TimedResponse(clock, events)
        with mock.patch.object(benchmark, "MODEL_ID", "tiny", create=True), \
                mock.patch.object(benchmark.time, "perf_counter",
                                  side_effect=lambda: clock[0]), \
                mock.patch.object(benchmark.urllib.request, "urlopen",
                                  return_value=response):
            return benchmark.chat("http://unused", "prompt", 128, 1)

    def burst(self, timings=None, cached=None):
        return self.request([
            (0.6900, content("first")),
            (0.6902, content("second")),
            (0.6904, content("last")),
            (0.6905, usage_frame(94, 128, timings, cached)),
            (0.6910, "[DONE]"),
        ])

    def test_buffered_frames_do_not_inflate_decode(self):
        r = self.burst()
        self.assertAlmostEqual(r["ttft_s"], 0.6900)
        self.assertAlmostEqual(r["wall_s"], 0.6910)
        self.assertAlmostEqual(r["stream_span_s"], 0.0004)
        self.assertAlmostEqual(r["completion_e2e_tps"], 128 / 0.6910)
        self.assertEqual(r["delivery"], "buffered_looking")
        self.assertEqual(r["server_timing_status"], "absent")
        self.assertIsNone(r["prefill_tps"])
        self.assertIsNone(r["decode_tps"])

    def test_valid_engine_timings_win_even_on_buffered_stream(self):
        r = self.burst(server_timings(pn=90, cache=4), cached=4)
        self.assertEqual(r["delivery"], "buffered_looking")
        self.assertEqual(r["cached_tok"], 4)
        self.assertEqual(r["server_timing_status"], "valid")
        self.assertAlmostEqual(r["prefill_tps"], 90 / 0.020)
        self.assertAlmostEqual(r["decode_tps"], 128 / 0.600)

    def test_no_metadata_incremental_stream_does_not_claim_phase_rates(self):
        r = self.request([(0.1, content("one")), (0.25, content("two")),
                          (0.4, content("three")), (0.41, usage_frame(94, 128)),
                          (0.42, "[DONE]")])
        self.assertEqual(r["delivery"], "multi_frame")
        self.assertIsNone(r["decode_tps"])
        self.assertIsNone(r["prefill_tps"])

    def test_single_content_frame_is_flagged(self):
        r = self.request([(1.0, content("all text")), (1.01, usage_frame(94, 128)),
                          (1.02, "[DONE]")])
        self.assertEqual(r["delivery"], "single_frame")
        self.assertEqual(r["content_frames"], 1)
        self.assertIsNone(r["decode_tps"])

    def test_inconsistent_counts_are_rejected(self):
        r = self.burst(server_timings(dn=127))
        self.assertEqual(r["server_timing_status"], "invalid_counts")
        self.assertIsNone(r["prefill_tps"])
        self.assertIsNone(r["decode_tps"])
        r = self.burst(server_timings(cache=7, pn=87), cached=4)
        self.assertEqual(r["server_timing_status"], "invalid_counts")

    def test_explicit_malformed_cache_count_is_rejected(self):
        for invalid in (True, -1, 1.0, "4", None, {}, 2**32):
            with self.subTest(invalid=invalid):
                final = usage_frame(94, 128, server_timings(pn=90, cache=4))
                final["usage"]["prompt_tokens_details"] = {"cached_tokens": invalid}
                r = self.request([(0.1, content("first")), (0.69, final),
                                  (0.691, "[DONE]")])
                self.assertEqual(r["server_timing_status"], "invalid_counts")
                self.assertIsNone(r["prefill_tps"])
                self.assertIsNone(r["decode_tps"])

    def test_missing_done_with_usage_cannot_count_as_success(self):
        with self.assertRaisesRegex(RuntimeError, r"stream ended without \[DONE\]"):
            self.request([(0.1, content("partial")),
                          (0.69, usage_frame(94, 128, server_timings()))])

    def test_impossible_server_durations_are_rejected(self):
        r = self.burst(server_timings(pm=2000, dm=600))
        self.assertEqual(r["server_timing_status"], "invalid_duration")
        self.assertIsNone(r["prefill_tps"])
        self.assertIsNone(r["decode_tps"])

    def test_unavailable_phase_stays_absent(self):
        r = self.burst(server_timings(pm=0, dm=600))
        self.assertEqual(r["server_timing_status"], "partial")
        self.assertIsNone(r["prefill_tps"])
        self.assertAlmostEqual(r["decode_tps"], 128 / 0.600)

    def test_nonfinite_or_nonpositive_durations_are_not_rates(self):
        for invalid in (float("nan"), float("inf"), -1, True, 5e-324):
            with self.subTest(invalid=invalid):
                r = self.burst(server_timings(pm=invalid, dm=600))
                self.assertIsNone(r["prefill_tps"])
                self.assertAlmostEqual(r["decode_tps"], 128 / 0.600)

    def test_fully_cached_prefill_has_no_rate(self):
        r = self.burst(server_timings(pn=0, cache=94, pm=0), cached=94)
        self.assertIsNone(r["prefill_tps"])
        self.assertEqual(r["cached_tok"], 94)

    def test_stream_error_cannot_count_as_success(self):
        with self.assertRaisesRegex(RuntimeError, "stream returned an error"):
            self.request([(0.1, {"error": {"message": "failed"}}),
                          (0.11, "[DONE]")])


# The full CLI entry point starts and shuts down a synthetic HTTP server on
# a free loopback port. It deliberately emits an entire SSE turn in a burst.
FAKE_ENGINE = r'''
import io
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def respond(self, obj, content_type="application/json"):
        data = json.dumps(obj).encode() if isinstance(obj, dict) else obj
        self.send_response(200); self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data))); self.end_headers()
        self.wfile.write(data)
    def do_GET(self): self.respond({"status":"ok"})
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            self.respond({"count": len(b["prompt"].split())}); return
        if not b.get("stream"):
            self.respond({"choices":[{"message":{"content":"ok"}}]}); return
        pt = len(b["messages"][0]["content"].split())
        ct = b["max_tokens"]
        time.sleep(0.02)
        chunks = [{"choices":[{"delta":{"content":"a"}}]},
                  {"choices":[{"delta":{"content":"b"}}]},
                  {"choices":[], "usage":{"prompt_tokens":pt,
                   "completion_tokens":ct,"total_tokens":pt+ct}}]
        data = "".join("data: "+json.dumps(c)+"\n\n" for c in chunks)
        self.respond((data+"data: [DONE]\n\n").encode(), "text/event-stream")
ThreadingHTTPServer(("127.0.0.1",port),Handler).serve_forever()
'''


class BenchmarkPromptTest(unittest.TestCase):
    def test_no_prompt_starts_with_the_text_of_another_size(self):
        # Every base is the same paragraph repeated, as make_prompt builds it.
        bases = {name: benchmark.PARA * (i + 1)
                 for i, (name, _t, _m) in enumerate(benchmark.SUITE_FULL)}
        seen = []
        for name, base in bases.items():
            for rep in ("warm", "r0", "r1", "r2"):
                prompt = benchmark.bench_prefix("0123abcd", name, rep) + base
                for earlier in seen:
                    shared = len(os.path.commonprefix([earlier, prompt]))
                    self.assertLess(shared, 40)
                seen.append(prompt)


def keyed_engine(accepted):
    hook = "    def do_POST(self):\n"
    assert FAKE_ENGINE.count(hook) == 1
    return FAKE_ENGINE.replace(
        hook,
        hook +
        "        if self.headers.get('Authorization') != 'Bearer %s':\n"
        "            self.send_response(401); self.send_header('Content-Length', '0')\n"
        "            self.end_headers(); return\n" % accepted)


class BenchmarkCliTest(unittest.TestCase):
    def run_cli(self, temp, source, *extra):
        engine = Path(temp) / "fake-engine"
        engine.write_text("#!" + sys.executable + "\n" + source)
        engine.chmod(0o700)
        return subprocess.run(
            [sys.executable, benchmark.__file__, "--model", "synthetic",
             "--engine", str(engine), "--reps", "1", "--idle-power-s", "0", "--json",
             "--load-timeout", "10", "--request-timeout", "3", *extra],
            capture_output=True, text=True, timeout=20,
            env=dict(os.environ, TMPDIR=temp))

    def test_cli_with_buffered_synthetic_engine(self):
        with tempfile.TemporaryDirectory() as temp:
            proc = self.run_cli(temp, FAKE_ENGINE)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            result = json.loads(proc.stdout)
            self.assertIn("server prefill/decode", result["header"]["timing_basis"])
            self.assertIn("power_sensor", result["header"])
            self.assertIn("idle_w", result["header"])
            self.assertEqual(len(result["results"]), 3)
            for row in result["results"]:
                self.assertEqual(row["reps"], 1)
                self.assertIsNone(row["prefill_tps"])
                self.assertIsNone(row["decode_tps"])
                self.assertGreater(row["wall_s"], 0)
                self.assertGreater(row["completion_e2e_tps"], 0)
                self.assertEqual(row["prefill_timing_reps"], 0)
                self.assertEqual(row["decode_timing_reps"], 0)
                for key in ("power_phase", "power_samples", "power_w", "energy_j", "j_per_tok", "tok_s_per_w"):
                    self.assertIn(key, row)

    def test_cli_power_off_disables_telemetry(self):
        with tempfile.TemporaryDirectory() as temp:
            engine = Path(temp) / "fake-engine"
            engine.write_text("#!" + sys.executable + "\n" + FAKE_ENGINE)
            engine.chmod(0o700)
            proc = subprocess.run(
                [sys.executable, benchmark.__file__, "--model", "synthetic",
                 "--engine", str(engine), "--reps", "1", "--power", "off",
                 "--idle-power-s", "0", "--json",
                 "--load-timeout", "10", "--request-timeout", "3"],
                capture_output=True, text=True, timeout=20,
                env=dict(os.environ, TMPDIR=temp))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            result = json.loads(proc.stdout)
            self.assertEqual(result["header"]["power_sensor"], "disabled")
            self.assertIsNone(result["header"]["idle_w"])
            for row in result["results"]:
                self.assertIsNone(row["power_w"])
                self.assertIsNone(row["energy_j"])
                self.assertIsNone(row["j_per_tok"])
                self.assertIsNone(row["tok_s_per_w"])

    def test_cli_sends_serve_api_key_and_keeps_it_out_of_the_report(self):
        with tempfile.TemporaryDirectory() as temp:
            proc = self.run_cli(temp, keyed_engine("bench-key-137"),
                                "--serve-args", "--api-key bench-key-137")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(len(json.loads(proc.stdout)["results"]), 3)
            self.assertNotIn("bench-key-137", proc.stdout)
            self.assertNotIn("bench-key-137", proc.stderr)

    def test_cli_rejected_api_key_fails_fast(self):
        with tempfile.TemporaryDirectory() as temp:
            proc = self.run_cli(temp, keyed_engine("other-key"),
                                "--serve-args", "--api-key bench-key-137")
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("API key", proc.stderr)
            self.assertNotIn("did not become ready", proc.stderr)
            self.assertNotIn("bench-key-137", proc.stderr)


class PowerTelemetryTest(unittest.TestCase):
    def test_resolve_gpu_index_priority(self):
        self.assertEqual(benchmark.resolve_gpu_index("2", env={"CUDA_VISIBLE_DEVICES": "1"}), "2")
        self.assertEqual(benchmark.resolve_gpu_index(None, env={"CUDA_VISIBLE_DEVICES": "1,3"}), "1")
        self.assertEqual(benchmark.resolve_gpu_index(None, env={"BE_VULKAN_DEVICE": "1"}), "0")
        self.assertEqual(benchmark.resolve_gpu_index(None, env={}), "0")

    def test_energy_counter_phase_split_and_wraparound(self):
        with tempfile.TemporaryDirectory() as temp:
            energy_file = Path(temp) / "energy_uj"
            max_file = Path(temp) / "max_energy_range_uj"
            max_file.write_text("100000000\n")
            energy_file.write_text("90000000\n")
            sensor = benchmark.EnergyCounterSensor("intel-rapl:package-0", str(energy_file), str(max_file))
            times = iter([0.0, 0.5, 1.5])
            with mock.patch.object(benchmark.time, "perf_counter", side_effect=lambda: next(times)):
                tok = sensor.start_window()
                # Prefill wraps past 100 J to 10 J -> 20 J over 0.5 s = 40 W.
                energy_file.write_text("10000000\n")
                sensor.mark_first_token(tok)
                # Decode consumes 30 J over 1.0 s = 30 W.
                energy_file.write_text("40000000\n")
                pw_dec, ej_dec, n_dec = sensor.finish_window(tok, "decode")
            self.assertAlmostEqual(ej_dec, 30.0)
            self.assertAlmostEqual(pw_dec, 30.0)
            self.assertEqual(n_dec, 2)

            # Prefill-phase finish uses [start, first] only (20 J / 0.5 s = 40 W).
            with mock.patch.object(benchmark.time, "perf_counter", return_value=1.5):
                pw_pf, ej_pf, n_pf = sensor.finish_window(tok, "prefill")
            self.assertAlmostEqual(ej_pf, 20.0)
            self.assertAlmostEqual(pw_pf, 40.0)
            self.assertEqual(n_pf, 2)

    def test_energy_counter_rejects_negative_or_unbounded_wrap(self):
        with tempfile.TemporaryDirectory() as temp:
            energy_file = Path(temp) / "energy_uj"
            energy_file.write_text("50000000\n")
            sensor = benchmark.EnergyCounterSensor("drm-hwmon:card0:xe", str(energy_file))
            tok = sensor.start_window()
            energy_file.write_text("10000000\n")
            sensor.mark_first_token(tok)
            pw, ej, _ = sensor.finish_window(tok, "prefill")
            self.assertIsNone(pw)
            self.assertIsNone(ej)

            energy_file.write_text("-5\n")
            self.assertIsNone(sensor._read_uj())

    def test_continuous_gauge_phase_isolation_and_min_sample_gate(self):
        sensor = benchmark.ContinuousGaugeSensor("nvidia-smi:gpu0", min_samples=3)
        # Prefill [10.0, 10.5]: 3 samples (100 W, 120 W, 140 W) symmetrically spaced -> avg 120 W, 60 J
        # Decode  [10.5, 11.5]: 3 samples (40 W, 60 W, 80 W) symmetrically spaced   -> avg 60 W, 60 J
        for t, w in [(10.0, 100.0), (10.24, 120.0), (10.48, 140.0),
                     (10.52, 40.0), (11.0, 60.0), (11.48, 80.0)]:
            sensor._record(w, now=t)
        times = iter([10.0, 10.5, 11.5])
        with mock.patch.object(benchmark.time, "perf_counter", side_effect=lambda: next(times)):
            tok = sensor.start_window()
            sensor.mark_first_token(tok)
            pw_dec, ej_dec, n_dec = sensor.finish_window(tok, "decode")
        self.assertEqual(n_dec, 3)
        self.assertAlmostEqual(pw_dec, 60.0)
        self.assertAlmostEqual(ej_dec, 60.0)

        with mock.patch.object(benchmark.time, "perf_counter", return_value=11.5):
            pw_pf, ej_pf, n_pf = sensor.finish_window(tok, "prefill")
        self.assertEqual(n_pf, 3)
        self.assertAlmostEqual(pw_pf, 120.0)
        self.assertAlmostEqual(ej_pf, 60.0)

        # Short window with < 3 samples returns None power but reports sample count.
        sensor2 = benchmark.ContinuousGaugeSensor("nvidia-smi:gpu0", min_samples=3)
        sensor2._record(55.0, now=20.05)
        sensor2._record(60.0, now=20.08)
        pw_short, ej_short, n_short = benchmark._integrate_samples(sensor2._samples, 20.0, 20.1, 3)
        self.assertIsNone(pw_short)
        self.assertIsNone(ej_short)
        self.assertEqual(n_short, 2)

    def test_nvidia_smi_stream_sensor_single_process(self):
        class FakeProc:
            def __init__(self):
                self.stdout = io.StringIO("45.0\n55.0\n65.0\n")
                self.terminated = False
                self._rc = None

            def poll(self):
                return self._rc

            def terminate(self):
                self.terminated = True
                self._rc = 0

            def wait(self, timeout=None):
                return 0

            def kill(self):
                self._rc = -9

        fake_proc = FakeProc()
        with mock.patch.object(benchmark.subprocess, "Popen", return_value=fake_proc) as popen_mock:
            sensor = benchmark.NvidiaSmiStreamSensor("nvidia-smi:gpu1", "1", interval_ms=100)
            self.assertTrue(sensor.wait_for_sample(timeout_s=1.0))
            sensor.close()
        args = popen_mock.call_args[0][0]
        self.assertIn("-i", args)
        self.assertIn("1", args)
        self.assertIn("-lms", args)
        self.assertTrue(fake_proc.terminated)

    def test_buffered_decode_suppresses_energy_counter_power(self):
        class CounterLikeSensor:
            def start_window(self):
                return {"tok": True}

            def mark_first_token(self, tok):
                pass

            def finish_window(self, tok, phase):
                return (999.0, 0.4, 2)

        clock = [0.0]
        # Buffered burst: 128 tokens arrive in 0.4 ms after 0.69 s TTFT.
        events = [
            (0.6900, content("first")),
            (0.6902, content("second")),
            (0.6904, content("last")),
            (0.6905, usage_frame(94, 128, server_timings(pn=94, dn=128, pm=20, dm=600))),
            (0.6910, "[DONE]"),
        ]
        with mock.patch.object(benchmark, "MODEL_ID", "tiny", create=True), \
                mock.patch.object(benchmark.time, "perf_counter", side_effect=lambda: clock[0]), \
                mock.patch.object(benchmark.urllib.request, "urlopen", return_value=TimedResponse(clock, events)):
            r = benchmark.chat("http://unused", "prompt", 128, 1, power_sensor=CounterLikeSensor(), power_phase="decode")
        self.assertEqual(r["delivery"], "buffered_looking")
        self.assertIsNone(r["power_w"])
        self.assertIsNone(r["energy_j"])
        self.assertIsNone(r["j_per_tok"])
        self.assertIsNone(r["tok_s_per_w"])

        # Buffered prefill hides the phase boundary too -> prefill power/J/tok must also be suppressed.
        clock_pf = [0.0]
        events_pf_buf = [
            (0.6900, content("first")),
            (0.6902, content("second")),
            (0.6904, content("last")),
            (0.6905, usage_frame(94, 8, server_timings(pn=94, dn=8, pm=100, dm=590))),
            (0.6910, "[DONE]"),
        ]
        with mock.patch.object(benchmark, "MODEL_ID", "tiny", create=True), \
                mock.patch.object(benchmark.time, "perf_counter", side_effect=lambda: clock_pf[0]), \
                mock.patch.object(benchmark.urllib.request, "urlopen", return_value=TimedResponse(clock_pf, events_pf_buf)):
            r_pf_buf = benchmark.chat("http://unused", "prompt", 8, 1, power_sensor=CounterLikeSensor(), power_phase="prefill")
        self.assertEqual(r_pf_buf["delivery"], "buffered_looking")
        self.assertIsNone(r_pf_buf["power_w"])
        self.assertIsNone(r_pf_buf["energy_j"])
        self.assertIsNone(r_pf_buf["j_per_tok"])
        self.assertIsNone(r_pf_buf["tok_s_per_w"])

    def test_unbuffered_long_prefill_preserves_prefill_power(self):
        class PrefillSensor:
            def start_window(self):
                return {"tok": True}

            def mark_first_token(self, tok):
                pass

            def finish_window(self, tok, phase):
                self.last_phase = phase
                return (85.0, 3553.0, 414)

        # Real prefill_8k stream: 8,000-token prefill takes 41.80s (>90% of wall),
        # followed by 8 unbuffered decode tokens streaming over 0.30s (<10% of wall).
        # Valid engine timings match TTFT and decode span, so prefill power is valid.
        clock = [0.0]
        events = [
            (41.800, content("t1")),
            (41.843, content("t2")),
            (41.886, content("t3")),
            (41.929, content("t4")),
            (41.972, content("t5")),
            (42.015, content("t6")),
            (42.058, content("t7")),
            (42.100, content("t8")),
            (42.101, usage_frame(8000, 8, server_timings(pn=8000, dn=8, pm=41800, dm=300))),
            (42.102, "[DONE]"),
        ]
        sensor = PrefillSensor()
        with mock.patch.object(benchmark, "MODEL_ID", "tiny", create=True), \
                mock.patch.object(benchmark.time, "perf_counter", side_effect=lambda: clock[0]), \
                mock.patch.object(benchmark.urllib.request, "urlopen", return_value=TimedResponse(clock, events)):
            r = benchmark.chat("http://unused", "prompt", 8, 1, power_sensor=sensor, power_phase="prefill")
        self.assertEqual(r["delivery"], "multi_frame")
        self.assertAlmostEqual(r["power_w"], 85.0)
        self.assertAlmostEqual(r["energy_j"], 3553.0)
        self.assertIsNotNone(r["j_per_tok"])
        self.assertIsNotNone(r["tok_s_per_w"])

        # Same long prefill, but all 8 tokens arrive in a 0.4ms buffered burst at the end:
        # client span_s (0.4ms) contradicts server predicted_ms (300ms), so keep suppressed.
        clock_buf = [0.0]
        events_buf = [
            (42.1000, content("t1")),
            (42.1002, content("t2")),
            (42.1004, content("t8")),
            (42.1005, usage_frame(8000, 8, server_timings(pn=8000, dn=8, pm=41800, dm=300))),
            (42.1010, "[DONE]"),
        ]
        with mock.patch.object(benchmark, "MODEL_ID", "tiny", create=True), \
                mock.patch.object(benchmark.time, "perf_counter", side_effect=lambda: clock_buf[0]), \
                mock.patch.object(benchmark.urllib.request, "urlopen", return_value=TimedResponse(clock_buf, events_buf)):
            r_buf = benchmark.chat("http://unused", "prompt", 8, 1, power_sensor=PrefillSensor(), power_phase="prefill")
        self.assertEqual(r_buf["delivery"], "buffered_looking")
        self.assertIsNone(r_buf["power_w"])

        # Without valid engine timings (invalid counts), do not override buffered_looking.
        clock_bad = [0.0]
        events_bad = [
            (41.800, content("t1")),
            (42.100, content("t8")),
            (42.101, usage_frame(8000, 8, server_timings(pn=7999, dn=8, pm=41800, dm=300))),
            (42.102, "[DONE]"),
        ]
        with mock.patch.object(benchmark, "MODEL_ID", "tiny", create=True), \
                mock.patch.object(benchmark.time, "perf_counter", side_effect=lambda: clock_bad[0]), \
                mock.patch.object(benchmark.urllib.request, "urlopen", return_value=TimedResponse(clock_bad, events_bad)):
            r_bad = benchmark.chat("http://unused", "prompt", 8, 1, power_sensor=PrefillSensor(), power_phase="prefill")
        self.assertEqual(r_bad["delivery"], "buffered_looking")
        self.assertIsNone(r_bad["power_w"])

    def test_cuda_hidden_skips_nvidia_smi_and_uses_drm(self):
        with tempfile.TemporaryDirectory() as temp:
            hwdir = Path(temp) / "card1" / "device" / "hwmon" / "hwmon0"
            hwdir.mkdir(parents=True)
            (hwdir / "name").write_text("xe\n")
            (hwdir / "energy1_input").write_text("5000000\n")
            # Second hwmon under the same card1 should still treat card1 as the single DRM card.
            hwdir2 = Path(temp) / "card1" / "device" / "hwmon" / "hwmon1"
            hwdir2.mkdir(parents=True)
            (hwdir2 / "name").write_text("xe\n")
            with mock.patch.object(benchmark.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                    mock.patch.object(benchmark.subprocess, "Popen", side_effect=AssertionError("nvidia-smi should be skipped")):
                sensor, label = benchmark.detect_power_sensor(
                    mode="auto", system="Linux",
                    rapl_root=str(Path(temp) / "no-rapl"), drm_root=temp,
                    env={"CUDA_VISIBLE_DEVICES": "-1"})
            self.assertEqual(label, "drm-hwmon:card1:xe")
            self.assertIsInstance(sensor, benchmark.EnergyCounterSensor)

    def test_detect_drm_hwmon_targets_requested_card_and_refuses_ambiguous_multi_card(self):
        with tempfile.TemporaryDirectory() as temp:
            for idx, (drv, uw) in enumerate((("amdgpu", "90000000"), ("xe", "45000000"))):
                hwdir = Path(temp) / ("card%d" % idx) / "device" / "hwmon" / ("hwmon%d" % idx)
                hwdir.mkdir(parents=True)
                (hwdir / "name").write_text(drv + "\n")
                (hwdir / "power1_average").write_text(uw + "\n")
            with mock.patch.object(benchmark.shutil, "which", return_value=None):
                # Without explicit --gpu-index, multiple DRM cards must report unavailable (never guess).
                ambig_sensor, ambig_label = benchmark.detect_power_sensor(
                    mode="auto", gpu_index=None, system="Linux",
                    rapl_root=str(Path(temp) / "no-rapl"), drm_root=temp,
                    env={"BE_VULKAN_DEVICE": "1"})
                self.assertIsNone(ambig_sensor)
                self.assertIn("multiple drm cards", ambig_label)

                sensor, label = benchmark.detect_power_sensor(
                    mode="auto", gpu_index="1", system="Linux",
                    rapl_root=str(Path(temp) / "no-rapl"), drm_root=temp)
            try:
                self.assertEqual(label, "drm-hwmon:card1:xe")
                self.assertIsInstance(sensor, benchmark.HwmonGaugeSensor)
            finally:
                sensor.close()

    def test_detect_intel_rapl_and_permission_denied(self):
        with tempfile.TemporaryDirectory() as temp:
            rapl_dir = Path(temp) / "intel-rapl:0"
            rapl_dir.mkdir(parents=True)
            (rapl_dir / "name").write_text("package-0\n")
            (rapl_dir / "energy_uj").write_text("12345678\n")
            (rapl_dir / "max_energy_range_uj").write_text("262143328850\n")
            with mock.patch.object(benchmark.shutil, "which", return_value=None):
                sensor, label = benchmark.detect_power_sensor(
                    mode="auto", system="Linux",
                    rapl_root=temp, drm_root=str(Path(temp) / "no-drm"))
            self.assertEqual(label, "intel-rapl:package-0")
            self.assertIsInstance(sensor, benchmark.EnergyCounterSensor)

            with mock.patch.object(benchmark.shutil, "which", return_value=None), \
                    mock.patch.object(benchmark, "_read_int_file", side_effect=PermissionError("denied")):
                sensor2, label2 = benchmark.detect_power_sensor(
                    mode="auto", system="Linux",
                    rapl_root=temp, drm_root=str(Path(temp) / "no-drm"))
            self.assertIsNone(sensor2)
            self.assertEqual(label2, "unavailable (intel-rapl permission denied)")

    def test_chat_separates_prefill_and_decode_power_and_cleans_up_on_error(self):
        class FakePhaseSensor:
            def __init__(self):
                self.marked = False
                self.finished_phase = None

            def start_window(self):
                return {"tok": True}

            def mark_first_token(self, tok):
                self.marked = True

            def finish_window(self, tok, phase):
                self.finished_phase = phase
                return (50.0, 20.0, 4) if phase == "decode" else (80.0, 16.0, 4)

        clock = [0.0]
        events_dec = [
            (0.1, content("a")),
            (0.5, content("b")),
            (0.5, usage_frame(64, 100, server_timings(pn=64, dn=100, pm=100, dm=400))),
            (0.5, "[DONE]"),
        ]
        sensor = FakePhaseSensor()
        with mock.patch.object(benchmark, "MODEL_ID", "tiny", create=True), \
                mock.patch.object(benchmark.time, "perf_counter", side_effect=lambda: clock[0]), \
                mock.patch.object(benchmark.urllib.request, "urlopen", return_value=TimedResponse(clock, events_dec)):
            r = benchmark.chat("http://unused", "prompt", 100, 1, power_sensor=sensor, power_phase="decode")
        self.assertTrue(sensor.marked)
        self.assertEqual(sensor.finished_phase, "decode")
        self.assertEqual(r["power_phase"], "decode")
        self.assertEqual(r["power_samples"], 4)
        self.assertAlmostEqual(r["power_w"], 50.0)
        self.assertAlmostEqual(r["j_per_tok"], 20.0 / 100.0)
        self.assertAlmostEqual(r["tok_s_per_w"], (100 / 0.4) / 50.0)

        # Prefill phase divides by uncached prompt tokens and server prefill_tps (multi-frame stream).
        clock2 = [0.0]
        events_pf = [
            (0.20, content("a")),
            (0.23, content("b")),
            (0.26, content("c")),
            (0.28, usage_frame(100, 4, server_timings(pn=90, dn=4, pm=200, dm=80, cache=10), cached=10)),
            (0.28, "[DONE]"),
        ]
        sensor_pf = FakePhaseSensor()
        with mock.patch.object(benchmark, "MODEL_ID", "tiny", create=True), \
                mock.patch.object(benchmark.time, "perf_counter", side_effect=lambda: clock2[0]), \
                mock.patch.object(benchmark.urllib.request, "urlopen", return_value=TimedResponse(clock2, events_pf)):
            r_pf = benchmark.chat("http://unused", "prompt", 8, 1, power_sensor=sensor_pf, power_phase="prefill")
        self.assertEqual(sensor_pf.finished_phase, "prefill")
        self.assertAlmostEqual(r_pf["j_per_tok"], 16.0 / 90.0)
        self.assertAlmostEqual(r_pf["tok_s_per_w"], (90 / 0.2) / 80.0)

        # Prefill without timings: uses usage.prompt_tokens_details.cached_tokens if valid; else j_per_tok is None.
        clock3 = [0.0]
        events_pf_usage = [
            (0.20, content("a")),
            (0.23, content("b")),
            (0.26, usage_frame(100, 4, timings=None, cached=90)),
            (0.26, "[DONE]"),
        ]
        with mock.patch.object(benchmark, "MODEL_ID", "tiny", create=True), \
                mock.patch.object(benchmark.time, "perf_counter", side_effect=lambda: clock3[0]), \
                mock.patch.object(benchmark.urllib.request, "urlopen", return_value=TimedResponse(clock3, events_pf_usage)):
            r_pf_u = benchmark.chat("http://unused", "prompt", 8, 1, power_sensor=FakePhaseSensor(), power_phase="prefill")
        self.assertAlmostEqual(r_pf_u["j_per_tok"], 16.0 / 10.0)

        # Full cache hit (100 of 100 cached) or unknown cache count -> j_per_tok stays None.
        for cached_val in (100, None):
            clock_c = [0.0]
            events_c = [
                (0.20, content("a")),
                (0.23, content("b")),
                (0.26, usage_frame(100, 4, timings=None, cached=cached_val)),
                (0.26, "[DONE]"),
            ]
            with mock.patch.object(benchmark, "MODEL_ID", "tiny", create=True), \
                    mock.patch.object(benchmark.time, "perf_counter", side_effect=lambda: clock_c[0]), \
                    mock.patch.object(benchmark.urllib.request, "urlopen", return_value=TimedResponse(clock_c, events_c)):
                r_c = benchmark.chat("http://unused", "prompt", 8, 1, power_sensor=FakePhaseSensor(), power_phase="prefill")
            self.assertIsNone(r_c["j_per_tok"])

        sensor_err = FakePhaseSensor()
        with mock.patch.object(benchmark, "MODEL_ID", "tiny", create=True), \
                mock.patch.object(benchmark.urllib.request, "urlopen", side_effect=OSError("boom")):
            with self.assertRaises(OSError):
                benchmark.chat("http://unused", "prompt", 100, 1, power_sensor=sensor_err, power_phase="decode")
        self.assertEqual(sensor_err.finished_phase, "decode")


class ServeApiKeyArgsTest(unittest.TestCase):
    def test_last_api_key_wins_like_serve(self):
        self.assertEqual(benchmark.serve_api_key(
            ["serve", "--api-key", "a", "--api-key", "b"]), "b")
        self.assertIsNone(benchmark.serve_api_key(["serve", "--api-key"]))

    def test_redacts_both_key_forms(self):
        self.assertEqual(benchmark.redact_api_key(
            ["serve", "--api-key", "a", "--api-key=b", "--port", "1"]),
            ["serve", "--api-key", "<api-key>", "--api-key=<api-key>",
             "--port", "1"])


if __name__ == "__main__":
    unittest.main()
