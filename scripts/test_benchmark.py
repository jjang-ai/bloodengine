#!/usr/bin/env python3
"""Host-only regressions for the T6 benchmark's SSE timing contract.

Run with python3 -m unittest discover -s scripts -p test_benchmark.py.
No model, GPU, network access beyond the synthetic loopback server, or
third-party dependencies are needed.
"""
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


class BenchmarkCliTest(unittest.TestCase):
    def test_cli_with_buffered_synthetic_engine(self):
        with tempfile.TemporaryDirectory() as temp:
            engine = Path(temp) / "fake-engine"
            engine.write_text("#!" + sys.executable + "\n" + FAKE_ENGINE)
            engine.chmod(0o700)
            proc = subprocess.run(
                [sys.executable, benchmark.__file__, "--model", "synthetic",
                 "--engine", str(engine), "--reps", "1", "--json",
                 "--load-timeout", "10", "--request-timeout", "3"],
                capture_output=True, text=True, timeout=20,
                env=dict(os.environ, TMPDIR=temp))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            result = json.loads(proc.stdout)
            self.assertIn("server prefill/decode", result["header"]["timing_basis"])
            self.assertEqual(len(result["results"]), 3)
            for row in result["results"]:
                self.assertEqual(row["reps"], 1)
                self.assertIsNone(row["prefill_tps"])
                self.assertIsNone(row["decode_tps"])
                self.assertGreater(row["wall_s"], 0)
                self.assertGreater(row["completion_e2e_tps"], 0)
                self.assertEqual(row["prefill_timing_reps"], 0)
                self.assertEqual(row["decode_timing_reps"], 0)


if __name__ == "__main__":
    unittest.main()
