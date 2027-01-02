#!/usr/bin/env python3
"""Host-only end-to-end tests for scripts/quality_test.py."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import quality_test

SCRIPT = Path(__file__).resolve().parents[1] / "quality_test.py"

FAKE_ENGINE = """#!/usr/bin/env python3
import argparse, json, os, re, signal, sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
parser = argparse.ArgumentParser()
parser.add_argument('command')
parser.add_argument('--port', type=int, required=True)
parser.add_argument('--max-context', type=int, default=4096)
args, _ = parser.parse_known_args()
assert args.command == 'serve'
mode = os.environ['QUALITY_FAKE_MODE']
def stop(signum, frame):
    Path(os.environ['QUALITY_STOP_MARKER']).write_text('stopped')
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *unused):
        pass
    def send_json(self, value, code=200):
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(value).encode())
    def do_GET(self):
        self.send_json({'live_engine': True})
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path != '/v1/chat/completions':
            self.send_json({'error': 'bad path'}, 404)
            return
        prompt = b['messages'][0]['content']
        finish = 'stop'
        if '4 machines' in prompt:
            if mode == 'http_500':
                self.send_json({'error': 'internal server error'}, 500)
                return
            if mode == 'bad_math':
                text = 'Step 1: 4 * 16 = 64. FINAL: 300'
            elif mode == 'doubled_word':
                text = 'Total parts the the total is FINAL: 320'
            elif mode == 'rep_collapse':
                text = ('four machines sixteen parts ' * 10) + 'FINAL: 320'
            elif mode == 'truncated':
                text = '4 * 16 = 64, 64 * 5 = 320. FINAL: 320'
                finish = 'length'
            else:
                text = '4 * 16 = 64 parts/hr. 64 * 5 = 320. FINAL: 320'
        elif 'DemoGPU 3200' in prompt:
            if mode == 'bad_json':
                text = '{"device": "DemoGPU 3200", "memory_gb": "32", "ports": [8080, 9090]}'
            else:
                text = '{"device": "DemoGPU 3200", "memory_gb": 32, "ports": [8080, 9090]}'
        elif 'merge_intervals' in prompt:
            if mode == 'bad_code':
                text = '```python\\ndef merge_intervals(intervals):\\n    return intervals\\n```'
            elif mode == 'unsafe_code':
                text = '```python\\nimport os\\ndef merge_intervals(intervals):\\n    return []\\n```'
            else:
                text = (
                    '```python\\n'
                    'def merge_intervals(intervals):\\n'
                    '    if not intervals:\\n'
                    '        return []\\n'
                    '    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))\\n'
                    '    out = [[ordered[0][0], ordered[0][1]]]\\n'
                    '    for s, e in ordered[1:]:\\n'
                    '        if s <= out[-1][1]:\\n'
                    '            if e > out[-1][1]:\\n'
                    '                out[-1][1] = e\\n'
                    '        else:\\n'
                    '            out.append([s, e])\\n'
                    '    return out\\n'
                    '```'
                )
        else:
            m = re.search(r'passkey is ([0-9]{4}-[0-9]{4})', prompt)
            key = m.group(1) if m else '0000-0000'
            text = '9999-9999' if mode == 'bad_needle' else key
        self.send_json({
            'usage': {'prompt_tokens': len(prompt.split()), 'completion_tokens': 20},
            'choices': [{'message': {'role': 'assistant', 'content': text}, 'finish_reason': finish}],
        })

Path(os.environ['QUALITY_START_MARKER']).write_text(str(args.max_context))
HTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
"""


class QualityUnitTest(unittest.TestCase):
    def test_repetition_detector_catches_doubled_words_and_4gram_collapse(self):
        self.assertIsNone(quality_test.repetition_issue("4 * 16 parts = 64 parts. 64 * 5 = 320 parts. FINAL: 320"))
        self.assertIsNone(quality_test.repetition_issue("The forty-five five-hour shift finishes cleanly."))
        self.assertIsNotNone(quality_test.repetition_issue("The the answer is FINAL: 320"))
        self.assertIsNotNone(quality_test.repetition_issue("yes yes yes FINAL: 320"))
        self.assertIsNotNone(quality_test.repetition_issue("alpha beta gamma delta " * 8))

    def test_json_rejects_trailing_commentary_around_fence(self):
        ok, err = quality_test.verify_json_schema(
            'Sure! ```json\n{"device":"DemoGPU 3200","memory_gb":32,"ports":[8080,9090]}\n``` extra'
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", err)

    def test_math_answer_validates_complete_number(self):
        self.assertTrue(quality_test.verify_math_answer("Steps... FINAL: **320**.")[0])
        self.assertFalse(quality_test.verify_math_answer("FINAL: 320.5")[0])
        self.assertFalse(quality_test.verify_math_answer("FINAL: 320,000")[0])

    def test_long_context_tiers_add_8k_and_16k_start_mid_end(self):
        ids_4k = [c["id"] for c in quality_test.build_cases(4096)]
        self.assertEqual(ids_4k, ["reasoning_math", "json_extract_schema", "needle_1k_mid", "needle_2p8k_late"])
        ids_12k = [c["id"] for c in quality_test.build_cases(12288)]
        self.assertIn("needle_8k_start", ids_12k)
        self.assertIn("needle_8k_mid", ids_12k)
        self.assertIn("needle_8k_end", ids_12k)
        self.assertNotIn("needle_16k_start", ids_12k)
        ids_20k = [c["id"] for c in quality_test.build_cases(20480)]
        self.assertIn("needle_16k_start", ids_20k)
        self.assertIn("needle_16k_mid", ids_20k)
        self.assertIn("needle_16k_end", ids_20k)
        self.assertNotIn("coding_merge_intervals", ids_20k)
        ids_code = [c["id"] for c in quality_test.build_cases(4096, run_code=True)]
        self.assertIn("coding_merge_intervals", ids_code)

    def test_coding_verifier_runs_valid_and_blocks_unsafe_or_buggy_code(self):
        good = (
            "```python\n"
            "def merge_intervals(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))\n"
            "    out = [[ordered[0][0], ordered[0][1]]]\n"
            "    for s, e in ordered[1:]:\n"
            "        if s <= out[-1][1]:\n"
            "            out[-1][1] = max(out[-1][1], e)\n"
            "        else:\n"
            "            out.append([s, e])\n"
            "    return out\n"
            "```"
        )
        self.assertEqual(quality_test.verify_coding_merge_intervals(good), (True, ""))

        good_py3 = good.replace("```python\n", "```python3\n", 1)
        self.assertEqual(quality_test.verify_coding_merge_intervals(good_py3), (True, ""))

        good_iter = (
            "```python\ndef merge_intervals(intervals):\n"
            "    it = iter(sorted(intervals))\n"
            "    first = next(it, None)\n"
            "    if first is None:\n        return []\n"
            "    out = [[first[0], first[1]]]\n"
            "    for s, e in it:\n"
            "        if s <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], e)\n"
            "        else:\n            out.append([s, e])\n"
            "    return out\n```"
        )
        self.assertEqual(quality_test.verify_coding_merge_intervals(good_iter), (True, ""))

        deep_unary = "```python\ndef merge_intervals(intervals):\n    return " + ("+" * 6000) + "0\n```"
        ok_deep, err_deep = quality_test.verify_coding_merge_intervals(deep_unary)
        self.assertFalse(ok_deep)
        self.assertTrue(err_deep)

        bad_logic = "```python\ndef merge_intervals(intervals):\n    return intervals\n```"
        ok, err = quality_test.verify_coding_merge_intervals(bad_logic)
        self.assertFalse(ok)
        self.assertIn("failed tests", err)

        bad_tuples = (
            "```python\ndef merge_intervals(intervals):\n"
            "    if not intervals:\n        return []\n"
            "    ordered = sorted(intervals)\n"
            "    out = [[ordered[0][0], ordered[0][1]]]\n"
            "    for s, e in ordered[1:]:\n"
            "        if s <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], e)\n"
            "        else:\n            out.append([s, e])\n"
            "    return [(a, b) for a, b in out]\n```"
        )
        self.assertFalse(quality_test.verify_coding_merge_intervals(bad_tuples)[0])

        bad_bool = "```python\ndef merge_intervals(intervals):\n    return [[True, 6]] if intervals else []\n```"
        self.assertFalse(quality_test.verify_coding_merge_intervals(bad_bool)[0])

        for unsafe in (
            "```python\nimport os\ndef merge_intervals(intervals):\n    return []\n```",
            "```python\ndef merge_intervals(intervals):\n    open('x', 'w')\n    return []\n```",
            "```python\ndef merge_intervals(intervals):\n    return ().__class__\n```",
            "```python\ndef merge_intervals(intervals):\n    g = (x for x in [1])\n    return g.gi_frame\n```",
            "```python\n@(lambda f: f)\ndef merge_intervals(intervals):\n    return []\n```",
            "```python\ndef merge_intervals(intervals, _x=sum([1, 2])):\n    return []\n```",
            "```python\ndef merge_intervals(intervals):\n    class Evil:\n        pass\n    return []\n```",
            "```python\ndef merge_intervals(intervals):\n    return []\nmerge_intervals([])\n```",
        ):
            ok, err = quality_test.verify_coding_merge_intervals(unsafe)
            self.assertFalse(ok, unsafe)
            self.assertTrue(err)

        hang = "```python\ndef merge_intervals(intervals):\n    while True:\n        pass\n```"
        ok, err = quality_test.verify_coding_merge_intervals(hang, timeout_s=0.3)
        self.assertFalse(ok)
        self.assertIn("timed out", err)


class QualityCliTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / "synthetic.gguf"
        self.model.write_bytes(b"synthetic")
        self.engine = self.root / "fake-bloodengine"
        self.engine.write_text(FAKE_ENGINE)
        self.engine.chmod(0o700)

    def run_cli(self, mode="ok", *flags):
        env = {
            **os.environ,
            "QUALITY_FAKE_MODE": mode,
            "QUALITY_START_MARKER": str(self.root / "started"),
            "QUALITY_STOP_MARKER": str(self.root / "stopped"),
        }
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--model", str(self.model),
             "--engine", str(self.engine), "--timeout", "10", "--json", *flags],
            env=env, capture_output=True, text=True, timeout=20,
        )

    def check_report(self, outcome, expected_code):
        self.assertEqual(outcome.returncode, expected_code, outcome.stderr)
        self.assertTrue((self.root / "stopped").exists(), "isolated server was not stopped")
        self.assertNotIn(str(self.root), outcome.stdout)
        return json.loads(outcome.stdout)

    def test_default_four_checks_pass(self):
        r = self.check_report(self.run_cli("ok"), 0)
        self.assertTrue(r["pass"])
        self.assertEqual((r["passed"], r["total"]), (4, 4))
        self.assertEqual(r["model_name"], "synthetic.gguf")

    def test_8k_and_16k_checks_run_when_max_context_allows(self):
        r = self.check_report(self.run_cli("ok", "--max-context", "20480"), 0)
        self.assertTrue(r["pass"])
        self.assertEqual((r["passed"], r["total"]), (10, 10))
        self.assertEqual((self.root / "started").read_text(), "20480")

    def test_doubled_word_stutter_fails(self):
        r = self.check_report(self.run_cli("doubled_word", "--checks", "reasoning_math"), 1)
        self.assertFalse(r["pass"])
        self.assertIn("doubled word stutter", r["cases"][0]["errors"][0])

    def test_repetition_collapse_fails(self):
        r = self.check_report(self.run_cli("rep_collapse", "--checks", "reasoning_math"), 1)
        self.assertFalse(r["pass"])
        self.assertIn("repetition collapse", r["cases"][0]["errors"][0])

    def test_truncated_non_stop_fails(self):
        r = self.check_report(self.run_cli("truncated", "--checks", "reasoning_math"), 1)
        self.assertFalse(r["pass"])
        self.assertIn("finish_reason='stop'", r["cases"][0]["errors"][0])

    def test_bad_json_type_fails(self):
        r = self.check_report(self.run_cli("bad_json", "--checks", "json_extract_schema"), 1)
        self.assertFalse(r["pass"])
        self.assertIn("wrong memory_gb", r["cases"][0]["errors"][0])

    def test_reference_report_marks_both_failed_non_fatal_and_regression_fatal(self):
        ref_path = self.root / "ref.json"
        ref_path.write_text(json.dumps({
            "cases": [
                {"case": "reasoning_math", "pass": False, "errors": ["expected FINAL: 320"]},
                {"case": "json_extract_schema", "pass": True, "errors": []},
            ]
        }))
        # Both wrong on math, both right on json -> exit 0 with both_failed=1.
        r1 = self.check_report(
            self.run_cli("bad_math", "--checks", "reasoning_math,json_extract_schema",
                         "--reference-report", str(ref_path)),
            0,
        )
        self.assertTrue(r1["pass"])
        self.assertEqual(r1["both_failed"], 1)
        self.assertEqual(r1["regressions"], 0)
        self.assertEqual(r1["cases"][0]["status"], "both_failed")

        # Reference passed JSON, candidate failed JSON -> regression, exit 1.
        r2 = self.check_report(
            self.run_cli("bad_json", "--checks", "json_extract_schema",
                         "--reference-report", str(ref_path)),
            1,
        )
        self.assertFalse(r2["pass"])
        self.assertEqual(r2["regressions"], 1)
        self.assertEqual(r2["cases"][0]["status"], "regression")

        # Reference failed math, candidate returned HTTP 500 -> candidate_error, exit 1 (never both_failed).
        r3 = self.check_report(
            self.run_cli("http_500", "--checks", "reasoning_math",
                         "--reference-report", str(ref_path)),
            1,
        )
        self.assertFalse(r3["pass"])
        self.assertEqual(r3["cases"][0]["status"], "candidate_error")
        self.assertTrue(r3["errors"])

    def test_reference_url_live_comparison(self):
        class RefHandler(BaseHTTPRequestHandler):
            def log_message(self, *unused):
                pass

            def do_POST(self):
                _ = self.rfile.read(int(self.headers["Content-Length"]))
                body = json.dumps({
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10},
                    "choices": [{"message": {"role": "assistant", "content": "FINAL: 320"}, "finish_reason": "stop"}],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), RefHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            r = self.check_report(
                self.run_cli("bad_math", "--checks", "reasoning_math", "--reference-url", url + "/v1"),
                1,
            )
            self.assertFalse(r["pass"])
            self.assertEqual(r["regressions"], 1)
            self.assertEqual(r["cases"][0]["status"], "regression")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_dead_reference_url_fails_closed_even_when_candidate_fails(self):
        r = self.check_report(
            self.run_cli("bad_math", "--checks", "reasoning_math", "--reference-url", "http://127.0.0.1:1"),
            1,
        )
        self.assertFalse(r["pass"])
        self.assertEqual(r["cases"][0]["status"], "reference_error")
        self.assertTrue(r["errors"])

    def test_bad_needle_fails_and_malformed_args_exit_2(self):
        r = self.check_report(self.run_cli("bad_needle", "--checks", "needle_1k_mid"), 1)
        self.assertFalse(r["pass"])
        self.assertEqual(r["passed"], 0)

        empty_checks = self.run_cli("ok", "--checks", ",,,")
        self.assertEqual(empty_checks.returncode, 2)

        bad_ref = self.root / "bad_ref.json"
        bad_ref.write_text("[]")
        bad_ref_res = self.run_cli("ok", "--reference-report", str(bad_ref))
        self.assertEqual(bad_ref_res.returncode, 2)

    def test_run_code_is_opt_in_and_verifies_candidate_code(self):
        # Requesting coding_merge_intervals without --run-code fails with exit 2.
        denied = self.run_cli("ok", "--checks", "coding_merge_intervals")
        self.assertEqual(denied.returncode, 2)
        self.assertIn("--run-code", denied.stderr)

        # Help text explicitly notes --run-code is not a security sandbox.
        help_res = subprocess.run(
            [sys.executable, str(SCRIPT), "--help"],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(help_res.returncode, 0)
        self.assertIn("NOT a security sandbox", " ".join(help_res.stdout.split()))

        # With --run-code, valid implementation passes (5/5 total).
        r_ok = self.check_report(self.run_cli("ok", "--run-code"), 0)
        self.assertTrue(r_ok["pass"])
        self.assertTrue(r_ok["run_code"])
        self.assertEqual((r_ok["passed"], r_ok["total"]), (5, 5))

        # Buggy and unsafe model outputs fail cleanly.
        r_bad = self.check_report(self.run_cli("bad_code", "--run-code", "--checks", "coding_merge_intervals"), 1)
        self.assertFalse(r_bad["pass"])
        self.assertIn("failed tests", r_bad["cases"][0]["errors"][0])

        r_unsafe = self.check_report(self.run_cli("unsafe_code", "--run-code", "--checks", "coding_merge_intervals"), 1)
        self.assertFalse(r_unsafe["pass"])
        self.assertIn("disallowed", r_unsafe["cases"][0]["errors"][0])

        # --run-code integrates with --reference-report (regression vs both_failed).
        ref_path = self.root / "ref_code.json"
        ref_path.write_text(json.dumps({
            "cases": [{"case": "coding_merge_intervals", "pass": True, "errors": []}]
        }))
        r_reg = self.check_report(
            self.run_cli("bad_code", "--run-code", "--checks", "coding_merge_intervals",
                         "--reference-report", str(ref_path)),
            1,
        )
        self.assertFalse(r_reg["pass"])
        self.assertEqual(r_reg["regressions"], 1)
        self.assertEqual(r_reg["cases"][0]["status"], "regression")


if __name__ == "__main__":
    unittest.main()
