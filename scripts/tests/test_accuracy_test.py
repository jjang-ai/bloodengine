#!/usr/bin/env python3
"""Host-only end-to-end tests for scripts/accuracy_test.py."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "accuracy_test.py"

FAKE_ENGINE = """#!/usr/bin/env python3
import argparse, json, os, signal, sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
parser = argparse.ArgumentParser()
parser.add_argument('command')
parser.add_argument('--port', type=int, required=True)
args, _ = parser.parse_known_args()
assert args.command == 'serve'
mode = os.environ['ACCURACY_FAKE_MODE']
def stop(signum, frame):
    Path(os.environ['ACCURACY_STOP_MARKER']).write_text('stopped')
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
        if self.path == '/tokenize':
            if b != {'content': 'raw fixture', 'add_special_tokens': False}:
                self.send_json({'error':'bad prompt'}, 400)
                return
            self.send_json({'tokens': [1, 3] if mode == 'token_ids' else [1, 2], 'count': 2})
            return
        required = {'model':'accuracy-test','prompt':'raw fixture','temperature':0,
                    'top_p':1.0,'top_k':0,'min_p':0.0,'typical_p':1.0,'tfs_z':1.0,
                    'dry_multiplier':0.0,'xtc_probability':0.0,'logit_bias':{},
                    'repetition_penalty_prompt':True,
                    'presence_penalty':0,'frequency_penalty':0,'seed':0,'stream':False,
                    'ignore_eos':False,'cache_prompt':False,'skip_prefix_cache':True}
        if self.path != '/v1/completions' or any(b.get(k) != v for k, v in required.items()):
            self.send_json({'error':'bad completion settings'}, 400)
            return
        penalty = b['repetition_penalty']
        if penalty not in (1.0, 1.1):
            self.send_json({'error':'bad penalty'}, 400)
            return
        if b['max_tokens'] == 1:
            if mode == 'unsupported_logprobs':
                self.send_json({'error':'unsupported'}, 501)
                return
            p = -1.0 if mode != 'logprob_error' else -2.0
            self.send_json({'usage':{'prompt_tokens':2},'choices':[{'text':'5','logprobs':{'tokens':['5'],'token_logprobs':[p]}}]})
            return
        text = '52' if penalty == 1.0 else '32'
        if mode == 'wrong_output':
            text += ' '
        self.send_json({'usage':{'prompt_tokens':3 if mode == 'usage_count' else 2,'completion_tokens':2},
                        'choices':[{'text':text,'finish_reason':'stop'}]})

Path(os.environ['ACCURACY_START_MARKER']).write_text(str(args.port))
HTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
"""

class CliTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / "synthetic.gguf"
        self.model.write_bytes(b"synthetic weights")
        self.engine = self.root / "fake-bloodengine"
        self.engine.write_text(FAKE_ENGINE)
        self.engine.chmod(0o700)
        sampling = {"temperature": 0, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
                    "typical_p": 1.0, "tfs_z": 1.0, "dry_multiplier": 0.0,
                    "xtc_probability": 0.0, "logit_bias": {}, "repetition_penalty": 1.0,
                    "repetition_penalty_prompt": True, "presence_penalty": 0.0, "frequency_penalty": 0.0}
        first = {"id": "unpenalized", "policy": "unpenalized", "prompt": "raw fixture",
                 "prompt_ids": [1, 2], "max_tokens": 32, "sampling": sampling, "expected_text": "52",
                 "expected_tokens": [5, 2, 99], "finish_reason": "stop",
                 "first_token": {"id": 5, "text": "5", "logprob": -1.0}}
        second = {**first, "id": "checkpoint", "policy": "checkpoint",
                  "sampling": {**sampling, "repetition_penalty": 1.1}, "expected_text": "32"}
        second.pop("first_token")
        self.fixture = self.root / "fixture.json"
        self.fixture.write_text(json.dumps({"schema_version": 1, "model": {"id": "synthetic"},
            "reference": {"device": "cpu"}, "artifacts": {"gguf": hashlib.sha256(self.model.read_bytes()).hexdigest()},
            "cases": [first, second]}))

    def run_cli(self, mode="ok", *flags):
        env = {**os.environ, "ACCURACY_FAKE_MODE": mode,
               "ACCURACY_START_MARKER": str(self.root / "started"),
               "ACCURACY_STOP_MARKER": str(self.root / "stopped")}
        return subprocess.run([sys.executable, str(SCRIPT), "--model", str(self.model),
            "--engine", str(self.engine), "--reference", str(self.fixture), "--timeout", "5", "--json", *flags],
            env=env, capture_output=True, text=True, timeout=15)

    def check_report(self, outcome, expected_code):
        self.assertEqual(outcome.returncode, expected_code, outcome.stderr)
        self.assertTrue((self.root / "stopped").exists(), "isolated server was not stopped")
        self.assertNotIn(str(self.root), outcome.stdout)
        return json.loads(outcome.stdout)

    def test_both_explicit_policies_pass(self):
        r = self.check_report(self.run_cli(), 0)
        self.assertEqual((r["passed"], r["total"]), (2, 2))
        self.assertEqual([c["actual_text"] for c in r["cases"]], ["52", "32"])
        self.assertEqual(r["cases"][0]["logprobs"]["status"], "not_requested")

    def test_same_length_wrong_prompt_ids_fail(self):
        r = self.check_report(self.run_cli("token_ids"), 1)
        self.assertEqual(r["passed"], 0)
        self.assertEqual(r["cases"][0]["first_prompt_id_mismatch"], 1)

    def test_wrong_completion_usage_count_fails(self):
        r = self.check_report(self.run_cli("usage_count"), 1)
        self.assertIn("completion usage prompt count differs from reference", r["cases"][0]["errors"])

    def test_exact_text_rejects_extra_space(self):
        r = self.check_report(self.run_cli("wrong_output"), 1)
        self.assertEqual(r["passed"], 0)

    def test_requested_logprobs_pass_and_penalty_is_not_compared(self):
        r = self.check_report(self.run_cli("ok", "--logprobs"), 0)
        self.assertEqual(r["cases"][0]["logprobs"]["absolute_error"], 0.0)
        self.assertEqual(r["cases"][1]["logprobs"]["status"], "not_comparable_under_penalty")

    def test_unsupported_logprobs_never_pass(self):
        r = self.check_report(self.run_cli("unsupported_logprobs", "--logprobs"), 1)
        self.assertEqual(r["cases"][0]["logprobs"]["http_status"], 501)
        self.assertFalse(r["pass"])

    def test_logprob_tolerance(self):
        r = self.check_report(self.run_cli("logprob_error", "--logprobs"), 1)
        self.assertIn("first-token logprob tolerance exceeded", r["cases"][0]["errors"])

    def test_wrong_weights_refused_before_engine_launch(self):
        self.model.write_bytes(b"changed")
        r = self.run_cli()
        self.assertEqual(r.returncode, 2)
        self.assertFalse((self.root / "started").exists())


if __name__ == "__main__":
    unittest.main()
