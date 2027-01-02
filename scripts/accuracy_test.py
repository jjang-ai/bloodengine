#!/usr/bin/env python3
"""T5: strict greedy answer parity with a pinned CPU reference fixture.

Run an isolated BloodEngine server for one model file/folder. All HTTP requests
are raw completions against localhost; no chat-template ambiguity. See
docs/ACCURACY-TEST.md. Python 3.9+, standard library only.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import urllib.error
import urllib.request

from server_test import Failed, OPENER, ROOT, Server, interrupted

DEFAULT_REFERENCE = Path(__file__).with_name("fixtures") / "qwen2-0.5b-instruct.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifact(path, fixture):
    """Refuse mismatched weights or tokenizer assets before starting a server."""
    expected = fixture["artifacts"]
    if path.is_dir():
        manifest = expected.get("safetensors")
        if not isinstance(manifest, dict) or not manifest:
            raise ValueError("fixture has no safetensors manifest")
        actual = {p.name for p in path.iterdir() if p.is_file() and
                  p.suffix in (".json", ".safetensors", ".txt", ".model")}
        if actual != set(manifest):
            raise ValueError("model/checkpoint asset names differ from the reference manifest")
        for name, digest in manifest.items():
            if Path(name).name != name or name in (".", ".."):
                raise ValueError("invalid checkpoint asset name")
            if sha256(path / name) != digest:
                raise ValueError("checkpoint asset SHA-256 differs from reference")
        return "safetensors", manifest
    if path.is_file() and path.suffix.lower() == ".gguf":
        digest = expected.get("gguf")
        if not isinstance(digest, str) or sha256(path) != digest:
            raise ValueError("GGUF SHA-256 differs from the reference conversion")
        return "gguf", digest
    raise ValueError("model must be a local safetensors folder or .gguf file")


def validate_fixture(fixture):
    if fixture.get("schema_version") != 1:
        raise ValueError("unsupported reference schema")
    if not isinstance(fixture.get("model"), dict) or not isinstance(fixture.get("reference"), dict):
        raise ValueError("reference metadata missing")
    cases = fixture.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("no reference cases")
    seen = set()
    for case in cases:
        case_id = case["id"]
        if not isinstance(case_id, str) or case_id in seen:
            raise ValueError("invalid or repeated case id")
        seen.add(case_id)
        if (not isinstance(case["prompt"], str) or not isinstance(case["expected_text"], str)
                or not isinstance(case["prompt_ids"], list) or not case["prompt_ids"]
                or any(type(token) is not int or token < 0 for token in case["prompt_ids"])):
            raise ValueError("invalid prompt or expected answer")
        # Every request must be deterministic, with no model-specific implicit penalty.
        sampling = case["sampling"]
        if (sampling.get("temperature") != 0 or sampling.get("top_p") != 1.0
                or sampling.get("top_k") != 0 or sampling.get("min_p") != 0.0
                or sampling.get("typical_p") != 1.0 or sampling.get("tfs_z") != 1.0
                or sampling.get("dry_multiplier") != 0.0 or sampling.get("xtc_probability") != 0.0
                or sampling.get("logit_bias") != {} or
                sampling.get("presence_penalty") != 0.0 or sampling.get("frequency_penalty") != 0.0
                or sampling.get("repetition_penalty_prompt") is not True
                or not isinstance(sampling.get("repetition_penalty"), (int, float))
                or not math.isfinite(sampling["repetition_penalty"]) or sampling["repetition_penalty"] <= 0):
            raise ValueError("fixture must specify explicit greedy sampling and repetition policy")
        if type(case["max_tokens"]) is not int or not 1 <= case["max_tokens"] <= 1024:
            raise ValueError("invalid token limit")
        if len(case["prompt_ids"]) + case["max_tokens"] > 4096:
            raise ValueError("reference case exceeds isolated context")
        if case.get("finish_reason") not in ("stop", "length"):
            raise ValueError("invalid finish reason")


def post(server, route, payload):
    request = urllib.request.Request(f"http://127.0.0.1:{server.port}{route}",
                                    json.dumps(payload).encode("utf-8"),
                                    {"Content-Type": "application/json"})
    # Use upstream server-test's proxy-free opener so no prompt leaves localhost.
    with OPENER.open(request, timeout=server.timeout) as response:
        return json.load(response)


def compare_case(server, case, logprobs, tolerance):
    row = {"case": case["id"], "policy": case["policy"], "expected_prompt_tokens": len(case["prompt_ids"]),
           "expected_text": case["expected_text"], "expected_finish_reason": case["finish_reason"]}
    errors = []
    try:
        encoded = post(server, "/tokenize", {"content": case["prompt"], "add_special_tokens": False})
        ids = encoded.get("tokens")
        row["prompt_ids_match"] = ids == case["prompt_ids"]
        if not row["prompt_ids_match"]:
            # Same length is not sufficient: report first differing index when available.
            row["actual_prompt_tokens"] = len(ids) if isinstance(ids, list) else None
            if isinstance(ids, list):
                mismatch = next((i for i, (a, b) in enumerate(zip(ids, case["prompt_ids"])) if a != b), None)
                row["first_prompt_id_mismatch"] = mismatch
            errors.append("tokenizer IDs differ from reference")
        if encoded.get("count") != len(case["prompt_ids"]):
            errors.append("tokenizer count differs from reference")

        payload = {"model": "accuracy-test", "prompt": case["prompt"],
                   "max_tokens": case["max_tokens"], **case["sampling"],
                   "seed": 0, "stream": False, "ignore_eos": False,
                   "cache_prompt": False, "skip_prefix_cache": True}
        answer = post(server, "/v1/completions", payload)
        choice = answer["choices"][0]
        usage = answer.get("usage") or {}
        row["actual_prompt_tokens"] = usage.get("prompt_tokens")
        row["actual_text"] = choice.get("text")
        row["actual_finish_reason"] = choice.get("finish_reason")
        row["completion_tokens"] = usage.get("completion_tokens")
        if usage.get("prompt_tokens") != len(case["prompt_ids"]):
            errors.append("completion usage prompt count differs from reference")
        if choice.get("text") != case["expected_text"]:
            errors.append("exact completion text differs from reference")
        if choice.get("finish_reason") != case["finish_reason"]:
            errors.append("finish reason differs from reference")

        first = case.get("first_token")
        if logprobs and first:
            try:
                one = post(server, "/v1/completions", {**payload, "max_tokens": 1, "logprobs": 1})
                probs = one["choices"][0].get("logprobs") or {}
                tokens = probs.get("tokens") or []
                values = probs.get("token_logprobs") or []
                valid = (len(tokens) == 1 and len(values) == 1 and
                         isinstance(values[0], (int, float)) and not isinstance(values[0], bool)
                         and math.isfinite(values[0]))
                if not valid:
                    row["logprobs"] = {"status": "unsupported_or_invalid"}
                    errors.append("requested first-token logprob missing or invalid")
                else:
                    delta = abs(values[0] - first["logprob"])
                    row["logprobs"] = {"status": "measured", "expected_token": first["text"],
                                      "actual_token": tokens[0], "expected": first["logprob"],
                                      "actual": values[0], "absolute_error": delta, "tolerance": tolerance}
                    if tokens[0] != first["text"] or one["choices"][0].get("text") != first["text"]:
                        errors.append("first-token output differs from reference")
                    if one.get("usage", {}).get("prompt_tokens") != len(case["prompt_ids"]):
                        errors.append("first-token request used unexpected prompt count")
                    if delta > tolerance:
                        errors.append("first-token logprob tolerance exceeded")
            except urllib.error.HTTPError as error:
                row["logprobs"] = {"status": "unsupported_or_error", "http_status": error.code}
                errors.append("requested logprob endpoint failed")
        else:
            row["logprobs"] = {"status": "not_requested" if not logprobs else "not_comparable_under_penalty"}
    except urllib.error.HTTPError as error:
        errors.append(f"API request failed (HTTP {error.code})")
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        # Do not print raw server messages or host-local model paths into shareable reports.
        errors.append("unexpected API response or connection failure")
    row["errors"] = errors
    row["pass"] = not errors
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="original safetensors folder or reference GGUF file")
    parser.add_argument("--engine", help="bloodengine executable; defaults to repository build or PATH")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--backend", default="auto", help="backend (e.g. vulkan on its development branch)")
    parser.add_argument("--engine-lib", help="explicit engine library (if needed for an isolated build)")
    parser.add_argument("--kv-cache", default="bf16", help="BF16 by default; use auto for backend-specific defaults")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--policy", choices=("all", "unpenalized", "checkpoint"), default="all")
    parser.add_argument("--logprobs", action="store_true", help="also require live first-token logprobs on unpenalized cases")
    parser.add_argument("--logprobs-tolerance", type=float, default=0.1, help="absolute logprob error limit")
    parser.add_argument("--json", action="store_true", help="emit a path-free synthetic-results JSON report")
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be positive")
    if not math.isfinite(args.logprobs_tolerance) or args.logprobs_tolerance < 0:
        parser.error("logprobs tolerance must be finite and nonnegative")
    if args.logprobs and args.policy == "checkpoint":
        parser.error("raw unpenalized logprobs cannot be compared under the checkpoint penalty")
    built = os.path.join(ROOT, "bloodengine")
    engine = args.engine or (built if os.path.isfile(built) else shutil.which("bloodengine"))
    if not engine or not os.path.isfile(engine):
        parser.error("bloodengine executable not found")
    try:
        fixture = json.loads(args.reference.read_text())
        validate_fixture(fixture)
        fmt, digest = verify_artifact(args.model, fixture)
        cases = [c for c in fixture["cases"] if args.policy == "all" or c["policy"] == args.policy]
        if not cases:
            raise ValueError("reference has no cases with selected policy")
        if args.logprobs and not any(c.get("first_token") for c in cases):
            raise ValueError("reference has no comparable first-token logprobs")
    except (OSError, TypeError, ValueError, KeyError):
        parser.error("invalid reference or model/tokenizer artifact mismatch; verify the pinned manifest")

    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, interrupted)
    serve_args = ["--host", "127.0.0.1", "--spec", "off", "--kv-cache", args.kv_cache]
    if args.backend != "auto":
        serve_args += ["--backend", args.backend]
    if args.engine_lib:
        serve_args += ["--engine-lib", args.engine_lib]
    report = {"model": fixture["model"], "reference": fixture["reference"], "format": fmt,
              "artifact_sha256": digest, "backend": args.backend, "kv_cache": args.kv_cache,
              "spec": "off", "cases": [], "errors": []}
    with tempfile.TemporaryFile(mode="w+") as log:
        server = Server(os.path.abspath(engine), str(args.model.resolve()), serve_args, args.timeout, log)
        try:
            server.start()
            for case in cases:
                if not server.running():
                    report["errors"].append("isolated server exited before completing all cases")
                    break
                report["cases"].append(compare_case(server, case, args.logprobs, args.logprobs_tolerance))
            if server.running():
                server.stop_cleanly()
            else:
                report["errors"].append("isolated server exited unexpectedly")
        except (Failed, OSError, ValueError):
            report["errors"].append("isolated engine failed to start or stop cleanly")
        finally:
            try:
                server.stop()
            except (Failed, OSError):
                report["errors"].append("isolated engine required forced cleanup")
    report["passed"] = sum(row["pass"] for row in report["cases"])
    report["total"] = len(cases)
    report["pass"] = report["passed"] == report["total"] and not report["errors"]
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        for row in report["cases"]:
            print(f"{'PASS' if row['pass'] else 'FAIL'} {row['case']}: {row.get('actual_text')!r}")
            for error in row["errors"]:
                print(f"  {error}")
        for error in report["errors"]:
            print(f"FAIL {error}")
        print(f"{report['passed']}/{report['total']} exact parity cases passed ({fmt}, {args.backend})")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
