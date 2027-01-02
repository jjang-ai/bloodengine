"""Run a short deterministic generation check on one local Lyber MLX model.

Uses only the local tokenizer.json. The CLI, metallibs and model must already
exist. Exit status and the JSON report both reflect token and dispatch checks.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from tokenizers import Tokenizer


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--binary", type=Path, default=Path(__file__).with_name("be_lyber_cli"))
    p.add_argument("--expert-budget-gb", type=float, default=4.0)
    p.add_argument("--force-metal3", action="store_true")
    p.add_argument("--extended", action="store_true", help="a different prompt with eight output tokens")
    args = p.parse_args()
    binary, model = args.binary.resolve(), args.model.resolve()
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    if args.extended:
        prompt, answer, count = "The capital of Japan is", " Tokyo", 8
    else:
        prompt, answer, count = "The capital of France is", " Paris", 2
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    expected = tokenizer.encode(answer, add_special_tokens=False).ids
    command = [str(binary), str(model), "--ids", ",".join(map(str, prompt_ids)),
               "--max-tokens", str(count), "--kv", "q8",
               "--expert-budget-gb", str(args.expert_budget_gb)]
    if args.force_metal3:
        command.append("--force-metal3")
    env = dict(os.environ, BE_METALLIB_DIR=str(binary.parent), HF_HUB_OFFLINE="1")
    report = dict(model=model.name, command=command, metallib_dir=env["BE_METALLIB_DIR"],
                  prompt=prompt, prompt_ids=prompt_ids, expected_prefix=answer,
                  expected_prefix_ids=expected, cli_sha256=sha256(binary),
                  metal_sha256=sha256(binary.parent / "be_kernels_m3.metallib"),
                  tokenizer_sha256=sha256(model / "tokenizer.json"),
                  index_sha256=sha256(model / "model.safetensors.index.json"))
    manifest = model / "WEIGHTS.sha256"
    if manifest.exists():
        report["weight_manifest_sha256"] = sha256(manifest)
    start = time.monotonic()
    result = subprocess.run(command, env=env, stdout=subprocess.PIPE, text=True)
    report.update(wall_seconds=time.monotonic() - start, exit_code=result.returncode)
    print(result.stdout, file=sys.stderr, flush=True)
    tokens, tel = [], {}
    for line in result.stdout.splitlines():
        if line.startswith("TOKENS:"):
            tokens = [int(s) for s in line.partition(":")[2].split(",") if s]
        if line.startswith("TELEMETRY:"):
            tel = json.loads(line.partition(":")[2])
    text = tokenizer.decode(tokens, skip_special_tokens=False)
    checks = dict(
        cli_ok=result.returncode == 0,
        token_prefix=tokens[:len(expected)] == expected,
        decoded_prefix=text.startswith(answer),
        prefill_and_decode=tel.get("prompt_tokens") == len(prompt_ids)
        and tel.get("generated_tokens") == len(tokens) == count,
        distinct_tokens=len(set(tokens)) >= (4 if args.extended else 2),
        affine_dispatch=tel.get("active_moe_kernel") == "mlx_affine_q4_g64",
        metal_dispatch=tel.get("native_metal3_dispatches", 0) > 0,
        kv_q8=tel.get("active_kv_cache") == ("DSA-Q8+SWA-BF16" if "hy" in model.name.lower() else "MLA-Q8+KDA-FP32"),
        expert_io=not args.expert_budget_gb or tel.get("ssd_expert_bytes_read", 0) > 0,
    )
    report.update(tokens=tokens, text=text, kernel=tel.get("active_moe_kernel"),
                  telemetry=tel, checks=checks, passed=all(checks.values()))
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())