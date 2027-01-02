#!/usr/bin/env python3
"""Generate T5 fixture from original local safetensors using CPU FP32 greedy generation."""
import argparse
import hashlib
import json
from pathlib import Path

QUESTIONS = [
    ("addition", "What is 17 + 25? Reply with just the number."),
    ("capital", "What is the capital of France? Reply with just the city."),
    ("greeting", "Write a short greeting in English."),
]

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local HF model folder (no downloads)")
    parser.add_argument("--model-id", required=True, help="public HF model identifier")
    parser.add_argument("--revision", required=True, help="public checkpoint commit")
    parser.add_argument("--gguf", type=Path, help="optional GGUF converted from exactly these original weights")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Never select a GPU: this is the independent reference, not a speed test.
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.float32).eval()
    files = sorted(p for p in args.model.iterdir() if p.is_file() and
        (p.suffix in (".json", ".safetensors", ".txt", ".model")))
    if not any(p.suffix == ".safetensors" for p in files):
        parser.error("reference requires safetensors source")
    fixture = {
        "schema_version": 1,
        "model": {"id": args.model_id, "revision": args.revision},
        "reference": {"torch": torch.__version__, "transformers": transformers.__version__, "device": "cpu", "dtype": "float32"},
        "artifacts": {"safetensors": {p.name: sha256(p) for p in files}},
        "cases": [],
    }
    if args.gguf:
        fixture["artifacts"]["gguf"] = sha256(args.gguf)
    for case_id, question in QUESTIONS:
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        ids = inputs["input_ids"][0].tolist()
        checkpoint_penalty = float(model.generation_config.repetition_penalty or 1.0)
        for label, penalty in [("unpenalized", 1.0), ("checkpoint", checkpoint_penalty)]:
            if label == "checkpoint" and penalty == 1.0:
                continue
            with torch.inference_mode():
                result = model.generate(**inputs, max_new_tokens=32, do_sample=False,
                                        repetition_penalty=penalty, temperature=1.0,
                                        top_p=1.0, top_k=0, min_p=None, typical_p=1.0,
                                        return_dict_in_generate=True,
                                        output_logits=True)
                generated = result.sequences[0, len(ids):].tolist()
                lp = result.logits[0][0].float().log_softmax(-1)
                first = int(lp.argmax())
            if not generated:
                raise RuntimeError(f"{case_id}: no generated tokens")
            text = tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            eos = model.generation_config.eos_token_id
            if isinstance(eos, int):
                eos = [eos]
            case = {"id": case_id + "-" + label, "policy": label, "prompt": prompt,
                    "prompt_ids": ids, "max_tokens": 32,
                    "sampling": {"temperature": 0, "top_p": 1.0, "top_k": 0,
                                 "min_p": 0.0, "typical_p": 1.0, "tfs_z": 1.0,
                                 "dry_multiplier": 0.0, "xtc_probability": 0.0, "logit_bias": {},
                                 "repetition_penalty": penalty, "repetition_penalty_prompt": True,
                                 "presence_penalty": 0.0, "frequency_penalty": 0.0},
                    "expected_text": text, "expected_tokens": generated,
                    "finish_reason": "stop" if generated[-1] in (eos or []) else "length"}
            # Raw model logprobs and processed scores are distinct under a repetition penalty.
            # Only unpenalized greedy output has a directly comparable raw-token probability.
            if penalty == 1.0:
                if generated[0] != first:
                    raise RuntimeError(f"{case_id}: unpenalized argmax differs from generated token")
                case["first_token"] = {"id": first,
                    "text": tokenizer.decode([first], skip_special_tokens=False, clean_up_tokenization_spaces=False),
                    "logprob": float(lp[first])}
            fixture["cases"].append(case)
    args.output.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n")
if __name__ == "__main__":
    main()
