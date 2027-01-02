"""Whoever turns the short-list head off to read the logits must also say need_all_logits, or DeepSeek's own quick
heads leave them unfilled. Reads the source only."""
import pathlib
SRC = pathlib.Path(__file__).resolve().parents[1] / "spark" / "spark_engine.cu"
lines = SRC.read_text().split("\n")
off = [i for i, t in enumerate(lines) if "e->cert_head_ready = false" in t]
assert len(off) >= 8, len(off)
for i in off:
    assert "e->need_all_logits = true" in lines[i] + lines[i + 1], f"{SRC.name}:{i + 1}: {lines[i].strip()}"
print(f"PASS {len(off)} readers of the logits ask for all of them")
# Every draw takes the fast sampler. The slow one gives the same word in about 5 ms instead of a fraction of one.
assert "gpu_sampler.enqueue_sample(" not in "\n".join(lines), "a draw takes the slow sampler"
# One function draws for a lone chat and for shared rows, otherwise a named seed gives other words in company.
assert sum("fast_sampler.enqueue_sample(" in t for t in lines) == 1
assert sum("spark_enqueue_gpu_sample(" in t for t in lines) >= 5
print("PASS every draw takes the fast sampler")
