"""Exercise batch option parsing, engine load, slot validation and prefill on the CPU."""
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, cuda_include_dir, dense, io_uring_link_flags, shard

cuda = Path(__file__).resolve().parents[1]
spark = cuda / "spark"
engine = (spark / "spark_engine.cu").read_text()
batch = engine[engine.index('extern "C" int32_t be_engine_bench_batch('):engine.index("    /* Run B-wide")]
cli = (spark / "be_infer_cli.cpp").read_text()
cli = re.sub(r'be_engine_(selftest_codecs|engram_bench|embed|vision_forward|generate)\([^;]*;',
             '(abort(),1);', cli)

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp)
    host = (tmp / "loader.cpp").read_text().split("int main(")[0]
    # Report each slot's prompt length as its scripted first token. Skip GPU decode.
    host += r'''
#define be_roce_selftest_cluster(...) BE_ERR_UNAVAILABLE
#define be_engine_reset_state(...) BE_OK
#define cudaMemcpyAsync(d,s,n,k,t) memcpy(d,s,n)
#define forward_causal_internal(e,x,n,p,d,s,last) (*e->d_argmax=(n), true)
'''
    (tmp / "cli.cpp").write_text(host + batch + "    return BE_OK;\n}\n" + cli)
    includes = [spark, cuda / "common", cuda.parent / "common", cuda.parent / "include",
                cuda_include_dir()]
    subprocess.run(["c++", "-std=c++17", "-Werror", *("-I" + str(d) for d in includes),
                    tmp / "cli.cpp", tmp / "io.o", *io_uring_link_flags(includes),
                    "-o", tmp / "cli"], check=True)
    cfg, weights = dense()
    (tmp / "config.json").write_text(json.dumps(cfg))
    shard(tmp / "model.safetensors", weights)
    cmd = [tmp / "cli", "--model", tmp, "--mode", "batch", "--ids", "1,2,3", "--prompt-len", "137"]

    def check(size, steps, firsts, *args):
        result = subprocess.run([*cmd, *args], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert f"BATCH B={size} steps={steps} " in result.stdout, result.stdout
        assert result.stdout.endswith("first_toks=" + firsts + "\n"), result.stdout

    check(3, 32, "137,136,135", "--batch", "3")
    check(4, 32, "137,136,135,137")
    check(4, 0, "", "--gen", "0")
