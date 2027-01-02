"""Run the real Spark CLI, C bridge and generation loops with scripted CPU predictions."""
import json
import os
from pathlib import Path
import re
from struct import pack
import subprocess
from tempfile import TemporaryDirectory
import unittest

from host_loader import build_loader, cuda_include_dir, dense, gguf, io_uring_link_flags, shard


def build_cli(tmp):
    build_loader(tmp, 'for (int id : e->eos_ids) printf("%d ", id);')
    cuda = Path(__file__).resolve().parents[1]
    spark = cuda / "spark"
    engine = (spark / "spark_engine.cu").read_text()
    host = (tmp / "loader.cpp").read_text().split("int main(")[0]
    gen = engine[engine.index("struct SsdKvHeader"):engine.index('extern "C" int32_t be_engine_bench_batch(')]
    gen = re.sub(r'k_eng_argmax_rows_f32<<<[^;]*;', 'predict(e, gen, W);', gen)
    gen = gen.replace("rec_guard.init(e);", "add_recurrent_state(e); rec_guard.init(e);")
    gen = gen.replace("const bool can_graph = ", 'if (getenv("HY41")) { e->frontier_kind = 2; e->hy41_rt = new Hy41Runtime; }\n'
                      '    if (getenv("LING33")) { e->frontier_kind = 3; e->ling33_rt = new Ling33Runtime; }\n'
                      '    if (getenv("EXPERTS")) { e->info.num_experts = 1; e->can_graph_decode = true; }\n'
                      "    const bool can_graph = ")  # Expert models replay their graph in the plain loop.
    gen = re.sub(r'k_eng_\w+<<<[^;]*;', '(void)0;', gen)
    # The native drafters of Hy4.1 and Ling run on scripted predictions too, behind a prompt of three tokens.
    host = host.replace("bool has_native_spec() const { return false; }", "bool has_native_spec() const { return true; }")
    host = host.replace("struct Qwen4Runtime {", "static void predict(be_engine_t* e, unsigned start, unsigned count = 1);\nstruct Qwen4Runtime {")
    host = host.replace("template <class... A> bool forward_rows(A&&...) { return false; }",
                        "bool forward_rows(be_engine_t* e, const int32_t*, const int32_t*, unsigned n, unsigned pos, const int32_t*, bool last, bool all = false) "
                        "{ if (last) predict(e, pos + n - 3); if (all) predict(e, pos - 2, n); return true; }")
    host = re.sub(r"template <class... A> bool (dfly|dspark)_propose\(A&&...\) { return false; }",
                  r"bool \1_propose(be_engine_t*, int32_t, unsigned, unsigned k, std::vector<int32_t>& draft) { draft.assign(k, 7); return true; }", host)
    host += r'''
static void predict(be_engine_t* e, unsigned start, unsigned count) {
    const int32_t ids[] = {9, 7, 5, 3, 0, 12, 13, 14};
    if (start + count > 8) abort();
    memcpy(e->d_argmax, ids + start, count * sizeof(int32_t));
}
static bool capturing = false;
// Fail one token copy, launch or wait from the prompt's upload on, numbered by the environment.
static cudaError_t step(bool upload = false) {
    static bool started;
    static int steps;
    started |= upload;
    const char* fail = getenv("FAIL_STEP");
    if (!fail || !started || ++steps != atoi(fail)) return cudaSuccess;
    fputs("FAILED STEP", stderr);
    return cudaErrorUnknown;
}
// Give the model one recurrent layer, so rejected drafts are replayed.
static void add_recurrent_state(be_engine_t* e) {
    auto& layer = e->layers[0];
    if (!getenv("RECURRENT") || layer.d_sc_state) return;
    layer.kind = LAYER_SHORTCONV;
    layer.sc_k = 2;
    if (cudaMalloc(&layer.d_sc_state, e->info.hidden_size * 4) != cudaSuccess) abort();
}
#undef cudaStreamSynchronize
#define cudaStreamSynchronize(s) step()
#define be_engine_reset_state(e) ((e)->df2.loaded = (e)->opts.draft_path != nullptr)
#define be_engine_reset_slot_state(e, slot) be_engine_reset_state(e)  // The scripted CLI uses one slot.
#undef df2_commit_taps
#undef df2_propose
#define df2_commit_taps(...) ((void)0)
#define df2_propose(e,t,k,draft) draft.assign(k, 7)
#define run_lm_head_argmax(e,h,W) predict(e, gen, W)
#define cudaMemcpyAsync(d,s,n,k,t) (memcpy(d,s,n),step((k)==cudaMemcpyHostToDevice))
#define cudaStreamBeginCapture(...) (capturing=true,cudaSuccess)
#define cudaStreamEndCapture(...) (capturing=false,cudaSuccess)
#define cudaGraphInstantiate(...) cudaSuccess
#define cudaGraphLaunch(...) (predict(e,gen),step())
#define cudaFuncSetAttribute(...) cudaSuccess
#define run_linear(...) ((void)0)
#define forward_causal_internal(e,x,n,p,d,s,last,...) \
    ([&]() { if (!capturing && last) predict(e,(p)+(n)-prompt_len); return true; }())
'''
    host = host.replace("cudaGraphExecDestroy(x) abort()", "cudaGraphExecDestroy(x) ((void)0)")
    host = host.replace("cudaGraphDestroy(x) (abort(),cudaSuccess)", "cudaGraphDestroy(x) cudaSuccess")
    cli = (spark / "be_infer_cli.cpp").read_text()
    cli = re.sub(r'be_engine_(selftest_codecs|engram_bench|embed|vision_forward|bench_batch)\([^;]*;',
                 '(abort(),1);', cli)
    cli = re.sub(r'be_roce_selftest_cluster\([^;]*;', '(abort(),1);', cli)
    (tmp / "engine.cpp").write_text(host + gen)
    (tmp / "cli.cpp").write_text(cli)
    includes = [spark, cuda / "common", cuda.parent / "common", cuda.parent / "include",
                cuda_include_dir()]
    flags = ["c++", "-std=c++17", "-Werror", *("-I" + str(d) for d in includes)]
    uring_libs = io_uring_link_flags(includes)
    subprocess.run([*flags, "-c", tmp / "engine.cpp", "-o", tmp / "engine.o"], check=True)
    objects = [tmp / "engine.o", tmp / "io.o"]
    subprocess.run([*flags, tmp / "cli.cpp", *objects, *uring_libs, "-o", tmp / "cli"], check=True)

    # Resolve the bridge's symbols in this executable so no CUDA library is opened.
    bridge = cuda.parents[1] / "pkg/cuda_spark/native"
    (tmp / "bridge.c").write_text(r'''
#include "spark_bridge.c"
int main(int argc, char** argv) {
    g_spark_lib = dlopen(NULL, RTLD_NOW);
    if (!g_spark_lib) return 2;
    int32_t ids[] = {2, 4, 6}, out[7] = {-1, -1, -1};
    be_spark_infer_stats_t st;
    int rc = be_spark_run_infer((const uint8_t*)argv[1], strlen(argv[1]), ids, 3,
                                7, 0, 0, out, argc == 2 ? 7 : 0, &st);
    printf("%d %u %d %d %d", rc, st.generated_tokens, out[0], out[1], out[2]);
}
''')
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-I" + str(bridge),
                    "-c", tmp / "bridge.c", "-o", tmp / "bridge.o"], check=True)
    subprocess.run(["c++", "-rdynamic", tmp / "bridge.o", *objects, *uring_libs, "-ldl", "-o", tmp / "bridge"], check=True)


class Generation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.tmp = Path(directory.name)
        build_cli(cls.tmp)
        cls.cfg, weights = dense()
        cls.model = dict(cls.cfg, eos_token_id=[3, 7])
        shard(cls.tmp / "model.safetensors", weights)

    def check(self, n, model, generation=None, args=(), prompt="2,4,6"):
        sidecar = self.tmp / "generation_config.json"
        sidecar.unlink(missing_ok=True)
        if generation is not None:
            sidecar.write_text(json.dumps(dict(eos_token_id=generation)))
        if isinstance(model, dict):
            (self.tmp / "config.json").write_text(json.dumps(model))
            model = self.tmp
        output = subprocess.check_output([self.tmp / "cli", "--model", model, "--ids", prompt,
                                          "--gen", "7", *args], text=True)
        tokens = output.split("TOKENS=")[1].splitlines()[0]
        self.assertEqual(tokens, ",".join("9,7,5,3,0,12,13".split(",")[:n]))
        self.assertIn(f" gen={n} ", output)
        return output

    def test_config(self):
        self.check(7, self.cfg)
        self.check(2, self.model)
        self.check(1, dict(self.cfg, eos_token_id=9))
        self.check(5, self.model, 0)
        self.check(3, self.model, [3, 5], args=("--graph", "0"))
        self.check(2, dict(text_config=self.model))
        self.check(4, dict(text_config=self.cfg, eos_token_id=3))
        self.check(2, self.model, [-1, 5.5, "9", 137, None])

    def test_override(self):
        self.check(4, self.model, args=("--eos", "3"))
        self.check(7, self.model, args=("--eos", "-1"))
        self.check(7, self.model, args=("--eos", "-2"))

    def test_spec(self):
        output = self.check(2, self.model, args=("--spec", "1", "--spec-parity"), prompt="2,4,9,7,5,6,2,4")
        self.assertIn("spec=1/", output)
        self.assertIn("parity=PASS", output)

    def test_draft(self):
        args = ("--spec", "1", "--draft-dir", "scripted", "--draft-k", "3")
        output = self.check(2, self.model, args=args)
        self.assertIn("spec=1/3", output)
        self.check(1, self.cfg, 9, args=args)
        self.check(3, self.cfg, 5, args=args)

    def test_failed_copy(self):
        # No generation loop may answer after a failed copy, launch or wait.
        (self.tmp / "config.json").write_text(json.dumps(self.cfg))
        draft = ("--spec", "1", "--draft-dir", "scripted", "--draft-k", "3")
        cases = (("RECURRENT", ("--spec", "1"), "2,4,9,7,5,6,2,4"), ("RECURRENT", draft, "2,4,6"),
                 ("RECURRENT", (*draft, "--gen", "2"), "2,4,6"), ("RECURRENT", (*draft, "--graph", "0"), "2,4,6"),
                 ("PLAIN", (), "2,4,6"), ("PLAIN", ("--graph", "0"), "2,4,6"), ("EXPERTS", (), "2,4,6"),
                 ("HY41", ("--spec", "1"), "2,4,6"), ("LING33", ("--spec", "1"), "2,4,6"))
        for model, args, prompt in cases:
            env = {**os.environ, model: "1"}
            cmd = [self.tmp / "cli", "--model", self.tmp, "--ids", prompt, "--gen", "7", "--eos", "-1", *args]
            clean = subprocess.check_output(cmd, env=env, text=True)
            self.assertIn("TOKENS=9,7", clean)
            for step in range(1, 199):
                result = subprocess.run(cmd, env=dict(env, FAIL_STEP=str(step)), capture_output=True, text=True)
                if "FAILED STEP" not in result.stderr:
                    break
                self.assertNotEqual(result.returncode, 0, f"{model} {args} step {step}")
                self.assertNotIn("TOKENS=", result.stdout)
            self.assertGreater(step, 3)
            self.assertEqual(result.returncode, 0)

    def test_replay(self):
        prefix = self.tmp / "prefix"
        output = self.check(2, self.model, args=("--prompt-len", "137", "--replay", "--ssd-prefix", prefix))
        self.assertIn("REPLAY prompt=137 hit=136 gen=2", output)
        self.assertIn("parity=PASS", output)
        output = self.check(2, self.model, args=("--prompt-len", "317", "--ssd-prefix", prefix))
        self.assertIn("prompt=317 hit=136 gen=2", output)

    def test_gguf(self):
        path = self.tmp / "model.gguf"
        for token, n in ((7, 2), (0, 5), (137, 7)):
            gguf(path, "llama", **{"tokenizer.ggml.eos_token_id": pack("<II", 4, token)})
            self.check(n, path)
            self.check(4, path, args=("--eos", "3"))

        gguf(path, "llama", **{"tokenizer.ggml.eos_token_id": pack("<IB", 7, 0)})
        self.check(7, path)

    def test_gguf_turn_stops(self):
        path = self.tmp / "turn.gguf"
        cfg, weights = dense(7)
        cfg["num_attention_heads"] = 1
        for name in weights:
            if name.endswith(("q_proj.weight", "o_proj.weight")):
                weights[name] = [32, 32]
        # Match the zero-filled GGUF checkpoint, including the tied head.
        pair = self.tmp / "turn"
        pair.mkdir()
        shard(pair / "model.safetensors", weights, value=0)
        for ids in ([3, 7, 5], [3, 5, 7], [7, 3, 5]):
            (pair / "config.json").write_text(json.dumps(dict(cfg, eos_token_id=ids)))
            gguf(path, "llama", **{f"tokenizer.ggml.{key}_token_id": pack("<II", 4, token)
                                   for key, token in zip(("eos", "eot", "eom"), ids)})
            for model in (pair, path):
                loaded = subprocess.check_output([self.tmp / "loader", model], text=True)
                self.assertEqual(list(map(int, loaded.split())), ids)
                self.check(2, model)
                self.check(4, model, args=("--eos", "3"))
                self.check(7, model, args=("--eos", "-1"))
        gguf(path, "llama", **{"tokenizer.ggml.eot_token_id": pack("<IB", 7, 0),
                               "tokenizer.ggml.eom_token_id": pack("<II", 4, 137)})
        self.check(7, path)

    def test_zero(self):
        output = self.check(0, self.cfg, args=("--gen", "0", "--replay", "--spec-parity"))
        self.assertEqual(output.count("parity=PASS"), 2)

    def test_bridge(self):
        (self.tmp / "config.json").write_text(json.dumps(self.model))
        cmd = [self.tmp / "bridge", self.tmp]
        self.assertEqual(subprocess.check_output(cmd, text=True), "0 2 9 7 -1")
        self.assertEqual(subprocess.check_output([*cmd, "empty"], text=True), "0 0 -1 -1 -1")


if __name__ == "__main__":
    unittest.main()
