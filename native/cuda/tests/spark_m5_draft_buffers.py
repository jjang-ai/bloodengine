#!/usr/bin/env python3
"""CPU check that Mistral 5 drops its recorded drafts before the buffers they hold are freed."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

text = (Path(__file__).resolve().parents[1] / "spark/spark_frontier_mistral5.cuh").read_text()
i = text.index("    bool ensure_mtp_buffers(uint32_t M) {")
grow = text[i:text.index("\n    }\n", i) + 7]
CPP = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
enum { cudaSuccess = 0 };
static std::set<const void*> live;
template <class T> static int cudaMalloc(T** p, size_t n) { *p = static_cast<T*>(std::malloc(n)); live.insert(*p); return 0; }
static void cudaFree(void* p) { live.erase(p); } /* kept from the heap, so that no new buffer takes its place */
struct Mistral {
    uint32_t dim = 8u, mtp_buf_m_cap = 0u;
    float *d_mtp_emb = nullptr, *d_mtp_cat = nullptr, *d_mtp_h = nullptr;
    const void* recorded[3]{}; /* what a recorded draft holds */
    bool ready = false;
    void destroy_graphs() { ready = false; }
    void record() { recorded[0] = d_mtp_emb; recorded[1] = d_mtp_cat; recorded[2] = d_mtp_h; ready = true; }
    bool replay_ok() const { return !ready || (live.count(recorded[0]) && live.count(recorded[1]) && live.count(recorded[2])); }
@GROW@};
int main() {
    for (uint32_t rows : {17u, 137u, 317u, 1025u, 2048u}) {
        Mistral m;
        if (!m.ensure_mtp_buffers(16u)) return 2;
        m.record();
        if (!m.ensure_mtp_buffers(3u) || !m.ready) { std::puts("FAIL a short pass dropped the recorded drafts"); return 1; }
        if (!m.ensure_mtp_buffers(rows) || !m.replay_ok()) { std::printf("FAIL %u rows: a recorded draft holds freed buffers\n", rows); return 1; }
    }
    std::puts("ok");
}
"""
with TemporaryDirectory() as tmp:
    src, exe = Path(tmp) / "t.cpp", Path(tmp) / "t"
    src.write_text(CPP.replace("@GROW@", grow))
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Werror", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
