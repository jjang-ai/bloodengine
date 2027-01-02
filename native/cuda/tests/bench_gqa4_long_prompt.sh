#!/usr/bin/env bash
# Builds bench_gqa4_long_prompt.cu and runs it. BUILD_ONLY=1 stops before the run.
# ARCH=120a is for an RTX 50 card, the default for a DGX Spark.
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
awk '/^template <bool X_BF16>/ && !past {past = 1; keep = 0}
     NR == 1 || /^\/\* 4b\. / || /^\/\* 4b-2\. / {keep = 1}
     /^\/\* 4a-bf16\. / || /^\/\* 4c-fast\. / {keep = 0}
     keep {print}
     END {print "}"}' native/cuda/spark/spark_fp8_int8_prefill.cuh > "$out/gqa4_cut.cuh"
"${NVCC:-nvcc}" -O3 -std=c++17 -diag-suppress 550 -gencode "arch=compute_${ARCH:-121a},code=sm_${ARCH:-121a}" ${NVCC_FLAGS:-} -I"$out" -Inative/include \
    -Inative/common -Inative/cuda/common -Inative/cuda/spark native/cuda/tests/bench_gqa4_long_prompt.cu -o "$out/bench"
[ -n "${BUILD_ONLY:-}" ] || "$out/bench"
