# Lyber MLX affine experts on Apple Silicon

This native Metal implementation accepts the Lyber HY4.1 Flash and Ling 3.3 Flash MLX packages, including their Cyber variants. Use this source revision of BloodEngine and build fresh shader libraries. The checkpoints contain 4-bit routed experts with 8-bit or floating-point weights elsewhere. Generic MLX-LM compatibility depends on support for the model architecture and package layout.

## Build and run

Use a Mac with Xcode, its Metal compiler, and sufficient unified memory for the resident backbone, caches and temporary buffers. A clean build directory keeps generated files separate. From the repository root, run

```sh
src="$PWD/native/metal/lyber"
build="$(mktemp -d)"
cp "$src"/Makefile "$src"/*.h "$src"/*.mm "$src"/*.metal "$build/"
cd "$build"
make -j4 libbe_lyber.dylib be_lyber_cli test_affine_moe
export BE_METALLIB_DIR="$build"
```

For a Metal 3.2-only toolchain, run `make -j4 m3-only test_affine_moe` in a clean build directory. The packed expert kernels target Metal 3.2. On a compatible M5 device, the full build can also use Metal 4 acceleration for selected dense operations.

Set `MODEL` to the complete local package directory. The following test uses Python's `tokenizers` package to encode a short prompt with the bundled tokenizer, checks that the generated continuation starts with “ Paris”, and records the active kernels and SSD paging counters.

```sh
python3 "$src/smoke_affine_model.py" "$MODEL" --binary "$build/be_lyber_cli" --expert-budget-gb 4
```

Add `--extended` for a second eight-token continuation about Japan. The test checks for the expected “ Tokyo” prefix and basic token diversity. Inspect the remaining text separately.

The native CLI also accepts token IDs directly. Both prompts below encode “The capital of France is”. Choose the command for the matching family.

```sh
# HY4.1 Flash
./be_lyber_cli "$MODEL" --ids 802,8778,299,12749,341 --max-tokens 2 --kv q8 --expert-budget-gb 4

# Ling 3.3 Flash
./be_lyber_cli "$MODEL" --ids 678,7706,300,11406,341 --max-tokens 2 --kv q8 --expert-budget-gb 4
```

The expert budget sets retained cache capacity in GiB. Backbone weights, KV state, active expert staging buffers, and other allocations are additional. Paging can involve large SSD reads per token. Omit the budget for resident experts when memory permits. HY's Engram tables remain SSD-backed. The telemetry field `active_moe_kernel` should report `mlx_affine_q4_g64_m3`. A short text check establishes only the tested generation path. Benchmark quality, sustained speed, speculation and vision separately.

## Tensor layout

Each expert projection has a packed `weight` array of shape `[E, N, K/8]` in U32 and `scales` and `biases` of shape `[E, N, K/64]` in BF16. The least significant nibble encodes the first channel in each word. Dequantization is `code * scale + bias`. The kernels use FP32 accumulation directly from the packed arrays.

| Family | Prefix | Projections | Experts |
| --- | --- | --- | --- |
| HY4.1 | `model.layers.L.mlp.experts` | `gate_up_proj` (gate then up), `down_proj` | 512 |
| Ling 3.3 | `model.layers.L.mlp.switch_mlp` | `gate_proj`, `up_proj`, `down_proj` | 512 |
| Ling DSpark | `dspark.layers.L.mlp.experts` in `dspark/dspark.safetensors` | `gate_proj`, `up_proj`, `down_proj` | 128 |

The loader validates complete triples and their dimensions before dispatch. HY applies the gate cap before SiLU, Ling after SiLU. Paging gathers the same routed experts with matched scales and biases. Prefill requests wider than the available cache are read directly into the active buffers.

## Operator checks

With Python packages `mlx` and `numpy`, run the following in the build directory. The first invocation checks synthetic inputs, invalid tensor handling, and both forced Metal 3 and default execution. The second tests one real layer in an expert shard. The harness compares native output with MLX `gather_qmm`, activation and weighted reduction, requiring a finite relative L2 error below 0.0001.

```sh
python3 "$src/verify_affine_moe.py" --binary "$build/test_affine_moe"
python3 "$src/verify_affine_moe.py" --binary "$build/test_affine_moe" "$EXPERT_SHARD"
```

The harness loads one layer at a time in resident, demand, hot-cache and next-layer prefetch modes. Supplying `dspark.safetensors` also checks that the three-layer drafter can load.
