# AMD HIP engine

Engine 6 discovers AMD GPUs on Linux and connects an explicitly selected HIP library to the BloodEngine C ABI v2.

## Discover devices

```sh
bloodengine discover
```

Discovery loads the installed ROCm HIP runtime at run time, so building the CLI needs no ROCm SDK. The probe reads device properties without selecting a GPU or allocating GPU memory. On a host with an MI210, a discovery line can look like this:

```text
[6] AMD HIP [dev0]:        FOUND  | AMD Instinct MI210 (gfx90a, 104 CUs, mem=64.0 GiB)
```

`FOUND` reports hardware discovery only. Model execution through the HIP engine is not implemented yet (PR 1 adds discovery, CLI wiring, the ABI v2 preflight skeleton, and the standalone HBM bandwidth probe; kernels and decode follow in subsequent PRs).

## Build and test the native skeleton

```sh
cmake -S native/hip -B native/hip/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/hip/build -j
ctest --test-dir native/hip/build --output-on-failure
```

Pass `-DBE_HIP_BUILD_GPU=OFF` to build and run the CPU-only ABI, host `Q8_0` layout, and spill-checker tests on hosts without ROCm. When `hipcc` is available, the build also produces:

- `native/hip/build/be_hip_stream_bench` — standalone STREAM HBM bandwidth ceiling probe.
- `native/hip/build/be_hip_q8_0_gemv_test` — `gfx90a` wave64 `Q8_0` GEMV correctness suite against CPU FP64 (`--bench` runs the `>= 3`-probe median HBM bandwidth benchmark).
- `ctest` target `be_hip_zero_spill_check` — verifies `0` VGPR/SGPR spills, `0` scratch bytes/lane, and `0` LDS across `native/hip/kernels/q8_0_gemv.hip`.

## Select the native engine

```sh
bloodengine run --backend hip --model path/to/model --prompt "Hello"
```

Use `--backend hip` with `run` or `serve`. Specify the native library with `--engine-lib` or `BLOODENGINE_HIP_LIB`. The loader also searches next to the program, in `native/hip/build` and `build` there, in `~/.bloodengine/lib`, `/usr/local/lib`, and then standard library locations. `--backend auto` is unchanged during bring-up.
