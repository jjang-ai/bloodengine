# Host tests

The tests in `native/cuda/tests/*.py` check the CUDA engine's code on a CPU. They need no GPU, no CUDA driver and no model. One command runs them all and says what is missing:

```sh
python3 scripts/run_host_tests.py
```

## Setup

- Linux and Python 3.9 or newer
- A C and C++ compiler: `c++`, `cc` and `g++`. On Debian and Ubuntu: `sudo apt install build-essential`
- The CUDA 13 headers. About half of the tests need them
- Optional: `liburing.h`. On Debian and Ubuntu: `sudo apt install liburing-dev`

If the CUDA Toolkit is installed, its headers are found through `CUDA_HOME`, `CUDA_PATH`, `nvcc`, `/usr/local/cuda` or `/opt/cuda`, in that order.

Without the Toolkit, NVIDIA's Python packages have the headers. This puts them in a folder of their own:

```sh
python3 -m pip install --no-deps --target "$HOME/cuda-headers" nvidia-cuda-runtime nvidia-cuda-crt nvidia-cuda-cccl
export CUDA_HOME="$HOME/cuda-headers/nvidia/cu13"
```

## Options

| Option | Meaning |
|---|---|
| `<name> ...` | Run only these tests. Patterns work: `'spark_gguf_*'` |
| `--list` | List the tests and what each one needs, and run nothing |
| `-j <n>`, `--jobs <n>` | Tests at once. Default: one per processor core, at most 4 |
| `--timeout <s>` | Seconds per test. Default 900 |
| `--strict` | Also fail if a test could not run. For CI |
| `-v`, `--verbose` | Show the output of every test. Without it, only failed tests show theirs |

## Reading the result

The last line counts the tests: `passed`, `failed` and `not run`. A test that misses something is `not run`, with the reason, and never counts as passed. Some tests also have a part for a real GPU. Without one they pass `in part`, and the line says what was left out. Three tests can't leave that part out once `nvcc` is installed, so on a machine with `nvcc` and no GPU they are `not run`.

`spark_io_cancel` needs `io_uring`. Where that is blocked, as it can be in a container, it is `not run`.

Exit codes: 0 = no test failed, 1 = a test failed, or with `--strict` could not run, 2 = wrong arguments, 3 = no test could run.

The command has tests of its own in `scripts/tests/test_run_host_tests.py`.
