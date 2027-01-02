# Hexagon NPU (Snapdragon phones)

**Status: BloodEngine finds the NPU, but can't run models on it yet.** Plan: [270](https://github.com/jjang-ai/bloodengine/issues/270).

In Termux on the phone:

```sh
LD_LIBRARY_PATH=/vendor/lib64 ./bloodengine discover
```

On a Galaxy S23 Ultra (Snapdragon 8 Gen 2) this prints:

```
[5] Hexagon NPU:           FOUND  | Hexagon v73 NPU (4 vector units, 8 MB on-chip memory). BloodEngine can't run models on it yet
```

- **Why the setting:** Android lets a program load the phone's NPU library (`libcdsprpc.so`) only when its folder is in `LD_LIBRARY_PATH`. Without it, `discover` says that the NPU is out of reach.
- **Don't add Termux's own `$PREFIX/lib`:** on that phone, Vulkan then no longer finds the GPU.
- **No Hexagon SDK needed:** the probe asks the phone's own library and starts nothing on the NPU.

## Matrix multiplication check

The first piece of the engine is in `native/hexagon`: it multiplies 8-bit inputs with 4-bit or 8-bit weights on the NPU's matrix unit. This check compares every result with integer arithmetic on the processor. In Termux, from the top of the clone:

```sh
pkg install clang lld cmake ninja
cmake -G Ninja -S native/hexagon -B native/hexagon/build && cmake --build native/hexagon/build
LD_LIBRARY_PATH=/vendor/lib64 native/hexagon/build/be_hexagon_matmul_test
```

It ends with `20 of 20 cases exact`. "Another program is using the NPU" means that something else, such as a model server, holds the NPU's on-chip memory: stop that first.

- **Termux's own Clang builds the NPU program.** Released Clang versions don't know the matrix unit's instructions yet, so `npu/hmx.h` has them as machine codes, taken from LLVM's public tables.
- **Only for Hexagon v73** (Snapdragon 8 Gen 2) so far.

Checked on that one phone only.
