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

Checked on that one phone only.
