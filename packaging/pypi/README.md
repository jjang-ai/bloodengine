# BloodEngine Python Package

Native hardware-first LLM & omnimodal inference engine written in [Blood](https://github.com/anomalyco/blood), supporting Apple Silicon Metal (`M1-M5`), NVIDIA DGX Spark (`GB10`), NVIDIA Blackwell (`GB300` / `B300` / `RTX PRO 6000` / `RTX 50`), and Vulkan (`AMD` / `Intel` / older NVIDIA / Android).

## Install

```sh
pip install bloodengine
# or
uv tool install bloodengine
```

## Quick Start

```sh
bloodengine discover
bloodengine serve --model /path/to/Qwen3-1.7B-Q8_0.gguf --port 8080

# On NVIDIA DGX Spark or Blackwell Linux hosts, install the matching CUDA backend library:
bloodengine install-backend cuda-spark
# or
bloodengine install-backend cuda-blackwell

# Analyze your machine & get matching open contributor tasks:
bloodengine doctor
```

Full documentation & interactive Hardware Picker: [https://bloodengine.ai/install/](https://bloodengine.ai/install/)
