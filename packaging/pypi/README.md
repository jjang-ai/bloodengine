# BloodEngine Python Package

Native hardware-first LLM & omnimodal inference engine written in [Blood](https://github.com/anomalyco/blood), supporting Apple Silicon Metal (`M1-M5`), NVIDIA DGX Spark (`GB10`), NVIDIA Blackwell (`GB300` / `B300` / `RTX PRO 6000` / `RTX 50`), and Vulkan (`AMD` / `Intel` / older NVIDIA / Android).

## Install

```sh
pip install bloodengine
# or
uv tool install bloodengine
```

The wheels carry the Metal engine (Apple Silicon, macOS 15+) and the Vulkan engine (Linux). There is no CUDA or Windows download yet. On DGX Spark and Blackwell cards under Linux or WSL2, use the install script, which builds from source:

```sh
curl -fsSL https://bloodengine.ai/install.sh | sh
```

On Windows, build from source: [https://bloodengine.ai/install.md](https://bloodengine.ai/install.md)

## Quick Start

```sh
bloodengine discover
bloodengine serve --model /path/to/Qwen3-1.7B-Q8_0.gguf --port 8080

# Analyze your machine & get matching open contributor tasks:
bloodengine doctor
```

Full documentation & interactive Hardware Picker: [https://bloodengine.ai/install/](https://bloodengine.ai/install/)
