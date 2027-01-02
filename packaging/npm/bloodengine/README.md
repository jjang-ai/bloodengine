# BloodEngine (`npm` / `npx`)

Native hardware-first LLM & omnimodal inference engine written in Blood.

```sh
npm install -g bloodengine
bloodengine discover
bloodengine serve --model /path/to/Qwen3-1.7B-Q8_0.gguf --port 8080

# Or zero-install check:
npx bloodengine doctor
```

On NVIDIA DGX Spark or Blackwell Linux hosts, install the matching CUDA engine library with:

```sh
curl -fsSL https://bloodengine.ai/install.sh | sh
```

Interactive Hardware Picker & agent-ready install guide: [https://bloodengine.ai/install/](https://bloodengine.ai/install/)
