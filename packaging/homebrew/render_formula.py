#!/usr/bin/env python3
"""
render_formula.py — Generate Formula/bloodengine.rb for jjang-ai/homebrew-bloodengine from SHA256SUMS.txt.
"""

from __future__ import annotations

import argparse
from pathlib import Path

TEMPLATE = """class Bloodengine < Formula
  desc "Native hardware-first LLM & omnimodal inference engine written in Blood"
  homepage "https://bloodengine.ai"
  version "{version}"
  license "MIT"

  on_macos do
    on_arm do
      url "https://github.com/jjang-ai/bloodengine/releases/download/{tag}/bloodengine-{tag}-darwin-arm64.tar.gz"
      sha256 "{sha_darwin_arm64}"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/jjang-ai/bloodengine/releases/download/{tag}/bloodengine-{tag}-linux-arm64-vulkan.tar.gz"
      sha256 "{sha_linux_arm64}"
    end
    on_intel do
      url "https://github.com/jjang-ai/bloodengine/releases/download/{tag}/bloodengine-{tag}-linux-x86_64-vulkan.tar.gz"
      sha256 "{sha_linux_x86_64}"
    end
  end

  def install
    bin.install "bloodengine"
    lib.install Dir["lib/libbloodengine_*"] if Dir.exist?("lib")
    lib.install Dir["libbloodengine_*"] unless Dir["libbloodengine_*"].empty?
    if Dir.exist?("metallib") && !Dir["metallib/*"].empty?
      (share/"bloodengine/metallib").install Dir["metallib/*"]
    end
  end

  def caveats
    <<~EOS
      Run hardware discovery:
        bloodengine discover

      On NVIDIA DGX Spark or Blackwell Linux hosts, install the matching CUDA backend:
        curl -fsSL https://bloodengine.ai/install.sh | sh

      Start the 5-door OpenAI / Anthropic / Ollama server:
        bloodengine serve --model /path/to/model.gguf --port 8080
    EOS
  end

  test do
    assert_match "BloodEngine Hardware Discovery", shell_output("#{{bin}}/bloodengine discover")
  end
end
"""


def parse_sums(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            out[parts[1].lstrip("*")] = parts[0]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sums", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("dist/homebrew/bloodengine.rb"))
    args = ap.parse_args()

    sums = parse_sums(args.sums)
    tag = args.tag
    ver = tag.lstrip("v")
    formula = TEMPLATE.format(
        version=ver,
        tag=tag,
        sha_darwin_arm64=sums.get(f"bloodengine-{tag}-darwin-arm64.tar.gz", "REPLACE_SHA256"),
        sha_linux_arm64=sums.get(f"bloodengine-{tag}-linux-arm64-vulkan.tar.gz", "REPLACE_SHA256"),
        sha_linux_x86_64=sums.get(f"bloodengine-{tag}-linux-x86_64-vulkan.tar.gz", "REPLACE_SHA256"),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(formula, encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
