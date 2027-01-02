# BloodEngine Multi-Registry Packaging & Release Automation

Every tagged GitHub release (`v*`) runs [`.github/workflows/release.yml`](../.github/workflows/release.yml) to build native prebuilt binaries and publish across all channels.

## Channels

| Channel | Package / Repo | Source | Auth / CI Toggle |
|---|---|---|---|
| **GitHub Releases** | `jjang-ai/bloodengine` | `.github/workflows/release.yml` | `GITHUB_TOKEN` (automatic) |
| **PyPI (`pip` / `uv`)** | `bloodengine` | `packaging/pypi/` (`build_wheel.py`) | OIDC Trusted Publisher (`pypi` env) + `PYPI_PUBLISH_ENABLED=true` |
| **npm (`npm` / `npx`)** | `bloodengine` + `@bloodengine/{darwin-arm64,linux-x64,linux-arm64}` | `packaging/npm/` (`stage_packages.py`) | `NPM_TOKEN` (`npm` env, may stage) + `NPM_PUBLISH_ENABLED=true`, then a maintainer approves with 2FA |
| **Homebrew** | `jjang-ai/homebrew-bloodengine` | `packaging/homebrew/render_formula.py` | Repo-scoped deploy key `HOMEBREW_TAP_SSH_KEY` + `HOMEBREW_TAP_ENABLED=true` |
| **Shell / PowerShell** | `bloodengine.ai/install.sh`, `install.ps1` | `scripts/install.sh`, `scripts/install.ps1` | Pulls latest GitHub Release + verifies `SHA256SUMS.txt` |
| **Docker / Nix** | `Dockerfile.cuda`, `Dockerfile.vulkan`, `flake.nix` | `packaging/docker/`, `flake.nix` | Source containers & Nix dev shell |

## Release Checklist (`git tag -a vX.Y.Z -m "BloodEngine vX.Y.Z" && git push origin vX.Y.Z`)

1. Run the workspace gate (`blood check && blood lint && blood test --show-output && blood build bloodengine.cli.main -o /tmp/bloodengine-check && rm -f /tmp/bloodengine-check`).
2. Run Python packaging & contributor tests (`python3 -m unittest discover -s scripts/tests -p 'test_*.py'`).
3. Push tag `v*` — `.github/workflows/release.yml` automatically:
   - Builds `darwin-arm64` (`macos-15`, `libbloodengine_metal.dylib` + Metal 3.2 `be_metal_base.metallib` via `--allow-no-nax`), `linux-x86_64-vulkan` (`ubuntu-24.04`), and `linux-arm64-vulkan` (`ubuntu-24.04-arm`).
   - Generates `SHA256SUMS.txt`, `bloodengine.rb`, 4 PyPI wheels (`macosx_15_0_arm64`, `manylinux_2_28_x86_64`, `manylinux_2_28_aarch64`, `py3-none-any`), and staged npm packages.
   - Publishes GitHub Release + PyPI + npm + Homebrew tap bump + `bloodengine-site-<tag>.tar.gz` (with refreshed contributors, cached avatars, and localized 5-locale site), and auto-commits updated `CONTRIBUTORS.md`, `website/data/contributors.json`, and any new cached avatars back to `main` with `[skip ci]`.

## Packaging Guardrails

- **Keep `/bloodengine` anchored in `.gitignore`:** Unanchored `bloodengine` ignores `packaging/pypi/bloodengine/` and `packaging/npm/bloodengine/`.
- **Relocatable library lookup:** Every native bridge searches executable-relative `../lib/`, `../lib/bloodengine/`, `$BLOODENGINE_HOME/lib/`, and `~/.bloodengine/lib/` (plus `$ORIGIN` / `~/` expansion in `pkg/metal/native/metal_stub.c`). Linux bridges using `readlink()` must define `_POSIX_C_SOURCE 200809L` at top of file.
- **POSIX `install.sh`:** Keep `scripts/install.sh` strictly POSIX `/bin/sh` (`set -eu`, no `pipefail`, no bashisms) so `curl | sh` works on Ubuntu/Debian `dash`.
- **Wheel retagging:** `packaging/pypi/build_wheel.py` rewrites `WHEEL` `Tag:`, `Root-Is-Purelib: false`, `RECORD` SHA-256 hashes, and restores `0o755` executable bits on `_bin/bloodengine`, `.dylib`, and `.so`.
- **npm approval:** the workflow only stages npm versions (`npm stage publish`, npm 11.15+). They go live once a maintainer approves them with 2FA on npmjs.com (Staged Packages) or with `npm stage approve <stage-id>`: platform packages first, `bloodengine` last.
- **npm provenance:** Keep `"repository.url": "git+https://github.com/jjang-ai/bloodengine.git"` and `permissions: { contents: read, id-token: write }` for `npm stage publish --access public --provenance`.
