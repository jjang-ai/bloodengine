#!/usr/bin/env bash
# build_metal_aot.sh — Dual-Target AOT .metallib Pipeline for BloodEngine
#
# Extracts embedded MSL raw-string literals from native/metal/*.mm and native/metal/*.h
# without modifying any source files, and compiles dual AOT .metallib bundles:
#   - be_metal_base.metallib : Apple7-Apple9 (M1-M4) Metal 3.2 (-std=metal3.2 -mmacosx-version-min=15.0)
#   - be_metal_nax.metallib  : Apple10 (M5+) Metal 4.0 NAX/MPP (-std=metal4.0 -mmacosx-version-min=26.0)
# plus per-module {unit}_{base|nax}.metallib artifacts and matching .sha256 source manifests.
#
# Usage:
#   bash scripts/build_metal_aot.sh [--out-dir build/metallib] [--targets all|tts,audio,decision,omnimodal,diffusion,engine]
#
# Copyright (c) 2026 Jinho Jang (jjang-ai)
# Licensed under the MIT License.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
METAL_SRC_DIR="${REPO_ROOT}/native/metal"

OUT_DIR="${REPO_ROOT}/build/metallib"
TARGETS="all"
JOBS=""
KEEP_TMP=0
FAST_MATH=1
PER_TARGET=1
ALLOW_NO_NAX=0
BASE_ONLY=0
BUILD_CLI=0
CLI_OUT="${REPO_ROOT}/build/bloodengine"
BLOOD_CPU_TARGET="${BLOOD_CPU:-native}"

usage() {
    cat <<'EOF'
Usage: build_metal_aot.sh [options]

Options:
  --out-dir <dir>       Output directory for .metallib and .sha256 manifests (default: build/metallib)
  --targets <list>      Comma-separated targets: all,tts,audio,decision,omnimodal,frontier_families,diffusion,engine (default: all)
  --jobs <N>            Parallel metal compilation workers (default: auto)
  --no-fast-math        Compile with -fno-fast-math instead of -ffast-math
  --no-per-target       Emit only combined be_metal_{base|nax}.metallib bundles
  --base-only           Compile only Metal 3.2 base shaders (useful on macOS 15 / Xcode 16 CI)
  --allow-no-nax        Link be_metal_base.metallib even if Metal 4.0 NAX shaders fail on older SDKs
  --keep-tmp            Preserve intermediate .metal/.air files in <out-dir>/.tmp
  --build-cli [path]    Also build native optimized Blood CLI (`BLOOD_CPU=native --opt 3 --lto thin`)
  --cli-only [path]     Skip .metallib build and ONLY build native optimized Blood CLI
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-dir)
            [[ $# -ge 2 ]] || { echo "error: --out-dir requires a value" >&2; exit 2; }
            OUT_DIR="$2"
            shift 2
            ;;
        --out-dir=*)
            OUT_DIR="${1#*=}"
            shift
            ;;
        --targets)
            [[ $# -ge 2 ]] || { echo "error: --targets requires a value" >&2; exit 2; }
            TARGETS="$2"
            shift 2
            ;;
        --targets=*)
            TARGETS="${1#*=}"
            shift
            ;;
        --jobs)
            [[ $# -ge 2 ]] || { echo "error: --jobs requires a value" >&2; exit 2; }
            JOBS="$2"
            shift 2
            ;;
        --jobs=*)
            JOBS="${1#*=}"
            shift
            ;;
        --no-fast-math)
            FAST_MATH=0
            shift
            ;;
        --no-per-target)
            PER_TARGET=0
            shift
            ;;
        --base-only)
            BASE_ONLY=1
            shift
            ;;
        --allow-no-nax)
            ALLOW_NO_NAX=1
            shift
            ;;
        --keep-tmp)
            KEEP_TMP=1
            shift
            ;;
        --build-cli)
            BUILD_CLI=1
            if [[ $# -ge 2 && "${2}" != -* ]]; then
                CLI_OUT="$2"
                shift 2
            else
                shift
            fi
            ;;
        --cli-only)
            BUILD_CLI=2
            if [[ $# -ge 2 && "${2}" != -* ]]; then
                CLI_OUT="$2"
                shift 2
            else
                shift
            fi
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

# Resolve Xcode Metal toolchain (handles CommandLineTools active developer dir transparently)
resolve_metal_toolchain() {
    if xcrun -sdk macosx --find metal >/dev/null 2>&1 && \
       xcrun -sdk macosx --find metallib >/dev/null 2>&1; then
        return 0
    fi

    local cand
    for cand in \
        "/Applications/Xcode.app/Contents/Developer" \
        "/Applications/Xcode-beta.app/Contents/Developer" \
        /Applications/Xcode*.app/Contents/Developer; do
        if [[ -d "${cand}" ]]; then
            if DEVELOPER_DIR="${cand}" xcrun -sdk macosx --find metal >/dev/null 2>&1 && \
               DEVELOPER_DIR="${cand}" xcrun -sdk macosx --find metallib >/dev/null 2>&1; then
                export DEVELOPER_DIR="${cand}"
                return 0
            fi
        fi
    done

    echo "error: Apple Metal AOT toolchain ('xcrun -sdk macosx metal' & 'metallib') not found." >&2
    echo "       Install Xcode with Metal Toolchain or set DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer." >&2
    exit 1
}

build_native_blood_cli() {
    mkdir -p "$(dirname "${CLI_OUT}")"
    echo "[be-blood-native] Building bloodengine.cli.main (BLOOD_CPU=${BLOOD_CPU_TARGET}, --opt 3 --lto thin) -> ${CLI_OUT}"
    (
        cd "${REPO_ROOT}"
        BLOOD_CPU="${BLOOD_CPU_TARGET}" blood build --opt 3 --lto thin bloodengine.cli.main -o "${CLI_OUT}"
    )
    echo "[be-blood-native] Built ${CLI_OUT}"
}

if [[ "${BUILD_CLI}" -eq 2 ]]; then
    build_native_blood_cli
    exit 0
fi

resolve_metal_toolchain

if [[ -z "${JOBS}" ]]; then
    NCPU="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
    if [[ "${NCPU}" -gt 8 ]]; then
        JOBS=8
    else
        JOBS="${NCPU}"
    fi
fi

mkdir -p "${OUT_DIR}"

METAL_VER="$(xcrun -sdk macosx metal --version 2>&1 | head -n 1 || true)"
echo "[be-metal-aot] Toolchain : ${METAL_VER}"
echo "[be-metal-aot] Targets   : ${TARGETS}"
echo "[be-metal-aot] Output    : ${OUT_DIR}"
echo "[be-metal-aot] Jobs      : ${JOBS} (fast_math=${FAST_MATH})"

python3 - "${METAL_SRC_DIR}" "${OUT_DIR}" "${TARGETS}" "${JOBS}" "${FAST_MATH}" "${PER_TARGET}" "${KEEP_TMP}" "${BASE_ONLY}" "${ALLOW_NO_NAX}" <<'PYEOF'
import concurrent.futures
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

metal_src_dir = Path(sys.argv[1]).resolve()
out_dir       = Path(sys.argv[2]).resolve()
targets_arg   = sys.argv[3].strip()
jobs          = max(1, int(sys.argv[4]))
fast_math     = (sys.argv[5] == "1")
per_target    = (sys.argv[6] == "1")
keep_tmp      = (sys.argv[7] == "1")
base_only     = (sys.argv[8] == "1")
allow_no_nax  = (sys.argv[9] == "1")

# Target -> ordered list of (unit_name, filename)
TARGET_FILES = {
    "tts": [
        ("tts", "metal_tts.mm"),
    ],
    "audio": [
        ("audio", "metal_audio.mm"),
    ],
    "decision": [
        ("decision", "metal_decision.mm"),
    ],
    "omnimodal": [
        ("omnimodal", "metal_omnimodal_towers.h"),
        ("audio_tower", "metal_audio_tower.h"),
        ("vit", "metal_vit.h"),
    ],
    "frontier_families": [
        ("frontier_families", "metal_frontier_families.h"),
    ],
    "diffusion": [
        ("diffusion", "metal_diffusion.mm"),
        ("diffusion_mflux", "metal_diffusion_mflux.h"),
        ("diffusion_magi2", "metal_diffusion_magi2.h"),
    ],
    "engine": [
        ("engine", "metal_engine.mm"),
        ("nax_int8", "metal_nax_int8.h"),
        ("gguf_fp4", "metal_gguf_fp4.h"),
        ("mla_frontier", "metal_mla_frontier.h"),
        ("frontier_families", "metal_frontier_families.h"),
        ("omnimodal", "metal_omnimodal_towers.h"),
        ("exl3", "metal_exl3.h"),
        ("dflash2", "metal_dflash2.h"),
        ("dspark", "metal_dspark.h"),
        ("dfly2", "metal_dfly2.h"),
        ("mtp", "metal_mtp.h"),
    ],
}

VALID_TARGETS = list(TARGET_FILES.keys())

if targets_arg == "all" or not targets_arg:
    selected_targets = list(VALID_TARGETS)
else:
    selected_targets = [t.strip().lower() for t in re.split(r"[,\s]+", targets_arg) if t.strip()]
    unknown = [t for t in selected_targets if t not in TARGET_FILES]
    if unknown:
        print(f"error: unknown target(s): {', '.join(unknown)} (valid: all, {', '.join(VALID_TARGETS)})", file=sys.stderr)
        sys.exit(2)

# Collect unique (unit_name, Path) pairs while preserving order
unit_files = []
seen_files = set()
for tgt in selected_targets:
    for unit_name, fname in TARGET_FILES[tgt]:
        fpath = metal_src_dir / fname
        if fpath.is_file() and fpath.name not in seen_files:
            seen_files.add(fpath.name)
            unit_files.append((tgt, unit_name, fpath))

# If 'all' or 'engine' was requested, also pick up any additional native/metal/*.h shaders
if "all" in targets_arg.lower().split(",") or "engine" in selected_targets:
    for fpath in sorted(metal_src_dir.glob("*.h")):
        if fpath.name not in seen_files:
            stem = fpath.stem
            unit_name = stem[6:] if stem.startswith("metal_") else stem
            seen_files.add(fpath.name)
            unit_files.append(("engine", unit_name, fpath))

# Extractor for C++/Obj-C++ raw string literals:
#   static const char* kFooMSL = R"MSL(...)MSL";
#   NSString *naxSrc = @R"(...)";
RAW_START_RE = re.compile(
    r'(?P<sym>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*@?R"(?P<delim>[A-Za-z0-9_]*)\('
)
KERNEL_RE = re.compile(r'\bkernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(')
NAX_BODY_RE = re.compile(r'(?:MetalPerformancePrimitives|<metal_tensor>|mpp::tensor_ops|\bmatmul2d\b|\bcooperative_tensor\b)')

def extract_msl_literals(unit_name: str, src_path: Path):
    text = src_path.read_text(encoding="utf-8", errors="replace")
    pos = 0
    items = []
    while True:
        m = RAW_START_RE.search(text, pos)
        if not m:
            break
        sym = m.group("sym")
        delim = m.group("delim") or ""
        end_tok = f'){delim}"'
        body_start = m.end()
        body_end = text.find(end_tok, body_start)
        if body_end < 0:
            break
        pos = body_end + len(end_tok)
        body = text[body_start:body_end]

        is_msl = (
            delim == "MSL"
            or "#include <metal_stdlib>" in body
            or "MetalPerformancePrimitives" in body
            or bool(KERNEL_RE.search(body))
        )
        if not is_msl:
            continue

        is_nax = bool(NAX_BODY_RE.search(body)) or ("nax" in sym.lower())
        tier = "nax" if is_nax else "base"
        src_bytes = body.encode("utf-8")
        src_sha256 = hashlib.sha256(src_bytes).hexdigest()
        kernels = KERNEL_RE.findall(body)
        items.append({
            "unit": unit_name,
            "symbol": sym,
            "tier": tier,
            "std": "metal4.0" if is_nax else "metal3.2",
            "min_macos": "26.0" if is_nax else "15.0",
            "source_file": src_path.name,
            "bytes": src_bytes,
            "sha256": src_sha256,
            "kernels": kernels,
        })
    return items

extracted = []
for _tgt, unit_name, fpath in unit_files:
    extracted.extend(extract_msl_literals(unit_name, fpath))

if base_only:
    extracted = [it for it in extracted if it["tier"] == "base"]

if not extracted:
    print("error: no MSL shader literals extracted for requested targets.", file=sys.stderr)
    sys.exit(1)

tmp_dir = (out_dir / ".tmp") if keep_tmp else Path(tempfile.mkdtemp(prefix="be_metal_aot_"))
if keep_tmp:
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def atomic_write_text(path: Path, content: str):
    tmp_p = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp_p.write_text(content, encoding="utf-8")
    os.replace(tmp_p, path)

def compile_one(idx: int, item: dict):
    stem = f"{idx:02d}_{item['unit']}_{item['symbol']}_{item['tier']}"
    metal_path = tmp_dir / f"{stem}.metal"
    air_path   = tmp_dir / f"{stem}.air"
    metal_path.write_bytes(item["bytes"])

    cmd = [
        "xcrun", "-sdk", "macosx", "metal",
        f"-std={item['std']}",
        f"-mmacosx-version-min={item['min_macos']}",
        "-ffast-math" if fast_math else "-fno-fast-math",
        "-O2",
        "-c", str(metal_path),
        "-o", str(air_path),
    ]
    t0 = time.monotonic()
    r = subprocess.run(cmd, capture_output=True, text=True)
    dt_ms = (time.monotonic() - t0) * 1000.0
    return item, air_path, r.returncode, r.stderr.strip(), dt_ms

def link_metallib(air_paths, out_path: Path):
    tmp_out = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")
    cmd = ["xcrun", "-sdk", "macosx", "metallib", "-o", str(tmp_out)] + [str(p) for p in air_paths]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        if tmp_out.exists():
            tmp_out.unlink()
        return r.returncode, r.stderr.strip()
    os.replace(tmp_out, out_path)
    return 0, r.stderr.strip()

t_start = time.monotonic()
base_errors = 0
nax_errors = 0
compiled_by_tier = {"base": [], "nax": []}
compiled_by_unit_tier = {}

try:
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = [pool.submit(compile_one, idx, item) for idx, item in enumerate(extracted)]
        for fut in futs:
            item, air_path, rc, stderr_txt, dt_ms = fut.result()
            if rc != 0:
                if item["tier"] == "nax" and allow_no_nax:
                    nax_errors += 1
                    print(
                        f"SKIP [nax ] {item['unit']}:{item['symbol']} ({item['source_file']}) rc={rc} (--allow-no-nax)",
                        file=sys.stderr,
                    )
                else:
                    base_errors += 1
                    print(
                        f"FAIL [{item['tier']:4s}] {item['unit']}:{item['symbol']} ({item['source_file']}) rc={rc}\n{stderr_txt}",
                        file=sys.stderr,
                    )
            else:
                air_sz = air_path.stat().st_size
                print(
                    f"  OK [{item['tier']:4s}] {item['unit']:<14s} {item['symbol']:<24s} "
                    f"kernels={len(item['kernels']):3d} air={air_sz:7d}B  ({dt_ms:6.1f} ms)"
                )
                if stderr_txt:
                    print(f"       warn: {stderr_txt}", file=sys.stderr)
                rec = (item, air_path)
                compiled_by_tier[item["tier"]].append(rec)
                compiled_by_unit_tier.setdefault((item["unit"], item["tier"]), []).append(rec)

    if base_errors > 0:
        print(f"[be-metal-aot] FAILED with {base_errors} shader compilation error(s).", file=sys.stderr)
        sys.exit(1)

    if nax_errors > 0 and allow_no_nax:
        print(f"[be-metal-aot] WARN: {nax_errors} Metal 4.0 NAX shader(s) skipped on this SDK; linking base Metal 3.2 bundle only.", file=sys.stderr)
        compiled_by_tier["nax"] = []
        compiled_by_unit_tier = {k: v for k, v in compiled_by_unit_tier.items() if k[1] != "nax"}

    fast_math_flag = 1 if fast_math else 0

    # Emit per-unit {unit}_{base|nax}.metallib + .sha256
    if per_target:
        for (unit_name, tier), recs in sorted(compiled_by_unit_tier.items()):
            airs = [air for _it, air in recs]
            out_lib = out_dir / f"{unit_name}_{tier}.metallib"
            out_sha = out_dir / f"{unit_name}_{tier}.sha256"
            rc, err_txt = link_metallib(airs, out_lib)
            if rc != 0:
                print(f"FAIL link {out_lib.name}: {err_txt}", file=sys.stderr)
                sys.exit(1)
            lib_sha = sha256_file(out_lib)
            lines = [
                f"# bloodengine AOT metallib manifest (unit={unit_name}, tier={tier})",
                f"# fast_math={fast_math_flag}",
                f"# metallib_sha256={lib_sha}",
            ]
            for it, _air in recs:
                lines.append(f"{it['sha256']}  {it['unit']}  {it['symbol']}  {it['tier']}  {it['source_file']}")
            atomic_write_text(out_sha, "\n".join(lines) + "\n")

    # Emit dual combined bundles: be_metal_base.metallib & be_metal_nax.metallib + .sha256 manifests
    manifest_summary = [
        "# bloodengine Dual-Target AOT .metallib Master Manifest",
        f"# targets={','.join(selected_targets)} fast_math={fast_math_flag}",
    ]

    for tier in ("base", "nax"):
        recs = compiled_by_tier[tier]
        if not recs:
            continue
        std_tag = "metal4.0" if tier == "nax" else "metal3.2"
        airs = [air for _it, air in recs]
        bundle_lib = out_dir / f"be_metal_{tier}.metallib"
        bundle_sha = out_dir / f"be_metal_{tier}.sha256"

        rc, err_txt = link_metallib(airs, bundle_lib)
        if rc != 0:
            print(f"FAIL link {bundle_lib.name}: {err_txt}", file=sys.stderr)
            sys.exit(1)

        lib_sz  = bundle_lib.stat().st_size
        lib_sha = sha256_file(bundle_lib)
        total_kernels = sum(len(it["kernels"]) for it, _ in recs)

        lines = [
            f"# bloodengine AOT bundle manifest (tier={tier}, std={std_tag})",
            f"# fast_math={fast_math_flag}",
            f"# metallib_sha256={lib_sha}",
            f"# metallib_bytes={lib_sz}",
        ]
        for it, _air in recs:
            lines.append(f"{it['sha256']}  {it['unit']}  {it['symbol']}  {it['tier']}  {it['source_file']}")
        atomic_write_text(bundle_sha, "\n".join(lines) + "\n")

        manifest_summary.append(f"{lib_sha}  {bundle_lib.name}  tier={tier}  std={std_tag}  bytes={lib_sz}  units={len(recs)}  kernels={total_kernels}")
        print(
            f"[be-metal-aot] BUNDLE {bundle_lib.name:<24s} std={std_tag:<8s} "
            f"units={len(recs):2d} kernels={total_kernels:3d} size={lib_sz:7d}B ({lib_sz/1024.0:6.1f} KiB) sha256={lib_sha[:16]}"
        )

    atomic_write_text(out_dir / "manifest.sha256", "\n".join(manifest_summary) + "\n")
    total_ms = (time.monotonic() - t_start) * 1000.0
    print(f"[be-metal-aot] Done in {total_ms:.1f} ms (0 errors).")
finally:
    if not keep_tmp:
        shutil.rmtree(tmp_dir, ignore_errors=True)
PYEOF

if [[ "${BUILD_CLI}" -eq 1 ]]; then
    build_native_blood_cli
fi
