#!/usr/bin/env python3
"""
contribute.py — One-command BloodEngine hardware analyzer & contributor helper.

Probes the local machine (OS, CPU, RAM, Apple Silicon / NVIDIA CUDA / Vulkan GPU),
checks installed BloodEngine binaries & native libraries, maps the machine to matching
open jobs from docs/ROADMAP.md, optionally runs selftest / server_test / benchmark,
and prints a privacy-sanitized Markdown report + ready-to-open GitHub Issue URL.

Python 3.9+ standard library only.
"""

from __future__ import annotations

import argparse
import ctypes
import getpass
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import urllib.parse
from pathlib import Path
from typing import Any

REPO = "jjang-ai/bloodengine"


def run_cmd(cmd: list[str], timeout: int = 20) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
        return proc.returncode, out.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        return 127, str(exc)


def sanitize(text: str) -> str:
    """Strip local home directory, username, and hostname from output before sharing."""
    if not text:
        return text
    home = str(Path.home())
    if home and home != "/":
        text = text.replace(home, "~")
    try:
        user = getpass.getuser()
        if user and len(user) > 2:
            text = re.sub(rf"/(?:Users|home)/{re.escape(user)}\b", "~", text)
            text = re.sub(rf"[A-Za-z]:\\Users\\{re.escape(user)}\b", "~", text, flags=re.I)
    except Exception:
        pass
    try:
        host = socket.gethostname()
        if host and len(host) > 3:
            text = text.replace(host, "<host>")
    except Exception:
        pass
    return text


def probe_windows_ram_gb() -> int | None:
    """Return total physical RAM in GiB on Windows via GlobalMemoryStatusEx."""
    if not hasattr(ctypes, "windll"):
        return None
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return max(1, round(int(stat.ullTotalPhys) / (1024**3)))
    except Exception:
        pass
    return None


def _probe_nvidia_and_vulkan(info: dict[str, Any]) -> None:
    if info["tools"].get("nvidia-smi"):
        rc, out = run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
        if rc == 0 and out:
            for line in out.splitlines():
                if line.strip():
                    info["gpus"].append(line.strip())
        rc, smi_hdr = run_cmd(["nvidia-smi"])
        m = re.search(r"CUDA (?:UMD )?Version:\s*([0-9.]+)", smi_hdr)
        if m:
            info["cuda_version"] = m.group(1)

    if info["tools"].get("vulkaninfo"):
        rc, vout = run_cmd(["vulkaninfo", "--summary"])
        if rc == 0 and vout:
            for line in vout.splitlines():
                if "deviceName" in line:
                    name = line.split("=", 1)[-1].strip()
                    if name and name not in info["vulkan_devices"]:
                        info["vulkan_devices"].append(name)


def discovered_vulkan_gpus(discover_out: str) -> list[str]:
    """Names of the Vulkan GPUs in `bloodengine discover` output, without CPU software drivers."""
    names: list[str] = []
    for line in discover_out.splitlines():
        m = re.search(r"Vulkan \[dev\d+\]:\s*FOUND\s*\|\s*(.+) \(([^()]+), Vulkan [0-9.]+, mem=", line)
        if not m:
            continue
        name, kind = m.group(1).strip(), m.group(2)
        if kind.startswith("software") or re.search(r"llvmpipe|lavapipe|swiftshader|softpipe", name, re.I):
            continue
        if name and name not in names:
            names.append(name)
    return names


def probe_machine(repo_root: Path, discover_out: str = "") -> dict[str, Any]:
    os_name = platform.system()
    arch = platform.machine()
    info: dict[str, Any] = {
        "os": os_name,
        "os_version": platform.platform(),
        "arch": arch,
        "ram_gb": None,
        "cpu": platform.processor() or arch,
        "gpus": [],
        "cuda_version": None,
        "vulkan_devices": [],
        "is_wsl": False,
        "is_android": "ANDROID_ROOT" in os.environ or Path("/system/bin/app_process").exists(),
        "hardware_class": "no-gpu",
        "hw_label": "hw:none",
        "recommended_backend": "cpu",
        "starter_model": "Qwen3-1.7B-Q8_0.gguf (https://huggingface.co/Qwen/Qwen3-1.7B-GGUF)",
        "recommended_jobs": [],
        "tools": {},
        "git_commit": "unknown",
    }

    if (repo_root / ".git").exists():
        rc, sha = run_cmd(["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"])
        if rc == 0 and sha:
            info["git_commit"] = sha.splitlines()[0].strip()

    for tool in ("blood", "clang", "clang++", "cmake", "nvcc", "glslangValidator", "vulkaninfo", "nvidia-smi", "gh"):
        path = shutil.which(tool)
        if not path and tool == "blood" and (Path.home() / ".blood/bin/blood").is_file():
            path = str(Path.home() / ".blood/bin/blood")
        info["tools"][tool] = bool(path)

    if os_name == "Darwin":
        rc, chip = run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if rc == 0 and chip:
            info["cpu"] = chip
            info["gpus"].append(chip)
        rc, mem = run_cmd(["sysctl", "-n", "hw.memsize"])
        if rc == 0 and mem.isdigit():
            info["ram_gb"] = round(int(mem) / (1024**3))
        if arch in ("arm64", "aarch64"):
            info["recommended_backend"] = "metal"
            if re.search(r"\bM[56]\b", info["cpu"], re.I):  # the M6 has the same Metal 4 fast paths
                info["hardware_class"] = "apple-m5"
                info["hw_label"] = "hw:m5"
                info["recommended_jobs"] = ["A4 (app compatibility)", "M3 (saved prompt tests)", "A5 (release testing)"]
            elif re.search(r"\bM4\b", info["cpu"], re.I):
                info["hardware_class"] = "apple-m4"
                info["hw_label"] = "hw:m4"
                info["recommended_jobs"] = ["A4 (app compatibility)", "T6 (benchmark report)", "M3 (saved prompt tests)"]
            else:
                info["hardware_class"] = "apple-m1-m3"
                info["hw_label"] = "hw:m1-m3"
                info["recommended_jobs"] = ["A4 (app compatibility)", "T6 (benchmark report)", "M3 (saved prompt tests)"]
            if (info["ram_gb"] or 0) >= 128:
                info["recommended_jobs"].append("M6 (1M-token recall & replay)")

    elif os_name == "Linux":
        try:
            ver_txt = Path("/proc/version").read_text(errors="ignore")
            info["is_wsl"] = "microsoft" in ver_txt.lower()
        except OSError:
            pass
        try:
            for line in Path("/proc/meminfo").read_text(errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    info["ram_gb"] = round(int(line.split()[1]) / (1024 * 1024))
                    break
        except OSError:
            pass

        _probe_nvidia_and_vulkan(info)
        if not info["tools"].get("vulkaninfo") and not info["gpus"]:
            # vulkaninfo is often missing on AMD and Intel hosts; the engine can still see the GPU.
            info["vulkan_devices"] = discovered_vulkan_gpus(discover_out)

        gpu_blob = " ".join(info["gpus"] + info["vulkan_devices"])
        if info["is_android"]:
            info["hardware_class"] = "android"
            info["hw_label"] = "hw:android"
            info["recommended_backend"] = "vulkan"
            info["starter_model"] = "Qwen3-0.6B-Q8_0.gguf (https://huggingface.co/Qwen/Qwen3-0.6B-GGUF)"
            info["recommended_jobs"] = ["V9 (Android Vulkan checks & llama.cpp baseline)", "V4 (GGUF formats)"]
        elif re.search(r"GB10|DGX Spark", gpu_blob, re.I):
            info["hardware_class"] = "dgx-spark"
            info["hw_label"] = "hw:spark"
            info["recommended_backend"] = "cuda-spark"
            info["recommended_jobs"] = ["A4 (app reports)", "T8 (24h soak)", "M1 (GLM-5.4 / Kimi-K3.1 multi-Spark)", "M7 (Spark vision)"]
        elif re.search(r"GB300|B300|B200", gpu_blob, re.I):
            info["hardware_class"] = "blackwell-dc"
            info["hw_label"] = "hw:blackwell"
            info["recommended_backend"] = "cuda-blackwell"
            info["recommended_jobs"] = ["N3 (full end-to-end GB300/B300 model runs)", "A4 (app reports)"]
        elif re.search(r"RTX 50\d0|RTX PRO [56]000|Blackwell", gpu_blob, re.I):
            info["hardware_class"] = "blackwell"
            info["hw_label"] = "hw:blackwell"
            info["recommended_backend"] = "cuda-blackwell"
            info["recommended_jobs"] = ["A4 (app reports)", "M9 (hybrid RAM/VRAM offload on 16GB cards)", "N2 (multi-GPU Blackwell)"]
        elif re.search(r"AMD|Radeon|RX \d|BC-?250|Strix", gpu_blob, re.I):
            info["hardware_class"] = "amd-vulkan"
            info["hw_label"] = "hw:amd"
            info["recommended_backend"] = "vulkan"
            info["starter_model"] = "Qwen3-0.6B-Q8_0.gguf (https://huggingface.co/Qwen/Qwen3-0.6B-GGUF)"
            info["recommended_jobs"] = ["V9 (card report + vulkaninfo + llama.cpp baseline)", "V6 (serve + A4 apps on AMD)", "V5 (Vulkan speed)"]
        elif re.search(r"Intel|Arc ", gpu_blob, re.I):
            info["hardware_class"] = "intel-vulkan"
            info["hw_label"] = "hw:intel"
            info["recommended_backend"] = "vulkan"
            info["starter_model"] = "Qwen3-0.6B-Q8_0.gguf (https://huggingface.co/Qwen/Qwen3-0.6B-GGUF)"
            info["recommended_jobs"] = ["V9 (Intel Arc card report + llama.cpp baseline)", "V6 (serve checks)", "V5 (Vulkan speed)"]
        elif re.search(r"RTX [234]0\d0|RTX A\d|Quadro|NVIDIA", gpu_blob, re.I):
            info["hardware_class"] = "older-nvidia-vulkan"
            info["hw_label"] = "hw:ampere"
            info["recommended_backend"] = "vulkan"
            info["starter_model"] = "Qwen3-0.6B-Q8_0.gguf (https://huggingface.co/Qwen/Qwen3-0.6B-GGUF)"
            info["recommended_jobs"] = ["V9 (Vulkan card report + llama.cpp baseline)", "V6 (serve checks)", "V4 (GGUF formats)"]
        else:
            info["recommended_jobs"] = ["T9 (inspect real GGUF/safetensors files)", "T1 (host tests)", "T4 (file parser fuzzing)"]
    else:
        info["ram_gb"] = probe_windows_ram_gb()
        _probe_nvidia_and_vulkan(info)
        if not info["gpus"] and shutil.which("powershell"):
            rc, ps_out = run_cmd([
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name",
            ])
            if rc == 0 and ps_out:
                for line in ps_out.splitlines():
                    name = line.strip()
                    if name and name not in info["gpus"]:
                        info["gpus"].append(name)

        gpu_blob = " ".join(info["gpus"] + info["vulkan_devices"])
        info["hardware_class"] = "windows"
        info["hw_label"] = "hw:windows"
        if re.search(r"RTX 50\d0|RTX PRO [56]000|Blackwell", gpu_blob, re.I):
            info["hardware_class"] = "windows-blackwell"
            info["hw_label"] = "hw:blackwell"
            info["recommended_backend"] = "cuda-blackwell"
            info["starter_model"] = "Qwen3-1.7B-Q8_0.gguf (https://huggingface.co/Qwen/Qwen3-1.7B-GGUF)"
            info["recommended_jobs"] = [
                "X3 (native Windows RTX 50 build & serve, see docs/ROADMAP.md#rtx-50-in-windows-itself)",
                "A4 (app reports)",
            ]
        elif gpu_blob.strip():
            info["hardware_class"] = "windows-vulkan"
            info["recommended_backend"] = "vulkan"
            info["starter_model"] = "Qwen3-0.6B-Q8_0.gguf (https://huggingface.co/Qwen/Qwen3-0.6B-GGUF)"
            info["recommended_jobs"] = [
                "V9 (Windows Vulkan checks, see docs/VULKAN.md)",
                "X3 (native Windows build testing)",
            ]
        else:
            info["recommended_backend"] = "cpu"
            info["starter_model"] = "Qwen3-0.6B-Q8_0.gguf (https://huggingface.co/Qwen/Qwen3-0.6B-GGUF)"
            info["recommended_jobs"] = [
                "X3 (native Windows build testing)",
                "T9 (inspect real GGUF/safetensors files)",
            ]

    return info


def find_binary(repo_root: Path, explicit: str | None) -> Path | None:
    # Resolve the path: `Path("./bloodengine")` is the bare name, which would be looked up on PATH.
    if explicit:
        p = Path(explicit)
        return p.resolve() if p.is_file() else None
    exe = "bloodengine.exe" if platform.system() == "Windows" else "bloodengine"
    for cand in (
        repo_root / exe,
        Path.home() / ".bloodengine/bin" / exe,
        Path(shutil.which(exe) or ""),
    ):
        if str(cand) and cand.is_file():
            return cand.resolve()
    return None


def build_issue_markdown(info: dict[str, Any], discover_out: str, extra_out: str, job_id: str) -> str:
    machine = ", ".join(info["gpus"] or info["vulkan_devices"] or [info["cpu"]])
    ram = f"{info['ram_gb']} GB RAM" if info.get("ram_gb") else "RAM unknown"
    sys_line = info["os_version"]
    if info.get("cuda_version"):
        sys_line += f" (CUDA {info['cuda_version']})"
    if info.get("is_wsl"):
        sys_line += " [WSL2]"
    blocks = [
        f"Job: {job_id}",
        f"Machine: {machine} ({ram})",
        f"System: {sys_line}",
        f"Commit: {info['git_commit']}",
        f"Recommended backend: {info['recommended_backend']}",
        "",
        "### `bloodengine discover`",
        "```text",
        sanitize(discover_out or "(bloodengine binary not built yet)"),
        "```",
    ]
    if extra_out:
        blocks.extend(["", "### Additional checks", "```text", sanitize(extra_out), "```"])
    return "\n".join(blocks)


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze your machine, match BloodEngine roadmap jobs, and generate a sanitized report.")
    ap.add_argument("--engine", default=None, help="Path to bloodengine executable")
    ap.add_argument("--run-selftest", action="store_true", help="Run `bloodengine selftest` and include output")
    ap.add_argument("--model", default=None, help="Optional local model path to run server_test.py")
    ap.add_argument("--job", default="", help="Roadmap job ID for the report title (e.g. V9, A4, T6)")
    ap.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    ap.add_argument("--submit", action="store_true", help="Create a GitHub issue directly via `gh issue create`")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    binary = find_binary(repo_root, args.engine)
    if args.engine and not binary:
        print(f"error: bloodengine executable not found: {sanitize(args.engine)}", file=sys.stderr)
        return 1

    discover_out = ""
    if binary:
        rc, discover_out = run_cmd([str(binary), "discover"], timeout=30)
        if rc != 0:
            print(f"error: could not start `{sanitize(str(binary))} discover` (exit {rc}): {sanitize(discover_out)}", file=sys.stderr)
            return 1

    info = probe_machine(repo_root, discover_out)

    extra_sections: list[str] = []
    if binary:
        if args.run_selftest:
            _, st_out = run_cmd([str(binary), "selftest"], timeout=120)
            extra_sections.append("=== bloodengine selftest ===\n" + st_out)
        if args.model and (repo_root / "scripts/server_test.py").is_file():
            _, srv_out = run_cmd(
                [sys.executable, str(repo_root / "scripts/server_test.py"), "--engine", str(binary), "--model", args.model],
                timeout=240,
            )
            extra_sections.append("=== scripts/server_test.py ===\n" + srv_out)

    default_job = args.job or (info["recommended_jobs"][0].split()[0] if info["recommended_jobs"] else "A4")
    report_md = build_issue_markdown(info, discover_out, "\n\n".join(extra_sections), default_job)

    short_hw = (info["gpus"] or info["vulkan_devices"] or [info["cpu"]])[0]
    issue_title = f"{default_job}: {short_hw}, {info['os']}"
    issue_url = (
        f"https://github.com/{REPO}/issues/new?"
        + urllib.parse.urlencode({
            "template": "hardware_report.yml",
            "title": issue_title,
            "labels": f"hardware-report,{info['hw_label']}",
        })
    )

    if args.json:
        payload = {
            "machine": info,
            "binary": sanitize(str(binary)) if binary else None,
            "discover": sanitize(discover_out),
            "issue_title": issue_title,
            "issue_url": issue_url,
            "report_markdown": report_md,
        }
        print(json.dumps(payload, indent=2))
        return 0

    print("BloodEngine Contributor Hardware Analyzer")
    print("=========================================")
    print(f"Machine class      : {info['hardware_class']} (backend: {info['recommended_backend']})")
    print(f"OS / Arch / RAM    : {info['os']} / {info['arch']} / {info['ram_gb'] or '?'} GB")
    print(f"Detected GPU(s)    : {', '.join(info['gpus'] or info['vulkan_devices'] or ['none detected'])}")
    print(f"BloodEngine binary : {sanitize(str(binary)) if binary else 'not built yet (see INSTALL.md)'}")
    print(f"Starter model      : {info['starter_model']}")
    print("Best matching Roadmap jobs:")
    for j in info["recommended_jobs"]:
        print(f"  - {j}")
    print("\n--- Copy-ready sanitized GitHub report ---\n")
    print(report_md)
    print("\nOpen pre-filled GitHub issue:")
    print(f"  {issue_url}")

    if args.submit:
        if not info["tools"]["gh"]:
            print("error: `gh` CLI is required for --submit.", file=sys.stderr)
            return 2
        rc, out = run_cmd([
            "gh", "issue", "create",
            "--repo", REPO,
            "--title", issue_title,
            "--body", report_md,
            "--label", "hardware-report",
        ], timeout=30)
        print(out)
        return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
