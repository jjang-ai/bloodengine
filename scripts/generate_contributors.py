#!/usr/bin/env python3
"""
generate_contributors.py — Automated, release-aware community contributors aggregator.

Fetches releases, merged PRs, and hardware verification / audit issues from GitHub,
excludes repository co-owners (jjang-ai, Blackwellboy) and bots, deduplicates each
contributor into one canonical profile with aggregate counts across releases, classifies
their contributions into hardware/chip and subsystem categories, and writes:
  - website/data/contributors.json
  - CONTRIBUTORS.md (optional via --markdown-out)

Standard library only (Python 3.9+). Works in GitHub Actions with GITHUB_TOKEN or locally
via `gh api` / unauthenticated GitHub REST API.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_REPO = "jjang-ai/bloodengine"
DEFAULT_EXCLUDED = {
    "jjang-ai",
    "blackwellboy",
    "dependabot[bot]",
    "github-actions[bot]",
    "renovate[bot]",
}

# Ordered category taxonomy (hardware/silicon first, then subsystems)
CATEGORY_META: list[dict[str, str]] = [
    {"id": "vulkan", "group": "hardware", "label": "Vulkan"},
    {"id": "amd", "group": "hardware", "label": "AMD Radeon"},
    {"id": "intel", "group": "hardware", "label": "Intel Arc"},
    {"id": "android", "group": "hardware", "label": "Android"},
    {"id": "dgx-spark", "group": "hardware", "label": "DGX Spark"},
    {"id": "blackwell", "group": "hardware", "label": "Blackwell"},
    {"id": "ampere-nvidia", "group": "hardware", "label": "Older NVIDIA"},
    {"id": "apple-m5", "group": "hardware", "label": "Apple M5"},
    {"id": "apple-m4", "group": "hardware", "label": "Apple M4"},
    {"id": "apple-m1-m3", "group": "hardware", "label": "Apple M1-M3"},
    {"id": "windows", "group": "hardware", "label": "Windows"},
    {"id": "serving-api", "group": "area", "label": "Serving & API"},
    {"id": "formats-quant", "group": "area", "label": "Formats & Quant"},
    {"id": "tokenizer-schema", "group": "area", "label": "Tokenizer & Schema"},
    {"id": "specdec-cache", "group": "area", "label": "SpecDec & Cache"},
    {"id": "benchmarks-qa", "group": "area", "label": "Benchmarks & QA"},
    {"id": "security-audit", "group": "area", "label": "Security & Audit"},
    {"id": "docs", "group": "area", "label": "Docs"},
]

CATEGORY_ORDER = {c["id"]: idx for idx, c in enumerate(CATEGORY_META)}
CATEGORY_LABEL = {c["id"]: c["label"] for c in CATEGORY_META}

# GitHub label -> category mapping (Tier 1)
LABEL_MAP: dict[str, str] = {
    "area:vulkan": "vulkan",
    "hw:vulkan": "vulkan",
    "vulkan": "vulkan",
    "hw:amd": "amd",
    "amd": "amd",
    "hw:intel": "intel",
    "intel": "intel",
    "hw:android": "android",
    "android": "android",
    "hw:spark": "dgx-spark",
    "hw:dgx-spark": "dgx-spark",
    "area:spark": "dgx-spark",
    "hw:blackwell": "blackwell",
    "area:blackwell": "blackwell",
    "hw:ampere": "ampere-nvidia",
    "hw:older-nvidia": "ampere-nvidia",
    "hw:m5": "apple-m5",
    "hw:m4": "apple-m4",
    "hw:m1-m3": "apple-m1-m3",
    "area:metal": "apple-m1-m3",
    "hw:windows": "windows",
    "os:windows": "windows",
    "area:serve": "serving-api",
    "area:formats": "formats-quant",
    "area:tokenizer": "tokenizer-schema",
    "area:specdec": "specdec-cache",
    "area:cache": "specdec-cache",
    "area:bench": "benchmarks-qa",
    "hardware-report": "benchmarks-qa",
    "security": "security-audit",
    "audit": "security-audit",
    "documentation": "docs",
    "docs": "docs",
}

# Regex inference on titles / labels / paths (Tier 2)
KEYWORD_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("vulkan", re.compile(r"\b(?:vulkan|lavapipe|spirv|glsl|v[3-9]|native/vulkan)\b", re.I)),
    ("amd", re.compile(r"\b(?:amd|radeon|rx\s*\d{3,4}|bc-?250|strix\s*halo|rocm|mi[23]\d0[a-z]*|rdna\s*[234])\b", re.I)),
    ("intel", re.compile(r"\b(?:intel|arc\s*[ab]?\d{3}[a-z]*|arrow\s*lake|lunar\s*lake|meteor\s*lake)\b", re.I)),
    ("android", re.compile(r"\b(?:android|termux|adreno|mali-?g\d+|galaxy\s*s\d{2}|pixel\s*\d+|oneplus\s*\d+|snapdragon)\b", re.I)),
    ("dgx-spark", re.compile(r"\b(?:dgx\s*spark|gb10|sm_?121|native/cuda/spark)\b|\bspark[:(]", re.I)),
    (
        "blackwell",
        re.compile(
            r"\b(?:blackwell|rtx\s*50\d0|rtx\s*pro\s*[456]000|pro\s*6000|gb[23]00|b[23]00|sm_?120|sm_?103|sm_?100|discrete\s*gpus?)\b",
            re.I,
        ),
    ),
    (
        "ampere-nvidia",
        re.compile(
            r"\b(?:rtx\s*[234]0\d0|rtx\s*a\d{4}|quadro\s*rtx|ampere|ada\s*lovelace|turing|hopper|a100|h100|h200|l40s?|l4|v100|p100)\b",
            re.I,
        ),
    ),
    ("apple-m5", re.compile(r"\b(?:m[56](?:\s*(?:pro|max|ultra))?|apple10|metal\s*4|nax)\b", re.I)),
    ("apple-m4", re.compile(r"\b(?:m4(?:\s*(?:pro|max|ultra))?)\b", re.I)),
    ("apple-m1-m3", re.compile(r"\b(?:m[123](?:\s*(?:pro|max|ultra))?|apple\s*silicon|metal|native/metal)\b", re.I)),
    ("windows", re.compile(r"\b(?:windows(?:\s*1[01])?|wsl2?|msvc|mingw|x3)\b", re.I)),
    ("serving-api", re.compile(r"\b(?:serve|http|sse|responses|anthropic|ollama|openai|tool-?call|cors|a4|a6|server\s*test)\b", re.I)),
    ("formats-quant", re.compile(r"\b(?:gguf|safetensors|exl3|jang|nvfp4|mxfp[48]|q4_k|q8_0|fp8|bf12|quant|formats?|t9)\b", re.I)),
    ("tokenizer-schema", re.compile(r"\b(?:tokenizer|schema|json\s*schema|bpe|sampling|enum)\b", re.I)),
    ("specdec-cache", re.compile(r"\b(?:specdec|dflash|dfly|dspark|mtp|draft|prefix\s*cache|prompt\s*cache|saved-?prompt|mongrelkv|retry|retries)\b", re.I)),
    ("benchmarks-qa", re.compile(r"\b(?:bench|benchmark|accuracy|soak|t[1-8]|test|tests|verification\s*report|vulkaninfo)\b", re.I)),
    ("security-audit", re.compile(r"\b(?:security|audit|fail-?closed|placeholder\s*values|csrf|xss)\b", re.I)),
    ("docs", re.compile(r"(?:^docs[:(]|\bdocs\b|\breadme\b|\broadmap\b)", re.I)),
]

# Dynamic + curated silicon/device matchers so new contributors with new cards/phones/Macs
# automatically get clean display badges without requiring manual updates per chip.
CHIP_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bGalaxy\s+S23\s+Ultra\b", re.I), "Galaxy S23 Ultra (Adreno 740)"),
    (re.compile(r"\bDGX\s+Spark\b|\bGB10\b", re.I), "DGX Spark GB10"),
    (re.compile(r"\bDGX\s+Station\s+GB300\b|\bGB300\b", re.I), "DGX Station GB300"),
    (re.compile(r"\bGB200\b", re.I), "NVIDIA GB200"),
    (re.compile(r"\bRTX\s+PRO\s+6000\b", re.I), "RTX PRO 6000 Blackwell"),
    (re.compile(r"\bRTX\s+PRO\s+5000\b", re.I), "RTX PRO 5000 Blackwell"),
    (re.compile(r"\bStrix\s+Halo\b", re.I), "AMD Strix Halo"),
    (re.compile(r"\bBC-?250\b", re.I), "AMD BC-250"),
]

# Generalized extractors: (regex, formatter(match) -> clean badge string)
DYNAMIC_CHIP_EXTRACTORS: list[tuple[re.Pattern[str], Any]] = [
    # AMD Radeon RX xxxx [XTX|XT|GRE|M|S] or Radeon 780M/890M
    (
        re.compile(r"\b(?:AMD\s+)?(?:Radeon\s+)?(RX\s+\d{3,4}(?:\s*(?:XTX|XT|GRE|M|S))?)\b", re.I),
        lambda m: "AMD " + re.sub(r"\s+", " ", m.group(1).strip()).upper(),
    ),
    (
        re.compile(r"\bRadeon\s+(\d{3,4}[MS])\b", re.I),
        lambda m: f"AMD Radeon {m.group(1).upper()}",
    ),
    (
        re.compile(r"\bInstinct\s+(MI[23]\d0[A-Z]?)\b|\b(MI[23]\d0X)\b", re.I),
        lambda m: f"AMD {(m.group(1) or m.group(2)).upper()}",
    ),
    # Intel Arc (140T, 140V, B580, B570, A770, A750, etc.)
    (
        re.compile(r"\b(?:Intel\s+)?Arc\s+([AB]?\d{3}[A-Z]?)\b", re.I),
        lambda m: f"Intel Arc {m.group(1).upper()}",
    ),
    # NVIDIA GeForce / Workstation RTX (5090, 5080 Laptop, 5060 Ti, 5060, 4090, A4500, Quadro RTX 4000, etc.)
    (
        re.compile(r"\bQuadro\s+RTX\s+(\d{4})\b", re.I),
        lambda m: f"Quadro RTX {m.group(1)}",
    ),
    (
        re.compile(r"\bRTX\s+(A\d{4})\b", re.I),
        lambda m: f"RTX {m.group(1).upper()}",
    ),
    (
        re.compile(r"\bRTX\s+([23456]0\d0)(?:\s+(Ti\s+Super|Ti|Super|Laptop))?\b", re.I),
        lambda m: "RTX " + m.group(1) + (" " + " ".join(w.capitalize() if w.lower() != "ti" else "Ti" for w in m.group(2).split()) if m.group(2) else ""),
    ),
    # NVIDIA Datacenter GPUs (B300, B200, H200, H100, A100, L40S)
    (
        re.compile(r"\b(?:NVIDIA\s+)?(B[23]00|H[12]00|A100|L40S?)\b"),
        lambda m: f"NVIDIA {m.group(1)}",
    ),
    # Apple Silicon M1..M6 [Pro|Max|Ultra] (avoid false positives like "M4 MTP" or "M1==4")
    (
        re.compile(r"\b(?:Apple\s+)?(M[1-6])\s+(Pro|Max|Ultra)\b", re.I),
        lambda m: f"Apple {m.group(1).upper()} {m.group(2).capitalize()}",
    ),
    (
        re.compile(r"\b(?:Apple|MacBook(?:\s+(?:Air|Pro))?|Mac\s+(?:Mini|Studio|Pro)|iMac)\s+(M[1-6])\b", re.I),
        lambda m: f"Apple {m.group(1).upper()}",
    ),
    # Mobile Android devices (Galaxy S24/S25 Ultra, Pixel 9 Pro, OnePlus 13, Adreno / Mali)
    (
        re.compile(r"\b(Galaxy\s+S\d{2}(?:\s+(?:Ultra|Plus|\+))?)\b", re.I),
        lambda m: " ".join(w.capitalize() if not w.lower().startswith("s") else w.upper() for w in m.group(1).split()),
    ),
    (
        re.compile(r"\b(Pixel\s+\d+(?:\s+(?:Pro(?:\s+XL)?|a))?)\b", re.I),
        lambda m: "Google " + re.sub(r"\s+", " ", m.group(1).strip()),
    ),
    (
        re.compile(r"\b(OnePlus\s+\d+[A-Z]?)\b", re.I),
        lambda m: m.group(1),
    ),
    (
        re.compile(r"\b(Adreno\s+\d{3}|Mali-G\d{2,3})\b", re.I),
        lambda m: re.sub(r"\s+", " ", m.group(1).strip()),
    ),
]

# Issue title/label patterns that qualify as a substantive community contribution
# (hardware reports, test runs, RFCs, security/protocol audits, roadmap planning)
QUALIFYING_ISSUE_RE = re.compile(
    r"(\b(V[1-9]|A[1-9]|T[1-9]|M[1-9]|N[1-9]|X[1-9]|D[1-9]):|"
    r"\b(verification\s+report|vulkan\s+checks|benchmark|soak\s+test|app\s+reports|"
    r"RFC|plan\s+for|audit|placeholder\s+values|runs\s+at|runs\s+pinned|native\s+windows|"
    r"galaxy\s+s\d+|pixel\s+\d+|oneplus\s+\d+|adreno|mali-g\d+|"
    r"rtx\s+|radeon|rx\s+\d+|arc\s+[ab]?\d+|quadro|dgx\s+spark|gb[123]00|b[23]00|h[12]00|a100|"
    r"m[1-6]\s+(pro|max|ultra)|(?:apple|macbook(?:\s+(?:air|pro))?|mac\s+(?:mini|studio|pro)|imac)\s+m[1-6]|"
    r"smoke\s+test|server\s+test|inspect\s+refuses|different\s+answer|reuse\s+the\s+full\s+prompt|investigate|reproducible)\b)",
    re.I,
)
QUALIFYING_ISSUE_LABELS = {
    "hardware-report",
    "verified",
    "security",
    "audit",
    "benchmark",
    "rfc",
    "contrib",
}


def gh_api_paginated(endpoint: str, token: str | None) -> list[dict[str, Any]]:
    """Fetch all pages from a GitHub REST API collection endpoint."""
    results: list[dict[str, Any]] = []
    sep = "&" if "?" in endpoint else "?"
    url = f"https://api.github.com/{endpoint.lstrip('/')}{sep}per_page=100"

    # Prefer direct HTTPS when GITHUB_TOKEN/GH_TOKEN is provided; otherwise try `gh api`
    if not token:
        try:
            proc = subprocess.run(
                ["gh", "api", "--paginate", f"{endpoint.lstrip('/')}{sep}per_page=100"],
                check=True,
                capture_output=True,
                text=True,
            )
            # `gh api --paginate` concatenates JSON arrays; merge cleanly
            decoder = json.JSONDecoder()
            raw = proc.stdout.strip()
            idx = 0
            while idx < len(raw):
                while idx < len(raw) and raw[idx].isspace():
                    idx += 1
                if idx >= len(raw):
                    break
                obj, next_idx = decoder.raw_decode(raw, idx)
                if isinstance(obj, list):
                    results.extend(obj)
                else:
                    results.append(obj)
                idx = next_idx
            return results
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass

    while url:
        req = urllib.request.Request(url)
        req.add_header("Accept", "application/vnd.github+json")
        req.add_header("User-Agent", "bloodengine-contributors-generator")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, list):
                results.extend(data)
            else:
                results.append(data)
            link = resp.headers.get("Link", "")
            next_url = None
            for part in link.split(","):
                m = re.search(r'<([^>]+)>;\s*rel="next"', part)
                if m:
                    next_url = m.group(1)
                    break
            url = next_url or ""
    return results


def parse_iso(ts: str | None) -> dt.datetime:
    if not ts:
        return dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
    return dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))


def assign_release(
    item_ts: dt.datetime,
    releases_asc: list[dict[str, Any]],
    current_tag: str | None = None,
) -> str:
    """Assign an item timestamp to the earliest release published at or after it."""
    for rel in releases_asc:
        rel_ts = parse_iso(rel.get("published_at") or rel.get("created_at"))
        if item_ts <= rel_ts:
            return str(rel["tag_name"])
    return current_tag or "next"


def _add_chip_dedup(chips: list[str], chip_name: str) -> list[str]:
    if not chip_name or chip_name in chips:
        return chips
    if any(chip_name.lower() in existing.lower() for existing in chips):
        return chips
    chips = [existing for existing in chips if existing.lower() not in chip_name.lower()]
    chips.append(chip_name)
    return chips


def classify_text_and_labels(text: str, labels: list[str]) -> tuple[list[str], list[str]]:
    cats: set[str] = set()
    chips: list[str] = []
    for lb in labels:
        mapped = LABEL_MAP.get(lb.lower().strip())
        if mapped:
            cats.add(mapped)
    for cat_id, pat in KEYWORD_RULES:
        if pat.search(text):
            cats.add(cat_id)
    for pat, chip_name in CHIP_PATTERNS:
        if pat.search(text):
            chips = _add_chip_dedup(chips, chip_name)
    for pat, fmt in DYNAMIC_CHIP_EXTRACTORS:
        for m in pat.finditer(text):
            chips = _add_chip_dedup(chips, fmt(m))
    # If AMD/Intel/Android/Older NVIDIA Vulkan check matched, ensure vulkan is present when mentioned
    if "amd" in cats and "vulkan" not in cats and re.search(r"\b(v[3-9]|rx\s|bc-?250)\b", text, re.I):
        cats.add("vulkan")
    ordered = sorted(cats, key=lambda c: CATEGORY_ORDER.get(c, 999))
    return ordered, chips


def auto_summarize(items: list[dict[str, Any]], categories: list[str], chips: list[str]) -> str:
    parts: list[str] = []
    if chips:
        parts.append(", ".join(chips[:3]))
    pr_titles = [it["title"] for it in items if it["kind"] == "pr"]
    iss_titles = [it["title"] for it in items if it["kind"] == "issue"]
    if pr_titles:
        clean = re.sub(r"^[a-zA-Z0-9_+()/-]+:\s*", "", pr_titles[0]).strip()
        if len(pr_titles) == 1:
            parts.append(clean)
        else:
            area_names = [CATEGORY_LABEL[c] for c in categories if c in CATEGORY_LABEL][:3]
            parts.append(f"{len(pr_titles)} merged PRs across {', '.join(area_names or ['core'])}")
    elif iss_titles:
        clean = re.sub(r"^[A-Z]\d+\s*[:/]\s*", "", iss_titles[0]).strip()
        parts.append(clean)
    summary = " — ".join(parts) if len(parts) == 2 and parts[0].lower() not in parts[1].lower() else (parts[-1] if parts else "Community contribution")
    return summary[:180]


def load_overrides(path: Path | None) -> dict[str, Any]:
    if not path or not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _detect_image_ext(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    return None


def _monogram_svg(login: str) -> str:
    chars = re.sub(r"[^A-Za-z0-9]", "", login).upper()[:2] or "BE"
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96" width="96" height="96">'
        '<rect width="96" height="96" rx="10" fill="#141624"/>'
        '<rect x="2" y="2" width="92" height="92" rx="8" fill="none" stroke="#ff1e42" stroke-opacity="0.55" stroke-width="2"/>'
        f'<text x="48" y="58" text-anchor="middle" fill="#f4f5fa" font-family="monospace" font-size="34" font-weight="700">{chars}</text>'
        "</svg>\n"
    )


def cache_contributor_avatars(
    data: dict[str, Any],
    avatars_dir: Path,
    *,
    offline: bool = False,
    refresh: bool = False,
) -> None:
    """Download 96px avatars locally so strict `img-src 'self' data:;` CSP serves them cleanly."""
    avatars_dir.mkdir(parents=True, exist_ok=True)
    for c in data.get("contributors", []):
        login = c["login"]
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", login.lower())
        existing = None
        if not refresh:
            for ext in (".png", ".jpg", ".webp", ".gif"):
                cand = avatars_dir / f"{safe}{ext}"
                if cand.is_file() and cand.stat().st_size > 64:
                    existing = cand
                    break
        if existing is not None:
            c["avatar_url"] = f"/assets/avatars/{existing.name}"
            continue

        downloaded = False
        raw_url = str(c.get("avatar_url") or "")
        if not offline and raw_url.startswith(("http://", "https://")):
            sep = "&" if "?" in raw_url else "?"
            fetch_url = raw_url if "s=" in raw_url or "size=" in raw_url else f"{raw_url}{sep}s=96"
            try:
                req = urllib.request.Request(fetch_url, headers={"User-Agent": "bloodengine-contributors-generator"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    blob = resp.read()
                ext = _detect_image_ext(blob)
                if ext and len(blob) <= 512 * 1024:
                    out_file = avatars_dir / f"{safe}{ext}"
                    out_file.write_bytes(blob)
                    c["avatar_url"] = f"/assets/avatars/{out_file.name}"
                    downloaded = True
            except Exception:
                downloaded = False

        if not downloaded:
            svg_file = avatars_dir / f"{safe}.svg"
            svg_file.write_text(_monogram_svg(login), encoding="utf-8")
            c["avatar_url"] = f"/assets/avatars/{svg_file.name}"


def build_contributors_data(
    repo: str,
    releases: list[dict[str, Any]],
    prs: list[dict[str, Any]],
    issues: list[dict[str, Any]],
    overrides: dict[str, Any],
    current_tag: str | None = None,
    repo_contributors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    excluded = {x.lower() for x in DEFAULT_EXCLUDED}
    excluded.update(x.lower() for x in overrides.get("exclude_logins", []))
    aliases = {k.lower(): v.lower() for k, v in overrides.get("aliases", {}).items()}
    contrib_overrides = {k.lower(): v for k, v in overrides.get("contributors", {}).items()}

    # Sort published non-draft releases chronologically
    pub_releases = [
        r for r in releases
        if not r.get("draft") and r.get("tag_name")
    ]
    pub_releases.sort(key=lambda r: parse_iso(r.get("published_at") or r.get("created_at")))

    release_list: list[dict[str, Any]] = []
    for r in pub_releases:
        release_list.append({
            "tag": r["tag_name"],
            "name": r.get("name") or r["tag_name"],
            "published_at": (r.get("published_at") or r.get("created_at") or "")[:10],
            "url": r.get("html_url") or f"https://github.com/{repo}/releases/tag/{r['tag_name']}",
            "prerelease": bool(r.get("prerelease")),
        })

    # If --current-tag is passed during a tag workflow before the release object is indexed
    if current_tag and all(r["tag"] != current_tag for r in release_list):
        now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        release_list.append({
            "tag": current_tag,
            "name": f"BloodEngine {current_tag}",
            "published_at": now_iso,
            "url": f"https://github.com/{repo}/releases/tag/{current_tag}",
            "prerelease": "-" in current_tag,
        })
        pub_releases.append({
            "tag_name": current_tag,
            "published_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        })

    people: dict[str, dict[str, Any]] = {}

    def ensure_person(user: dict[str, Any]) -> dict[str, Any] | None:
        raw_login = (user or {}).get("login") or ""
        if not raw_login:
            return None
        key = aliases.get(raw_login.lower(), raw_login.lower())
        if key in excluded or key.endswith("[bot]"):
            return None
        if key not in people:
            ov = contrib_overrides.get(key, {})
            people[key] = {
                "login": raw_login,
                "name": ov.get("display_name") or user.get("name") or raw_login,
                "avatar_url": user.get("avatar_url") or f"https://github.com/{raw_login}.png?size=96",
                "profile_url": user.get("html_url") or f"https://github.com/{raw_login}",
                "pr_count": 0,
                "open_pr_count": 0,
                "report_count": 0,
                "categories_set": set(ov.get("extra_categories", [])),
                "chips_list": list(ov.get("extra_chips", [])),
                "releases_set": set(),
                "items": [],
                "latest_ts": dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc),
            }
        return people[key]

    # 1. Process Pull Requests
    for pr in prs:
        person = ensure_person(pr.get("user") or pr.get("author") or {})
        if not person:
            continue
        state = (pr.get("state") or "").lower()
        merged_at = pr.get("merged_at") or pr.get("mergedAt")
        if merged_at:
            ts = parse_iso(merged_at)
            rel_tag = assign_release(ts, pub_releases, current_tag=current_tag)
            title = pr.get("title") or ""
            labels = [lb["name"] if isinstance(lb, dict) else str(lb) for lb in (pr.get("labels") or [])]
            cats, chips = classify_text_and_labels(title, labels)
            person["pr_count"] += 1
            person["categories_set"].update(cats)
            for ch in chips:
                if ch not in person["chips_list"]:
                    person["chips_list"].append(ch)
            person["releases_set"].add(rel_tag)
            if ts > person["latest_ts"]:
                person["latest_ts"] = ts
            person["items"].append({
                "kind": "pr",
                "number": pr["number"],
                "title": title,
                "url": pr.get("html_url") or f"https://github.com/{repo}/pull/{pr['number']}",
                "release": rel_tag,
                "categories": cats,
                "date": ts.strftime("%Y-%m-%d"),
            })
        elif state == "open":
            person["open_pr_count"] += 1

    # 2. Process Issues (GitHub /issues endpoint returns PRs too; filter them out via pull_request key)
    for iss in issues:
        if "pull_request" in iss:
            continue
        person = ensure_person(iss.get("user") or iss.get("author") or {})
        if not person:
            continue
        title = iss.get("title") or ""
        labels = [lb["name"] if isinstance(lb, dict) else str(lb) for lb in (iss.get("labels") or [])]
        label_lowers = {lb.lower() for lb in labels}
        is_qualifying = bool(
            (label_lowers & QUALIFYING_ISSUE_LABELS)
            or any(lb.startswith(("hw:", "area:", "contrib:")) for lb in label_lowers)
            or QUALIFYING_ISSUE_RE.search(title)
            or person["login"].lower() in contrib_overrides
        )
        if not is_qualifying:
            continue

        ts = parse_iso(iss.get("created_at") or iss.get("createdAt"))
        rel_tag = assign_release(ts, pub_releases, current_tag=current_tag)
        cats, chips = classify_text_and_labels(title, labels)
        person["report_count"] += 1
        person["categories_set"].update(cats)
        for ch in chips:
            if ch not in person["chips_list"]:
                person["chips_list"].append(ch)
        person["releases_set"].add(rel_tag)
        if ts > person["latest_ts"]:
            person["latest_ts"] = ts
        person["items"].append({
            "kind": "issue",
            "number": iss["number"],
            "title": title,
            "url": iss.get("html_url") or f"https://github.com/{repo}/issues/{iss['number']}",
            "release": rel_tag,
            "categories": cats,
            "date": ts.strftime("%Y-%m-%d"),
        })

    # 3. Direct-commit safety net (captures non-PR direct committers while keeping co-owners/bots excluded)
    latest_tag = current_tag or (release_list[-1]["tag"] if release_list else "next")
    for rc in repo_contributors or []:
        if (rc.get("type") or "").lower() == "bot":
            continue
        person = ensure_person(rc)
        if not person:
            continue
        if person["pr_count"] == 0 and person["report_count"] == 0 and int(rc.get("contributions") or 0) > 0:
            n_commits = int(rc["contributions"])
            person["pr_count"] += 1
            person["releases_set"].add(latest_tag)
            person["items"].append({
                "kind": "pr",
                "number": 0,
                "title": f"{n_commits} direct commit{'s' if n_commits != 1 else ''} in repository history",
                "url": f"https://github.com/{repo}/commits?author={person['login']}",
                "release": latest_tag,
                "categories": sorted(person["categories_set"]) or ["benchmarks-qa"],
                "date": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d"),
            })

    # Order releases chronologically for release-span computation
    rel_order = {r["tag"]: i for i, r in enumerate(release_list)}
    rel_order["next"] = len(release_list) + 1

    contributors_out: list[dict[str, Any]] = []
    category_counts: dict[str, int] = defaultdict(int)
    release_counts: dict[str, int] = defaultdict(int)

    for key, p in people.items():
        total = p["pr_count"] + p["report_count"]
        if total == 0:
            # Skip people who only have unmerged/wip PRs with no merged PR or report yet
            continue
        ov = contrib_overrides.get(key, {})
        cats = sorted(p["categories_set"], key=lambda c: CATEGORY_ORDER.get(c, 999))
        if not cats:
            cats = ["benchmarks-qa"]
        rels = sorted(p["releases_set"], key=lambda t: rel_order.get(t, 999))
        items_sorted = sorted(p["items"], key=lambda it: (it["date"], it["number"]), reverse=True)
        summary = ov.get("summary") or auto_summarize(items_sorted, cats, p["chips_list"])

        for c in cats:
            category_counts[c] += 1
        for t in rels:
            release_counts[t] += 1

        contributors_out.append({
            "login": p["login"],
            "name": p["name"],
            "avatar_url": p["avatar_url"],
            "profile_url": p["profile_url"],
            "pr_count": p["pr_count"],
            "open_pr_count": p["open_pr_count"],
            "report_count": p["report_count"],
            "total_contributions": total,
            "releases": rels,
            "release_count": len(rels),
            "first_release": rels[0],
            "latest_release": rels[-1],
            "latest_date": p["latest_ts"].strftime("%Y-%m-%d"),
            "categories": cats,
            "hardware_chips": p["chips_list"],
            "summary": summary,
            "items": items_sorted,
        })

    # Default sort: merged PR weight + total contributions + recency + login
    contributors_out.sort(
        key=lambda c: (-c["total_contributions"], -c["pr_count"], c["login"].lower())
    )

    has_next = any("next" in c["releases"] for c in contributors_out)
    releases_meta = list(reversed(release_list))
    if has_next:
        releases_meta.insert(0, {
            "tag": "next",
            "name": "Upcoming (in main)",
            "published_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d"),
            "url": f"https://github.com/{repo}/commits/main",
            "prerelease": True,
        })
    for r in releases_meta:
        r["contributor_count"] = release_counts.get(r["tag"], 0)

    categories_out = [
        {
            "id": m["id"],
            "group": m["group"],
            "label": m["label"],
            "count": category_counts.get(m["id"], 0),
        }
        for m in CATEGORY_META
        if category_counts.get(m["id"], 0) > 0
    ]

    return {
        "schema_version": 1,
        "repository": repo,
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "latest_release": release_list[-1]["tag"] if release_list else "unreleased",
        "excluded_coowners": ["jjang-ai", "Blackwellboy"],
        "stats": {
            "contributor_count": len(contributors_out),
            "total_merged_prs": sum(c["pr_count"] for c in contributors_out),
            "total_reports": sum(c["report_count"] for c in contributors_out),
            "release_count": len(release_list),
            "hardware_category_count": sum(1 for c in categories_out if c["group"] == "hardware"),
        },
        "categories": categories_out,
        "releases": releases_meta,
        "contributors": contributors_out,
    }


def render_markdown(data: dict[str, Any]) -> str:
    lines = [
        "# BloodEngine Community Contributors",
        "",
        "Automatically updated on every tagged GitHub release. Co-owners **Jinho \"Eric\" Jang (`@jjang-ai`)** and **Blackwellboy (`@Blackwellboy`)** are credited in `README.md` and excluded here so community attributions stay front and center.",
        "",
        f"- **Community contributors:** {data['stats']['contributor_count']}",
        f"- **Merged community PRs:** {data['stats']['total_merged_prs']}",
        f"- **Hardware verification & audit reports:** {data['stats']['total_reports']}",
        f"- **Latest release:** `{data['latest_release']}`",
        "- **Interactive filterable view:** [https://bloodengine.ai/contributors/](https://bloodengine.ai/contributors/)",
        "",
        "| Contributor | Contributions | Areas & Hardware | Highlights |",
        "|---|---:|---|---|",
    ]
    for c in data["contributors"]:
        who = f"[**@{c['login']}**]({c['profile_url']})"
        if c["name"] and c["name"].lower() != c["login"].lower():
            who = f"{c['name']} ({who})"
        bits = []
        if c["pr_count"]:
            bits.append(f"{c['pr_count']} PR{'s' if c['pr_count'] != 1 else ''}")
        if c["report_count"]:
            bits.append(f"{c['report_count']} report{'s' if c['report_count'] != 1 else ''}")
        count_txt = ", ".join(bits)
        tags = ", ".join(f"`{CATEGORY_LABEL.get(cat, cat)}`" for cat in c["categories"][:5])
        summary = c["summary"].replace("|", "\\|")
        lines.append(f"| {who} | {count_txt} | {tags} | {summary} |")
    lines.extend([
        "",
        "---",
        "",
        "Want to test BloodEngine on your GPU or claim a task? See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`docs/ROADMAP.md`](docs/ROADMAP.md), or run `python3 scripts/contribute.py`.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate deduplicated, release-tagged contributors attribution data.")
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", DEFAULT_REPO))
    ap.add_argument("--overrides", type=Path, default=Path(".github/contributors-overrides.json"))
    ap.add_argument("--json-out", type=Path, default=Path("website/data/contributors.json"))
    ap.add_argument("--markdown-out", type=Path, default=Path("CONTRIBUTORS.md"))
    ap.add_argument("--current-tag", default=os.environ.get("RELEASE_TAG", ""))
    ap.add_argument("--avatars-dir", type=Path, default=Path("website/static/assets/avatars"), help="Local directory to cache 96px avatars for strict CSP")
    ap.add_argument("--no-cache-avatars", action="store_true", help="Keep remote GitHub avatar URLs instead of caching locally")
    ap.add_argument("--refresh-avatars", action="store_true", help="Re-download existing local avatars")
    ap.add_argument("--offline-dir", type=Path, default=None, help="Directory with releases.json, prs.json, issues.json for offline testing")
    args = ap.parse_args()

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    repo_contributors: list[dict[str, Any]] = []
    if args.offline_dir:
        releases = json.loads((args.offline_dir / "releases.json").read_text(encoding="utf-8"))
        prs = json.loads((args.offline_dir / "prs.json").read_text(encoding="utf-8"))
        issues = json.loads((args.offline_dir / "issues.json").read_text(encoding="utf-8"))
        rc_path = args.offline_dir / "contributors.json"
        if rc_path.is_file():
            repo_contributors = json.loads(rc_path.read_text(encoding="utf-8"))
    else:
        releases = gh_api_paginated(f"repos/{args.repo}/releases", token)
        prs = gh_api_paginated(f"repos/{args.repo}/pulls?state=all", token)
        issues = gh_api_paginated(f"repos/{args.repo}/issues?state=all", token)
        try:
            repo_contributors = gh_api_paginated(f"repos/{args.repo}/contributors", token)
        except Exception:
            repo_contributors = []

    overrides = load_overrides(args.overrides)
    data = build_contributors_data(
        repo=args.repo,
        releases=releases,
        prs=prs,
        issues=issues,
        overrides=overrides,
        current_tag=args.current_tag.strip() or None,
        repo_contributors=repo_contributors,
    )

    if not args.no_cache_avatars and args.avatars_dir:
        cache_contributor_avatars(
            data,
            args.avatars_dir,
            offline=bool(args.offline_dir),
            refresh=args.refresh_avatars,
        )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.json_out} ({data['stats']['contributor_count']} contributors, {data['stats']['total_merged_prs']} PRs, {data['stats']['total_reports']} reports)")

    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(render_markdown(data), encoding="utf-8")
        print(f"Wrote {args.markdown_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
