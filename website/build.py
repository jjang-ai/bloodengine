#!/usr/bin/env python3
"""
website/build.py — Zero-dependency 5-locale static site generator for BloodEngine.

Builds:
  - 5 locales (en, zh, kr, jp, ru) x 4 routes (/, /install/, /contributors/, /contribute/)
  - Raw machine/agent surfaces: /install.md, /contribute.md, /install.sh, /install.ps1
  - Live data: /data/contributors.json
  - Discovery & SEO: /sitemap.xml, /robots.txt, /llms.txt, /llms-full.txt

Usage:
  python3 website/build.py --out dist-site --check
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

LOCALES = ["en", "zh", "kr", "jp", "ru"]
ROUTES = ["", "install", "contributors", "contribute"]
ASSET_VER = "16"  # Dynamically stamped per release + styles/app content hash in main()
BASE_URL = "https://bloodengine.ai"

LOGO_SVG = """<svg class="brand-mark" viewBox="0 0 64 64" fill="none" aria-hidden="true">
  <rect x="2" y="2" width="60" height="60" rx="10" fill="#0d0e15" stroke="#ff1e42" stroke-opacity="0.48" stroke-width="2"/>
  <path d="M32 9 L52 20.5 V43.5 L32 55 L12 43.5 V20.5 Z" stroke="#ff1e42" stroke-opacity="0.42" stroke-width="1.6" fill="rgba(255,30,66,0.08)"/>
  <path d="M32 16 C32 16 44 28.5 44 37 C44 43.8 38.6 48.5 32 48.5 C25.4 48.5 20 43.8 20 37 C20 28.5 32 16 32 16 Z" fill="#ff1e42"/>
  <path d="M32 25 L38 36 L32 42 L26 36 Z" fill="#050508"/>
  <circle cx="32" cy="35.5" r="2.2" fill="#fda4af"/>
</svg>"""

GH_ICON = """<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.39 7.86 10.91.58.11.79-.25.79-.56 0-.28-.01-1.02-.02-2-3.2.69-3.87-1.54-3.87-1.54-.52-1.33-1.28-1.69-1.28-1.69-1.05-.71.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.71 1.26 3.37.96.1-.75.4-1.26.73-1.55-2.55-.29-5.24-1.28-5.24-5.69 0-1.26.45-2.28 1.19-3.09-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.18 1.18a11.08 11.08 0 0 1 5.79 0c2.21-1.49 3.18-1.18 3.18-1.18.63 1.59.23 2.76.11 3.05.74.81 1.19 1.83 1.19 3.09 0 4.42-2.69 5.39-5.25 5.68.41.36.78 1.06.78 2.13 0 1.54-.01 2.78-.01 3.16 0 .31.21.68.8.56A11.51 11.51 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5Z"/></svg>"""


def route_url(prefix: str, route: str) -> str:
    if not route:
        return f"{prefix}/" if prefix else "/"
    return f"{prefix}/{route}/"


def e(val: str) -> str:
    return html.escape(str(val), quote=True)


def copy_button(t: dict[str, str], *, target_id: str | None = None, text: str | None = None) -> str:
    attr = f'data-copy-target="{e(target_id)}"' if target_id else f'data-copy-text="{e(text or "")}"'
    return (
        f'<button class="copy-btn" type="button" {attr}>'
        f'<span class="lbl-idle">{e(t["picker_copy"])}</span>'
        f'<span class="lbl-done">{e(t["picker_copied"])}</span>'
        f"</button>"
    )


def render_head(
    lang_code: str,
    t: dict[str, str],
    i18n_all: dict[str, dict[str, str]],
    route: str,
    page_title: str,
    page_desc: str,
    latest_release: str,
) -> str:
    canon = f"{BASE_URL}{route_url(t['prefix'], route)}"
    alt_links = []
    for lc in LOCALES:
        lt = i18n_all[lc]
        href = f"{BASE_URL}{route_url(lt['prefix'], route)}"
        alt_links.append(f'  <link rel="alternate" hreflang="{lt["hreflang"]}" href="{href}">')
        if lc == "zh":
            alt_links.append(f'  <link rel="alternate" hreflang="zh" href="{href}">')
    alt_links.append(f'  <link rel="alternate" hreflang="x-default" href="{BASE_URL}{route_url("", route)}">')

    json_ld = {
        "@context": "https://schema.org",
        "@graph": [
            {
                "@type": "WebSite",
                "@id": f"{BASE_URL}/#website",
                "url": f"{BASE_URL}/",
                "name": "BloodEngine",
                "inLanguage": t["lang_attr"],
                "availableLanguage": ["en", "zh-Hans", "ko", "ja", "ru"],
            },
            {
                "@type": "SoftwareApplication",
                "@id": f"{BASE_URL}/#software",
                "name": "BloodEngine",
                "applicationCategory": "DeveloperApplication",
                "softwareVersion": latest_release,
                "operatingSystem": "macOS (Apple Silicon M1-M5), Linux (DGX Spark GB10, Blackwell, Vulkan), Windows 11 (Vulkan / WSL2), Android (Termux Vulkan)",
                "license": "https://github.com/jjang-ai/bloodengine/blob/main/LICENSE",
                "codeRepository": "https://github.com/jjang-ai/bloodengine",
                "programmingLanguage": ["Blood", "Metal Shading Language", "CUDA", "GLSL", "C11"],
                "url": f"{BASE_URL}/",
                "author": [
                    {"@type": "Person", "name": "Eric Jang", "url": "https://github.com/jjang-ai"},
                    {"@type": "Person", "name": "Blackwellboy", "url": "https://github.com/Blackwellboy"},
                ],
                "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
            },
        ],
    }

    return f"""<!DOCTYPE html>
<html lang="{t['lang_attr']}" data-lang="{lang_code}" data-theme="crimson">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{e(page_title)}</title>
  <meta name="description" content="{e(page_desc)}">
  <meta name="author" content="Eric Jang, Blackwellboy">
  <meta name="robots" content="index, follow, max-image-preview:large">
  <meta name="theme-color" content="#050508">
  <meta name="color-scheme" content="dark">

  <link rel="canonical" href="{canon}">
{chr(10).join(alt_links)}
  <link rel="alternate" type="text/plain" title="BloodEngine LLM Summary" href="{BASE_URL}/llms.txt">
  <link rel="alternate" type="text/markdown" title="BloodEngine Agent Install Guide" href="{BASE_URL}/install.md">
  <link rel="icon" type="image/svg+xml" href="/favicon.svg?v={ASSET_VER}">
  <link rel="icon" type="image/png" sizes="32x32" href="/assets/favicon-32.png?v={ASSET_VER}">
  <link rel="icon" type="image/png" sizes="192x192" href="/assets/favicon-192.png?v={ASSET_VER}">
  <link rel="shortcut icon" href="/favicon.ico?v={ASSET_VER}">
  <link rel="apple-touch-icon" sizes="180x180" href="/assets/apple-touch-icon.png?v={ASSET_VER}">
  <link rel="manifest" href="/site.webmanifest?v={ASSET_VER}">

  <meta property="og:type" content="website">
  <meta property="og:site_name" content="BloodEngine">
  <meta property="og:locale" content="{t['og_locale']}">
  <meta property="og:url" content="{canon}">
  <meta property="og:title" content="{e(page_title)}">
  <meta property="og:description" content="{e(page_desc)}">
  <meta property="og:image" content="{BASE_URL}/assets/og-image.png?v={ASSET_VER}">
  <meta name="twitter:card" content="summary_large_image">
  <meta name="twitter:site" content="@dealignai">
  <meta name="twitter:title" content="{e(page_title)}">
  <meta name="twitter:description" content="{e(page_desc)}">
  <meta name="twitter:image" content="{BASE_URL}/assets/og-image.png?v={ASSET_VER}">

  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@600;700&family=IBM+Plex+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap">
  <link rel="stylesheet" href="/styles.css?v={ASSET_VER}">

  <script type="application/ld+json">{json.dumps(json_ld, ensure_ascii=False)}</script>
</head>"""


def render_nav(lang_code: str, t: dict[str, str], i18n_all: dict[str, dict[str, str]], route: str, latest_release: str) -> str:
    p = t["prefix"]
    home = route_url(p, "")
    lang_links = []
    drawer_langs = []
    for lc in LOCALES:
        lt = i18n_all[lc]
        href = route_url(lt["prefix"], route)
        cls = "active" if lc == lang_code else ""
        cur = ' aria-current="page"' if lc == lang_code else ""
        lang_links.append(f'<a class="lang-link {cls}" href="{href}" hreflang="{lt["hreflang"]}" lang="{lt["lang_attr"]}"{cur}>{lc.upper()}</a>')
        drawer_langs.append(f'<a class="{cls}" href="{href}" hreflang="{lt["hreflang"]}" lang="{lt["lang_attr"]}"{cur}>{lc.upper()}</a>')

    def nav_a(href: str, label: str, active: bool = False, extra: str = "") -> str:
        c = " ".join(x for x in [extra, "active" if active else ""] if x)
        return f'<a href="{href}"' + (f' class="{c}"' if c else "") + f">{e(label)}</a>"

    return f"""<body>
  <div class="scroll-laser" id="scroll-laser" aria-hidden="true"></div>
  <a class="skip-link" href="#main">{e(t["skip_content"])}</a>

  <header class="site-nav">
    <div class="wrap nav-inner">
      <a class="brand" href="{home}" aria-label="BloodEngine Home">
        {LOGO_SVG}
        <span class="brand-word">BLOOD<span>ENGINE</span></span>
        <span class="brand-ver">{e(latest_release)}</span>
      </a>

      <nav class="nav-links" aria-label="Primary">
        {nav_a(f"{home}#engines", t["nav_engines"])}
        {nav_a(f"{home}#benchmarks", t["nav_benchmarks"])}
        {nav_a(route_url(p, "install"), t["nav_install"], active=(route == "install"), extra="nav-cta-link")}
        {nav_a(route_url(p, "contributors"), t["nav_contributors"], active=(route == "contributors"))}
        {nav_a(route_url(p, "contribute"), t["nav_contribute"], active=(route == "contribute"))}
      </nav>

      <div class="nav-actions">
        <nav class="lang-pill" aria-label="Language">{"".join(lang_links)}</nav>
        <a class="nav-gh" href="https://github.com/jjang-ai/bloodengine" target="_blank" rel="noopener noreferrer" aria-label="GitHub Repository">
          {GH_ICON}
          <span class="nav-gh-label">GitHub</span>
        </a>
        <button class="mobile-menu-btn" id="mobile-menu-btn" type="button" aria-label="Menu" aria-expanded="false" aria-controls="mobile-drawer">
          <svg class="menu-ic-open" width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M3 6h18M3 12h18M3 18h18"/></svg>
          <svg class="menu-ic-close" width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M5 5l14 14M19 5L5 19"/></svg>
        </button>
      </div>
    </div>
  </header>

  <div class="mobile-drawer" id="mobile-drawer" aria-hidden="true">
    <div class="drawer-langs">{"".join(drawer_langs)}</div>
    <a class="drawer-link" href="{home}#picker">{e(t["nav_picker"])}</a>
    <a class="drawer-link" href="{home}#engines">{e(t["nav_engines"])}</a>
    <a class="drawer-link" href="{home}#benchmarks">{e(t["nav_benchmarks"])}</a>
    <a class="drawer-link" href="{home}#lab">{e(t["nav_lab"])}</a>
    <a class="drawer-link" href="{route_url(p, 'install')}">{e(t["nav_install"])}</a>
    <a class="drawer-link" href="{route_url(p, 'contributors')}">{e(t["nav_contributors"])}</a>
    <a class="drawer-link" href="{route_url(p, 'contribute')}">{e(t["nav_contribute"])}</a>
    <a class="btn btn-crimson" style="margin-top:auto" href="https://github.com/jjang-ai/bloodengine" target="_blank" rel="noopener noreferrer">jjang-ai/bloodengine</a>
  </div>"""


def render_footer(lang_code: str, t: dict[str, str], i18n_all: dict[str, dict[str, str]], route: str) -> str:
    p = t["prefix"]
    footer_langs = []
    for lc in LOCALES:
        lt = i18n_all[lc]
        cls = "active" if lc == lang_code else ""
        footer_langs.append(f'<a class="{cls}" href="{route_url(lt["prefix"], route)}" hreflang="{lt["hreflang"]}" lang="{lt["lang_attr"]}">{e(lt["lang_label"])}</a>')

    return f"""  <footer class="site-footer">
    <div class="wrap">
      <div class="footer-grid">
        <div>
          <a class="brand" href="{route_url(p, '')}">
            {LOGO_SVG}
            <span class="brand-word">BLOOD<span>ENGINE</span></span>
          </a>
          <p class="footer-desc">{e(t["footer_created"])} {e(t["footer_license"])}</p>
          <nav class="footer-langs" aria-label="Languages">{"".join(footer_langs)}</nav>
        </div>

        <div class="footer-col">
          <h4>{e(t["footer_col_engines"])}</h4>
          <ul>
            <li><a href="https://github.com/jjang-ai/bloodengine/blob/main/docs/METAL.md" target="_blank" rel="noopener noreferrer">Apple Silicon Metal</a></li>
            <li><a href="https://github.com/jjang-ai/bloodengine/blob/main/docs/CUDA-SPARK.md" target="_blank" rel="noopener noreferrer">NVIDIA DGX Spark</a></li>
            <li><a href="https://github.com/jjang-ai/bloodengine/blob/main/docs/CUDA-BLACKWELL.md" target="_blank" rel="noopener noreferrer">NVIDIA Blackwell</a></li>
            <li><a href="https://github.com/jjang-ai/bloodengine/blob/main/docs/VULKAN.md" target="_blank" rel="noopener noreferrer">Vulkan (AMD / Intel / NV)</a></li>
            <li><a href="https://github.com/jjang-ai/bloodengine/blob/main/docs/CLI-FLAGS.md" target="_blank" rel="noopener noreferrer">Unified CLI Contract</a></li>
          </ul>
        </div>

        <div class="footer-col">
          <h4>{e(t["footer_col_community"])}</h4>
          <ul>
            <li><a href="{route_url(p, 'install')}">{e(t["nav_install"])}</a></li>
            <li><a href="/install.md">/install.md (Agent Setup)</a></li>
            <li><a href="{route_url(p, 'contributors')}">{e(t["nav_contributors"])}</a></li>
            <li><a href="{route_url(p, 'contribute')}">{e(t["nav_contribute"])}</a></li>
            <li><a href="/contribute.md">/contribute.md</a></li>
          </ul>
        </div>

        <div class="footer-col">
          <h4>{e(t["footer_col_ecosystem"])}</h4>
          <ul>
            <li><a href="https://github.com/jjang-ai/bloodengine" target="_blank" rel="noopener noreferrer">GitHub</a></li>
            <li><a href="https://github.com/anomalyco/blood" target="_blank" rel="noopener noreferrer">Blood Language</a></li>
            <li><a href="https://dealign.ai" target="_blank" rel="noopener noreferrer">Dealign.ai</a></li>
            <li><a href="/llms.txt">/llms.txt</a></li>
            <li><a href="/llms-full.txt">/llms-full.txt</a></li>
          </ul>
        </div>
      </div>

      <div class="footer-bottom">
        <span>© 2027 BloodEngine (MIT License)</span>
        <div class="domains-row">
          <span>bloodengine.ai</span>
          <span>bloodengine.si</span>
          <span>bloodinference.ai</span>
          <span>bloodinference.com</span>
          <span>bloodinference.si</span>
        </div>
      </div>
    </div>
  </footer>
  <script src="/app.js?v={ASSET_VER}" defer></script>
</body>
</html>"""


def render_hardware_picker_widget(t: dict[str, str], show_subpage_links: bool = True) -> str:
    p = t["prefix"]
    agent_prompt = "Read https://bloodengine.ai/install.md and install BloodEngine for this machine, then run bloodengine discover."
    links_html = ""
    if show_subpage_links:
        links_html = f"""
            <div class="pf-actions">
              <a class="chip-btn" href="{route_url(p, 'install')}">{e(t["picker_open_install"])}</a>
              <a class="chip-btn" href="{route_url(p, 'contribute')}">{e(t["picker_open_contribute"])}</a>
            </div>"""

    return f"""        <div class="picker-shell plate reticle" id="hw-picker" data-apple-note="{e(t['ui_apple_universal'])}">
          <div class="picker-top">
            <div class="picker-detect-bar">
              <span>{e(t["picker_detected"])}:</span>
              <strong id="picker-detect-status">{e(t["picker_detecting"])}</strong>
            </div>
            <button class="chip-btn" id="picker-redetect" type="button">{e(t["picker_detect_btn"])}</button>
          </div>

          <div class="picker-chips" role="group" aria-label="Select hardware">
            <button class="hw-chip active" type="button" data-hw="apple-m5"><span class="hw-dot hw-dot--mint"></span>Apple M5</button>
            <button class="hw-chip" type="button" data-hw="apple-m1-m4"><span class="hw-dot hw-dot--mint"></span>Apple M1-M4</button>
            <button class="hw-chip" type="button" data-hw="dgx-spark"><span class="hw-dot hw-dot--cyan"></span>DGX Spark</button>
            <button class="hw-chip" type="button" data-hw="blackwell-rtx"><span class="hw-dot hw-dot--hot"></span>RTX 50 / PRO 6000</button>
            <button class="hw-chip" type="button" data-hw="blackwell-dc"><span class="hw-dot hw-dot--hot"></span>GB300 / B200 / B300</button>
            <button class="hw-chip" type="button" data-hw="amd-vulkan"><span class="hw-dot hw-dot--amb"></span>AMD Radeon</button>
            <button class="hw-chip" type="button" data-hw="intel-vulkan"><span class="hw-dot hw-dot--amb"></span>Intel Arc</button>
            <button class="hw-chip" type="button" data-hw="nvidia-vulkan"><span class="hw-dot hw-dot--amb"></span>Older NVIDIA</button>
            <button class="hw-chip" type="button" data-hw="android"><span class="hw-dot hw-dot--amb"></span>Android</button>
            <button class="hw-chip" type="button" data-hw="windows-wsl"><span class="hw-dot hw-dot--cyan"></span>Windows / WSL</button>
          </div>

          <div class="picker-body">
            <div>
              <div class="picker-cmd-head">
                <div class="picker-methods" role="tablist" aria-label="Install method">
                  <button class="chip-btn active" type="button" role="tab" data-method="script">{e(t["picker_tab_script"])}</button>
                  <button class="chip-btn" type="button" role="tab" data-method="brew">{e(t["picker_tab_brew"])}</button>
                  <button class="chip-btn" type="button" role="tab" data-method="pypi">{e(t["picker_tab_pypi"])}</button>
                  <button class="chip-btn" type="button" role="tab" data-method="npm">{e(t["picker_tab_npm"])}</button>
                  <button class="chip-btn" type="button" role="tab" data-method="source">{e(t["picker_tab_source"])}</button>
                </div>
                {copy_button(t, target_id="picker-cmd-code")}
              </div>
              <pre class="term-box picker-code"><code id="picker-cmd-code">curl -fsSL https://bloodengine.ai/install.sh | sh</code></pre>

              <div class="picker-agent-box">
                <div class="picker-agent-text">
                  <small>{e(t["picker_agent_label"])}</small>
                  <code id="picker-agent-prompt">{e(agent_prompt)}</code>
                </div>
                {copy_button(t, text=agent_prompt)}
              </div>
            </div>

            <div class="picker-facts">
              <div class="pf-row">
                <small>{e(t["picker_status_label"])}</small>
                <span id="pf-status"></span>
              </div>
              <div class="pf-row">
                <small>{e(t["picker_model_label"])}</small>
                <code id="pf-model"></code>
              </div>
              <div class="pf-row">
                <small>{e(t["picker_receipt_label"])}</small>
                <strong id="pf-receipt"></strong>
              </div>
              <div class="pf-row">
                <small>{e(t["picker_jobs_label"])}</small>
                <div class="pf-jobs" id="pf-jobs"></div>
              </div>{links_html}
            </div>
          </div>
        </div>"""


def render_bus_readings() -> str:
    # All four summaries share grid tracks, including on the first paint.
    readings = [
        ("4x DGX Spark (Switchless RoCEv2)", "5,914 pp/s / 408.8 tok/s DFlash2",
         ["TP4", "RoCEv2", "JANGH2", "NVFP4", "0-ULP", "switch"]),
        ("Apple M5 Max + M1-M4 Metal Parity", "12,606 pp/s / 0.67 ms AOT",
         ["M5-NAX", "M1-M4", "EXL3-412GB/s", "Q8-KV", "444-PASS", "jit"]),
        ("Blackwell GB300 & RTX PRO 6000 / 5090", "5,784 / 1,586 GB/s (88.5%)",
         ["GB300", "PRO-6000", "RTX-50", "OMMA.SF", "256/256", "spill"]),
        ("Vulkan 4th Engine (AMD / Intel / NV / Android)", "RX 9060 XT / Arc 140T / S23 Ultra",
         ["RX-7900XTX", "Arc-140T", "A4500", "S23-Ultra", "Q4_K_M", "llvmpipe"]),
    ]
    rows = []
    for lane, parity, tokens in readings:
        *accepted, bonus, rejected = tokens
        chips = "".join(f'<span class="htok htok--acc">{e(word)}</span>' for word in accepted)
        chips += f'<span class="htok htok--bon">+ {e(bonus)}</span>'
        chips += f'<span class="htok htok--rej">{e(rejected)}</span>'
        active = "" if rows else " active"
        rows.append(f"""                <div class="hud-reading{active}">
                  <div class="hud-stream-head"><b>{e(lane)}</b><span>{e(parity)}</span></div>
                  <div class="hud-stream-tokens">{chips}</div>
                </div>""")
    return "\n".join(rows)


def render_home_main(t: dict[str, str], contrib_data: dict[str, Any]) -> str:
    p = t["prefix"]
    c_stats = contrib_data.get("stats", {})
    top_avatars = "".join(
        f'<img src="{e(c["avatar_url"])}" alt="{e(c["login"])}" width="34" height="34" decoding="async">'
        for c in (contrib_data.get("contributors") or [])[:8]
    )
    extra_n = max(0, c_stats.get("contributor_count", 0) - 8)
    more_txt = (
        t["ui_more_contribs"].format(n=extra_n)
        if extra_n
        else t["ui_contribs_count"].format(n=c_stats.get("contributor_count", 0))
    )
    prs_n = c_stats.get("total_merged_prs", 0)
    rep_n = c_stats.get("total_reports", 0)
    pr_word = t["ui_pr_one"] if prs_n == 1 else t["ui_pr_many"]
    rep_word = t["ui_report_one"] if rep_n == 1 else t["ui_report_many"]
    more_detail = f"{more_txt} ({prs_n} {pr_word}, {rep_n} {rep_word})"

    return f"""  <main id="main">
    <!-- Hero with 60fps Tensor Wavefield Canvas & 4-Engine Bus HUD -->
    <section id="top" class="hero">
      <canvas id="hero-canvas" aria-hidden="true"></canvas>
      <div class="wrap hero-inner">
        <div class="hero-grid">
          <div>
            <div class="hero-meta-tag">{e(t["hero_badge"])}</div>
            <h1 class="hero-title">
              <span class="line-block">{e(t["hero_h1_1"])}</span>
              <span class="crimson-line">{e(t["hero_h1_2"])}</span>
              <span class="line-block">{e(t["hero_h1_3"])}</span>
            </h1>
            <p class="hero-lead">{e(t["hero_lead"])}</p>

            <div class="hero-cta-row">
              <a class="btn btn-crimson" href="#picker">{e(t["cta_install"])}</a>
              <a class="btn btn-wire" href="#benchmarks">{e(t["cta_benchmarks"])}</a>
              <a class="btn btn-wire" href="https://github.com/jjang-ai/bloodengine" target="_blank" rel="noopener noreferrer">{e(t["cta_source"])}</a>
            </div>

            <div class="hero-metrics">
              <div class="metric-cell"><small>{e(t["metric_1_k"])}</small><strong><em>{e(t["metric_1_v"])}</em></strong></div>
              <div class="metric-cell"><small>{e(t["metric_2_k"])}</small><strong><em>{e(t["metric_2_v"])}</em></strong></div>
              <div class="metric-cell"><small>{e(t["metric_3_k"])}</small><strong><em>{e(t["metric_3_v"])}</em></strong></div>
              <div class="metric-cell"><small>{e(t["metric_4_k"])}</small><strong><em>{e(t["metric_4_v"])}</em></strong></div>
            </div>
          </div>

          <div class="hero-hud plate reticle">
            <div class="hud-top">
              <div class="hud-title">{e(t["hud_title"])}</div>
              <div class="hud-tabs" role="tablist">
                <button class="hud-tab active" type="button" data-hud-tab="bus">{e(t["hud_tab_bus"])}</button>
                <button class="hud-tab" type="button" data-hud-tab="receipts">{e(t["hud_tab_receipts"])}</button>
                <button class="hud-tab" type="button" data-hud-tab="cli">{e(t["hud_tab_cli"])}</button>
              </div>
            </div>

            <div class="hud-panel active" data-hud-panel="bus">
              <svg class="hud-bus-svg" viewBox="0 0 500 226" fill="none" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Four-engine BloodEngine silicon bus">
                <rect x="14" y="8" width="472" height="42" fill="#10121c" stroke="#ff1e42" stroke-opacity="0.55" stroke-width="1.2"/>
                <text x="26" y="25" fill="#ff5573" font-family="JetBrains Mono, monospace" font-size="9.2" font-weight="700">BLOOD v0.0.30 ZERO-GC CORE (444 PASS / ~150 ns C11 ABI v2)</text>
                <text x="26" y="41" fill="#f4f5fa" font-family="Chakra Petch, sans-serif" font-size="12" font-weight="700">35+ CODECS / 5-DOOR HTTP+SSE / SPECDEC / SSD CACHE</text>

                <path d="M70 50 V94 M190 50 V94 M310 50 V94 M430 50 V94" stroke="#25293a" stroke-width="2"/>
                <path class="pulse-trace--mint" d="M70 50 V94" stroke="#10f5a0" stroke-width="2.2"/>
                <path class="pulse-trace--cyan" d="M190 50 V94" stroke="#22d3ee" stroke-width="2.2"/>
                <path class="pulse-trace" d="M310 50 V94" stroke="#ff1e42" stroke-width="2.2"/>
                <path class="pulse-trace--amb" d="M430 50 V94" stroke="#ffb020" stroke-width="2.2"/>

                <g>
                  <rect x="14" y="94" width="112" height="82" fill="#10131e" stroke="#10f5a0" stroke-width="1.1"/>
                  <text x="22" y="112" fill="#10f5a0" font-family="JetBrains Mono, monospace" font-size="8.5" font-weight="700">METAL 3+4</text>
                  <text x="22" y="131" fill="#ffffff" font-family="Chakra Petch, sans-serif" font-size="13" font-weight="700">APPLE M1-M5</text>
                  <text x="22" y="148" fill="#9ca3b5" font-family="JetBrains Mono, monospace" font-size="8.2">0.67 ms AOT</text>
                  <text x="22" y="164" fill="#10f5a0" font-family="JetBrains Mono, monospace" font-size="8.2">12,606 pp/s</text>
                </g>

                <g>
                  <rect x="134" y="94" width="112" height="82" fill="#10131e" stroke="#22d3ee" stroke-width="1.1"/>
                  <text x="142" y="112" fill="#22d3ee" font-family="JetBrains Mono, monospace" font-size="8.5" font-weight="700">1x-4x GB10</text>
                  <text x="142" y="131" fill="#ffffff" font-family="Chakra Petch, sans-serif" font-size="13" font-weight="700">DGX SPARK</text>
                  <text x="142" y="148" fill="#9ca3b5" font-family="JetBrains Mono, monospace" font-size="8.2">RoCEv2 13.8 us</text>
                  <text x="142" y="164" fill="#22d3ee" font-family="JetBrains Mono, monospace" font-size="8.2">408.8 tok/s SD</text>
                </g>

                <g>
                  <rect x="254" y="94" width="112" height="82" fill="#10131e" stroke="#ff1e42" stroke-width="1.1"/>
                  <text x="262" y="112" fill="#ff5573" font-family="JetBrains Mono, monospace" font-size="8.5" font-weight="700">SM_100-120A</text>
                  <text x="262" y="131" fill="#ffffff" font-family="Chakra Petch, sans-serif" font-size="13" font-weight="700">BLACKWELL</text>
                  <text x="262" y="148" fill="#9ca3b5" font-family="JetBrains Mono, monospace" font-size="8.2">GB300 / PRO / 50</text>
                  <text x="262" y="164" fill="#ff5573" font-family="JetBrains Mono, monospace" font-size="8.2">1,586 / 5,784 GB/s</text>
                </g>

                <g>
                  <rect x="374" y="94" width="112" height="82" fill="#10131e" stroke="#ffb020" stroke-width="1.1"/>
                  <text x="382" y="112" fill="#ffb020" font-family="JetBrains Mono, monospace" font-size="8.5" font-weight="700">SPIR-V 1.1+</text>
                  <text x="382" y="131" fill="#ffffff" font-family="Chakra Petch, sans-serif" font-size="13" font-weight="700">VULKAN</text>
                  <text x="382" y="148" fill="#9ca3b5" font-family="JetBrains Mono, monospace" font-size="8.2">AMD / Intel / NV</text>
                  <text x="382" y="164" fill="#ffb020" font-family="JetBrains Mono, monospace" font-size="8.2">Linux/Win/Android</text>
                </g>

                <path d="M14 212 H486" stroke="#1e2334" stroke-width="1"/>
                <path id="hud-wave" d="M14 212 Q 60 198, 108 212 T 204 212 T 300 212 T 396 212 T 486 212" stroke="#ff1e42" stroke-width="1.8" fill="none"/>
              </svg>

              <div class="hud-stream">
{render_bus_readings()}
              </div>
            </div>

            <div class="hud-panel" data-hud-panel="receipts">
              <pre class="term-box" tabindex="0"><span class="t-p">$</span> <span class="t-hi">blood check &amp;&amp; blood lint &amp;&amp; blood test</span>
<span class="t-ok">PASS</span> Blood v0.0.30 · <span class="t-ok">444</span> tests · 0 lint · &lt;10ms serve bind

<span class="t-hi">[1] Apple M5 Max + M1-M4 Metal:</span>
 Qwen4-35B PF=<span class="t-ok">5,596/s</span> AR=<span class="t-ok">112.6/s</span> DFlash2=<span class="t-cy">202.6/s</span> (0.67ms AOT)
 MiniCPM5  PF=<span class="t-ok">12,606/s</span> EXL3=<span class="t-ok">412 GB/s</span> · M3 Q8_0 Direct-X +17.5%

<span class="t-hi">[2] 1x-4x DGX Spark GB10 (8,276+ 0-spill kernels):</span>
 4x 30B JANGH2 PF=<span class="t-ok">5,914/s</span> AR=<span class="t-ok">55.7/s</span> DFlash2=<span class="t-cy">408.8/s</span> 0-ULP
 2x Hy4.1 NVFP4 PF=<span class="t-ok">4,826/s</span> DFly2.1=<span class="t-cy">95.3/s</span> · 3x Ling-3.3=<span class="t-cy">56.7/s</span>

<span class="t-hi">[3] Blackwell &amp; [4] Vulkan (Community Live Verified):</span>
 GB300 <span class="t-ok">5,784 GB/s</span> · PRO 6000 <span class="t-ok">1,586 GB/s</span> · RTX 5080 <span class="t-cy">84/s</span> (35B)
 Vulkan PASS: RX 7900 XTX, RX 9060 XT, Arc 140T, A4500, S23 Ultra</pre>
            </div>

            <div class="hud-panel" data-hud-panel="cli">
              <pre class="term-box" tabindex="0"><span class="t-dim"># Standalone .gguf or safetensors — zero extra flags</span>
<span class="t-p">$</span> <span class="t-hi">bloodengine serve</span> --model Qwen3-1.7B-Q8_0.gguf --port 8080
<span class="t-ok">READY</span> 5-Door API bound in <span class="t-cy">&lt;10 ms</span>

 <span class="t-cy">OpenAI</span>    /v1/chat/completions  /v1/responses  /v1/completions
 <span class="t-cy">Anthropic</span> /v1/messages  /v1/messages/count_tokens
 <span class="t-cy">Ollama</span>    /api/chat  /api/generate  /api/ps  /api/embed
 <span class="t-cy">Omnimodal</span> /v1/images/*  /v1/videos  /v1/audio/*  /v1/rerank
 <span class="t-ok">RUNTIME</span>   B=1..64 batch · JSON Schema · DRY/XTC · SSD KV cache</pre>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- Interactive Hardware Picker Tool (Option C) -->
    <section id="picker" class="section section--alt">
      <div class="wrap">
        <div class="section-head reveal">
          <h2 class="section-title">{e(t["picker_title"])}</h2>
          <p class="section-lead">{e(t["picker_lead"])}</p>
        </div>
        <div class="reveal">
{render_hardware_picker_widget(t, show_subpage_links=True)}
        </div>
      </div>
    </section>

    <!-- Four Dedicated Native GPU Engines -->
    <section id="engines" class="section">
      <div class="wrap">
        <div class="section-head reveal">
          <h2 class="section-title">{e(t["engines_title"])}</h2>
          <p class="section-lead">{e(t["engines_lead"])}</p>
        </div>

        <div class="engines-grid reveal">
          <article class="engine-card plate">
            <div class="engine-head">
              <div>
                <h3>Apple Metal</h3>
                <div class="engine-sub">M1-M5 Max &amp; Ultra (macOS)</div>
              </div>
              <span class="badge badge--live">Metal 3+4</span>
            </div>
            <div class="engine-kpis">
              <div class="kpi"><small>AOT Startup</small><strong>0.67 ms</strong></div>
              <div class="kpi"><small>Qwen4 AR / SD</small><strong>112.6 / 202.6</strong></div>
            </div>
            <ul class="engine-list">
              <li><strong>M5 NAX + M1-M4 parity:</strong> 583+ AOT kernels, INT8 KV default, 4K-delta SSD prefix cache (0 MiB RAM growth).</li>
              <li><strong>Omnimodal native:</strong> 9 MFLUX diffusion families, Wan 2.1 video, 323.7x STT, 63.7x Kokoro TTS.</li>
            </ul>
          </article>

          <article class="engine-card plate">
            <div class="engine-head">
              <div>
                <h3>CUDA Spark</h3>
                <div class="engine-sub">1x-4x NVIDIA GB10 (sm_121a)</div>
              </div>
              <span class="badge badge--cyan">RoCEv2</span>
            </div>
            <div class="engine-kpis">
              <div class="kpi"><small>4x Cold Prefill</small><strong>5,914 tok/s</strong></div>
              <div class="kpi"><small>4x DFlash2</small><strong>408.8 tok/s</strong></div>
            </div>
            <ul class="engine-list">
              <li><strong>Switchless 200GbE cluster:</strong> 1x/2x/3x/4x ConnectX-7 RoCEv2 (13.8 us AllReduce) with distributed CUDA Graphs.</li>
              <li><strong>Zero page-cache bloat:</strong> Live 190 GiB io_uring O_DIRECT Engram &amp; 3-tier Strata NVMe MoE offloading.</li>
            </ul>
          </article>

          <article class="engine-card plate">
            <div class="engine-head">
              <div>
                <h3>Blackwell</h3>
                <div class="engine-sub">GB300 / B300 / PRO 6000 / RTX 50</div>
              </div>
              <span class="badge badge--hot">0-Spill</span>
            </div>
            <div class="engine-kpis">
              <div class="kpi"><small>GB300 HBM3e</small><strong>5,784 GB/s</strong></div>
              <div class="kpi"><small>PRO 6000 GDDR7</small><strong>1,586 GB/s</strong></div>
            </div>
            <ul class="engine-list">
              <li><strong>Live across desktop &amp; DC:</strong> Verified on RTX PRO 6000, RTX 5090/5080/5070 Ti/5060 Ti, and 20/20 GB300 kernels.</li>
              <li><strong>Hardware FP4/FP8:</strong> 144.7 TF OMMA.SF NVFP4, 99.6 TF QMMA.SF MXFP8, 256/256 0-ULP AR==MTP.</li>
            </ul>
          </article>

          <article class="engine-card plate">
            <div class="engine-head">
              <div>
                <h3>Vulkan</h3>
                <div class="engine-sub">AMD / Intel / Older NV / Android</div>
              </div>
              <span class="badge badge--amb">4th Engine</span>
            </div>
            <div class="engine-kpis">
              <div class="kpi"><small>Verified GPUs</small><strong>3 Vendors + Mobile</strong></div>
              <div class="kpi"><small>GGUF Support</small><strong>Q8_0 &amp; Q4_K_M</strong></div>
            </div>
            <ul class="engine-list">
              <li><strong>Real-card verified:</strong> RX 7900 XTX, RX 9060 XT, BC-250, Intel Arc 140T, RTX A4500, Quadro RTX 4000, Galaxy S23 Ultra.</li>
              <li><strong>Active speed track (V5):</strong> 16-byte vectorized reads landed (#227); K-parallel &amp; Qwen4 GDN shaders in progress.</li>
            </ul>
          </article>
        </div>
      </div>
    </section>

    <!-- Live Silicon-Verified Benchmarks (5 Tabs, Compact with Show All) -->
    <section id="benchmarks" class="section section--alt">
      <div class="wrap">
        <div class="section-head reveal">
          <h2 class="section-title">{e(t["bench_title"])}</h2>
          <p class="section-lead">{e(t["bench_lead"])}</p>
        </div>

        <div class="bench-deck plate reticle reveal">
          <div class="bench-top">
            <div class="bench-tabs" role="tablist">
              <button class="chip-btn active" type="button" role="tab" aria-selected="true" data-bench-tab="spark">{e(t["bench_tab_spark"])}</button>
              <button class="chip-btn" type="button" role="tab" aria-selected="false" data-bench-tab="metal">{e(t["bench_tab_metal"])}</button>
              <button class="chip-btn" type="button" role="tab" aria-selected="false" data-bench-tab="blackwell">{e(t["bench_tab_blackwell"])}</button>
              <button class="chip-btn" type="button" role="tab" aria-selected="false" data-bench-tab="vulkan">{e(t["bench_tab_vulkan"])}</button>
              <button class="chip-btn" type="button" role="tab" aria-selected="false" data-bench-tab="core">{e(t["bench_tab_core"])}</button>
            </div>
            <span class="badge badge--live">0-ULP VERIFIED</span>
          </div>

          <!-- Spark -->
          <div class="bench-panel active" data-bench-panel="spark">
            <div class="bench-table-wrap">
              <table class="bench-table">
                <thead>
                  <tr><th>Model &amp; Format (DGX Spark GB10)</th><th class="num">Nodes</th><th class="num">Cold PF</th><th class="num">AR Decode</th><th class="num">SpecDec (0-ULP)</th><th>Highlight</th></tr>
                </thead>
                <tbody>
                  <tr><td><span class="b-model">Muse-Glimmer-1.5-30B (JANGH2)</span><span class="b-sub">52L Dense · Switchless CX-7 RoCEv2</span></td><td class="num">4x</td><td class="num b-cy">5,914 tok/s</td><td class="num b-hi">55.7 tok/s</td><td class="num b-hot">408.8 (DFlash2)</td><td>7.3x SpecDec speedup</td></tr>
                  <tr><td><span class="b-model">Hy4.1-Flash (NVFP4 + 119G Engram)</span><span class="b-sub">42L 512E LatentMoE · 20.8s parallel load</span></td><td class="num">2x</td><td class="num b-cy">4,826 tok/s</td><td class="num b-hi">37.6 tok/s</td><td class="num b-hot">95.3 (DFly2.1)</td><td>71/71 0-ULP PASS</td></tr>
                  <tr><td><span class="b-model">Qwen4-35B-A3B (JANGHT2.3 / GGUF / EXL3)</span><span class="b-sub">256E Hybrid GDN+QSA · Quad-Format</span></td><td class="num">1x</td><td class="num b-cy">2,930 tok/s</td><td class="num b-hi">62.3–72.1 tok/s</td><td class="num b-hot">75.6–97.7 (MTP)</td><td>UD-IQ2_M 72.1 AR / 97.7 MTP</td></tr>
                  <tr><td><span class="b-model">DeepSeek-V4.1-Flash (JANGHT1.4 + 190G SSD)</span><span class="b-sub">40L 384E · io_uring NVMe Engram</span></td><td class="num">1x</td><td class="num b-cy">1,405 tok/s</td><td class="num b-hi">22.5–34.0 tok/s</td><td class="num b-hot">38.8–54.0 (DSpark)</td><td>0.04 MB OS page-cache delta</td></tr>
                  <tr class="bench-row-extra"><td><span class="b-model">Ling-3.3-Flash (JANGT1.5)</span><span class="b-sub">72L 512E KDA+MLA · 3-node open chain</span></td><td class="num">3x</td><td class="num b-cy">953 tok/s</td><td class="num b-hi">20.7 tok/s</td><td class="num b-hot">56.7 (DSpark)</td><td>Zero switch required</td></tr>
                  <tr class="bench-row-extra"><td><span class="b-model">Mistral-5-Nano-95B-A7B (Strata 24G NVMe)</span><span class="b-sub">Live Strata SSD expert offload</span></td><td class="num">1x</td><td class="num b-cy">2,306 tok/s</td><td class="num b-hi">25.5 tok/s</td><td class="num b-hot">34.6–46.9 (MTP)</td><td>99.6% of full-VRAM speed</td></tr>
                </tbody>
              </table>
            </div>
            <div class="bench-foot">
              <span>Live serve batching (30B): C=1 11.7 -> C=8 51.3 -> C=16 73.6 tok/s. <a href="https://github.com/jjang-ai/bloodengine/blob/main/docs/RESULTS.md" target="_blank" rel="noopener noreferrer" style="color:var(--crimson-2);text-decoration:underline">Full tables in docs/RESULTS.md</a></span>
              <button class="chip-btn" type="button" data-bench-expand data-more-label="{e(t['bench_show_all'])}" data-less-label="{e(t['bench_show_less'])}">{e(t["bench_show_all"])}</button>
            </div>
          </div>

          <!-- Metal -->
          <div class="bench-panel" data-bench-panel="metal">
            <div class="bench-table-wrap">
              <table class="bench-table">
                <thead>
                  <tr><th>Model &amp; Format (Apple M5 Max + M1-M4 Parity)</th><th class="num">2K Cold PF</th><th class="num">AR Decode</th><th class="num">SpecDec / Batch</th><th>M1-M4 Parity &amp; Notes</th></tr>
                </thead>
                <tbody>
                  <tr><td><span class="b-model">MiniCPM5-2B (MLX / GGUF Q8_0)</span><span class="b-sub">Dense 2B · Q8_0 INT8 KV Default</span></td><td class="num b-cy">12,606 tok/s</td><td class="num b-hi">180.0 tok/s</td><td class="num b-hot">305.0 SD / B=8 748.4</td><td>80,703 tok/s warm prefix · M3 208.0/s</td></tr>
                  <tr><td><span class="b-model">Qwen4-35B-A3B (JANG_6M / JANGHT2.3)</span><span class="b-sub">256E Hybrid GDN+QSA + SSD PLE</span></td><td class="num b-cy">5,596 tok/s</td><td class="num b-hi">103.2–112.6 tok/s</td><td class="num b-hot">166.7–202.6 (DFlash2)</td><td>23.5 ms warm SSD TTFT</td></tr>
                  <tr><td><span class="b-model">OLMoE-1B-7B (GGUF Q4_K_M)</span><span class="b-sub">64E Sparse MoE · 31-Codec GPU GGUF</span></td><td class="num b-cy">6,906 tok/s</td><td class="num b-hi">342.7 tok/s</td><td class="num">—</td><td>60-140x GGUF MoE prefill</td></tr>
                  <tr><td><span class="b-model">Gemma-4-26B-A4B (OCP MXFP4)</span><span class="b-sub">128E Parallel MoE</span></td><td class="num b-cy">2,196 tok/s</td><td class="num b-hi">132.2 tok/s</td><td class="num b-hot">B=4 211.1 / B=8 294.8</td><td>132.5 tok/s on Metal 3.2</td></tr>
                  <tr class="bench-row-extra"><td><span class="b-model">DeepSeek-V2-Lite (4-bit MLA)</span><span class="b-sub">64E MoE + Tiled Absorbed FlashMLA</span></td><td class="num b-cy">4,008 tok/s</td><td class="num b-hi">216.2 tok/s</td><td class="num b-hot">B=8 526.8 tok/s</td><td>2.11x faster 32K MLA · M3 142.6/s</td></tr>
                  <tr class="bench-row-extra"><td><span class="b-model">Qwen3-4B (EXL3 / NVFP4 / MXFP8 / IQ4_XS)</span><span class="b-sub">Multi-format native GPU kernels</span></td><td class="num b-cy">5,550–7,970 tok/s</td><td class="num b-hi">79.3–158.0 tok/s</td><td class="num b-hot">EXL3 412 GB/s</td><td>M3 Q8_0 Direct-X +17.5% pp2048</td></tr>
                </tbody>
              </table>
            </div>
            <div class="bench-foot">
              <span>0.67 ms dual-target AOT startup · 0.0 MiB RAM growth on SSD MFlashKV. <a href="https://github.com/jjang-ai/bloodengine/blob/main/docs/RESULTS.md" target="_blank" rel="noopener noreferrer" style="color:var(--crimson-2);text-decoration:underline">Full tables in docs/RESULTS.md</a></span>
              <button class="chip-btn" type="button" data-bench-expand data-more-label="{e(t['bench_show_all'])}" data-less-label="{e(t['bench_show_less'])}">{e(t["bench_show_all"])}</button>
            </div>
          </div>

          <!-- Blackwell -->
          <div class="bench-panel" data-bench-panel="blackwell">
            <div class="bench-table-wrap">
              <table class="bench-table">
                <thead>
                  <tr><th>Blackwell Subsystem / Live Test (sm_100a/103a/120a)</th><th class="num">RTX PRO 6000 / RTX 50</th><th class="num">DGX Station GB300</th><th>Verification Receipt</th></tr>
                </thead>
                <tbody>
                  <tr><td><span class="b-model">Sustained BF16 Memory Bandwidth</span><span class="b-sub">split5 PDL streaming GEMV</span></td><td class="num b-hi">1,585.8 GB/s (88.5%)</td><td class="num b-cy">5,784 GB/s HBM3e</td><td>0-ULP M=1==4==8==16</td></tr>
                  <tr><td><span class="b-model">Hardware Block-Scaled Tensor Cores</span><span class="b-sub">OMMA.SF NVFP4 &amp; QMMA.SF MXFP8</span></td><td class="num b-hot">144.7 / 99.6 TF/s</td><td class="num">20/20 live PASS</td><td>Odd shapes (137x317) exact</td></tr>
                  <tr><td><span class="b-model">Zero-Sync Strided MoE (2,048 routes)</span><span class="b-sub">CUDA-Graph capturable + TC overflow</span></td><td class="num b-hi">196.1 us (2.71x)</td><td class="num b-cy">119.4 us</td><td>Zero PCIe sync round-trips</td></tr>
                  <tr><td><span class="b-model">Community Live RTX 5080 &amp; PRO 6000 Serve</span><span class="b-sub">Full server_test.py &amp; Qwen4-35B EXL3</span></td><td class="num b-hot">~84 tok/s (RTX 5080)</td><td class="num">Full E2E in job N3</td><td>Issues #229, #231, #235, #241, #261</td></tr>
                </tbody>
              </table>
            </div>
            <div class="bench-foot">
              <span>20/20 kernel suites PASS on both GB300 &amp; RTX PRO 6000. <a href="https://github.com/jjang-ai/bloodengine/blob/main/docs/RESULTS.md" target="_blank" rel="noopener noreferrer" style="color:var(--crimson-2);text-decoration:underline">Full tables in docs/RESULTS.md</a></span>
            </div>
          </div>

          <!-- Vulkan (4th Engine) -->
          <div class="bench-panel" data-bench-panel="vulkan">
            <div class="bench-table-wrap">
              <table class="bench-table">
                <thead>
                  <tr><th>Real Hardware Tested</th><th>OS &amp; Driver</th><th>Models Verified</th><th>Community Issue / PR</th></tr>
                </thead>
                <tbody>
                  <tr><td><span class="b-model">AMD Radeon RX 7900 XTX &amp; RX 9060 XT</span><span class="b-sub">RDNA 3 &amp; RDNA 4 discrete GPUs</span></td><td>Windows 11</td><td class="b-hi">All ops + Qwen2.5 + Qwen3-0.6B</td><td>#178 (@ywageeh), #255 (@qybyt)</td></tr>
                  <tr><td><span class="b-model">Intel Arc 140T (Arrow Lake-P)</span><span class="b-sub">Integrated Arc GPU</span></td><td>Ubuntu 26.04 Linux</td><td class="b-hi">All ops + Qwen2 + Qwen3-1.7B serve</td><td>#201 / PR #234 (@Gavinbombay)</td></tr>
                  <tr><td><span class="b-model">AMD BC-250, RTX A4500 &amp; Quadro RTX 4000</span><span class="b-sub">RDNA 2, Ampere &amp; Turing</span></td><td>Linux &amp; Windows 11</td><td class="b-hi">All ops + Qwen2 exact parity</td><td>#157 (@stamsam), #198 (@Kostastakis)</td></tr>
                  <tr><td><span class="b-model">Samsung Galaxy S23 Ultra (Adreno 740)</span><span class="b-sub">Mobile phone via Termux</span></td><td>Android 16</td><td class="b-hi">First mobile Vulkan model run PASS</td><td>#242, #243 (@mdobro)</td></tr>
                </tbody>
              </table>
            </div>
            <div class="bench-foot">
              <span>Honest status: Vulkan is correctness-first today (safetensors + Qwen3 Q8_0/Q4_K_M GGUF); V5 speedups active. <a href="https://github.com/jjang-ai/bloodengine/blob/main/docs/VULKAN.md" target="_blank" rel="noopener noreferrer" style="color:var(--crimson-2);text-decoration:underline">docs/VULKAN.md</a></span>
            </div>
          </div>

          <!-- Omnimodal & Blood Core -->
          <div class="bench-panel" data-bench-panel="core">
            <div class="bench-table-wrap">
              <table class="bench-table">
                <thead>
                  <tr><th>Modality / Core Subsystem</th><th class="num">Apple M5 Max</th><th class="num">DGX Spark GB10</th><th>Supported Families</th></tr>
                </thead>
                <tbody>
                  <tr><td><span class="b-model">Image &amp; 3D Video Generation</span><span class="b-sub">28-39x MFLUX-Q4 load · WanVAE3D</span></td><td class="num b-hi">57.6 / 24.2 ms/step</td><td class="num b-cy">240.2 / 49.2 ms/step</td><td>FLUX.1/2/3, Z-Image, Qwen-Image, Wan 2.1</td></tr>
                  <tr><td><span class="b-model">Speech STT &amp; Streaming TTS</span><span class="b-sub">Long-form &gt;30s STT + EN/KR TTS</span></td><td class="num b-hi">323.7x STT / 63.7x TTS</td><td class="num b-cy">39.0x Parakeet</td><td>Moonshine, Parakeet-TDT, Whisper, Gemma-4, Kokoro</td></tr>
                  <tr><td><span class="b-model">Embeddings, Rerankers &amp; Decision</span><span class="b-sub">Zero-DRAM encoder path</span></td><td class="num b-hi">152.8K tok/s (BGE)</td><td class="num b-cy">4x Vision Bcast</td><td>BGE, DeBERTa-v3, ModernBERT, AIguard-PII, System One</td></tr>
                  <tr><td><span class="b-model">Blood v0.0.30 Zero-Alloc Runtime</span><span class="b-sub">444 tests · @budget(0,0) · SoA</span></td><td class="num b-hi">1.13–79.07 ns</td><td class="num b-cy">C=1..16 / B=1..64</td><td>5-Door HTTP+SSE, NEON trie, JSON Schema FSM</td></tr>
                </tbody>
              </table>
            </div>
            <div class="bench-foot">
              <span>All hot tables use 64B @derive(std.SoA) layout and advisory memory planning. <a href="https://github.com/jjang-ai/bloodengine/blob/main/docs/RESULTS.md" target="_blank" rel="noopener noreferrer" style="color:var(--crimson-2);text-decoration:underline">Full tables in docs/RESULTS.md</a></span>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- Consolidated Interactive Silicon Lab (Bit-Packer + Roofline + Cache/SpecDec) -->
    <section id="lab" class="section">
      <div class="wrap">
        <div class="section-head reveal">
          <h2 class="section-title">{e(t["lab_title"])}</h2>
          <p class="section-lead">{e(t["lab_lead"])}</p>
        </div>

        <div class="lab-shell plate reticle reveal">
          <div class="lab-tabs" role="tablist">
            <button class="chip-btn active" type="button" role="tab" aria-selected="true" data-lab-tab="packer">{e(t["lab_tab_packer"])}</button>
            <button class="chip-btn" type="button" role="tab" aria-selected="false" data-lab-tab="roofline">{e(t["lab_tab_roofline"])}</button>
            <button class="chip-btn" type="button" role="tab" aria-selected="false" data-lab-tab="runtime">{e(t["lab_tab_runtime"])}</button>
          </div>

          <!-- Lab 1: Bit-Packer -->
          <div class="lab-panel active" data-lab-panel="packer">
            <div class="packer-grid">
              <div>
                <div class="packer-pills" role="group" aria-label="Bit-packer codec">
                  <button class="chip-btn" type="button" data-pack="bf16">BF16 (16b)</button>
                  <button class="chip-btn" type="button" data-pack="mxfp8">MXFP8 (8b)</button>
                  <button class="chip-btn" type="button" data-pack="nvfp4">NVFP4 (4b)</button>
                  <button class="chip-btn" type="button" data-pack="gguf">GGUF Q4_K</button>
                  <button class="chip-btn" type="button" data-pack="exl3">EXL3 4.0b</button>
                  <button class="chip-btn" type="button" data-pack="jangh">JANGH 2b</button>
                  <button class="chip-btn active" type="button" data-pack="janght">JANGHT 1.4b</button>
                  <button class="chip-btn" type="button" data-pack="bonsai">Bonsai 1.75b</button>
                </div>
                <div class="bit-matrix" id="bit-matrix" aria-hidden="true"></div>
                <div class="packer-legend">
                  <span><i class="leg-dot" style="background:var(--crimson)"></i>Packed Weights</span>
                  <span><i class="leg-dot" style="background:var(--cyan)"></i>Scales / Metadata</span>
                  <span><i class="leg-dot" style="background:rgba(16,245,160,0.28);border:1px solid var(--mint)"></i>Eliminated Bandwidth</span>
                </div>
              </div>
              <div class="packer-stats">
                <div class="pstat"><small>Bytes / Param</small><strong class="accent" id="pk-bpp">0.280 B</strong></div>
                <div class="pstat"><small>BW Compression</small><strong class="mint" id="pk-ratio">7.14x</strong></div>
                <div class="pstat"><small>400B Footprint</small><strong id="pk-size">112 GB</strong></div>
                <div class="pstat"><small>Silicon Path</small><strong id="pk-kern" style="font-size:13px">H128 + H32 + MXFP8</strong></div>
              </div>
            </div>
            <div class="codec-strip">
              <div class="codec-item"><strong>All 31 GGUF Codecs + Auto-Tokenizer</strong><p>GPU-resident BeIqGrids table executes Q2_K..Q8_K, IQ1_S..IQ4_XS, TQ1/2_0, MXFP4 &amp; UD-* directly from VRAM with embedded tokenizer extraction.</p></div>
              <div class="codec-item"><strong>JANG / JANGH2 / JANGT / JANGHT + EXL3</strong><p>Per-tensor hybrid bitrates, compressed GPU MAT_EXL3 (18.2x faster load, 3.35x less VRAM), and 1.75b Bonsai Ternary26 NAX.</p></div>
              <div class="codec-item"><strong>NVFP4 / MXFP4 / MXFP8 / FP8 / NF4 / BF12</strong><p>Native Blackwell OMMA.SF &amp; QMMA.SF, M5 INT8 NAX, Compressed-Tensors multi-group, bitsandbytes NF4, GPTQ, AWQ, and lossless BF12.</p></div>
            </div>
          </div>

          <!-- Lab 2: Roofline Lab -->
          <div class="lab-panel" data-lab-panel="roofline">
            <div class="roofline-grid">
              <div>
                <div class="rf-ctrl">
                  <label for="rf-params"><span>Active Parameters / Token</span><strong id="rf-params-val">16B</strong></label>
                  <input class="rf-slider" id="rf-params" type="range" min="1" max="120" step="1" value="16">
                </div>
                <div class="rf-ctrl">
                  <label for="rf-quant"><span>Weight Codec</span><strong id="rf-bpp-val">0.5625 B/p</strong></label>
                  <select class="rf-select" id="rf-quant">
                    <option value="nvfp4" selected>NVFP4 (0.5625 B/p)</option>
                    <option value="mxfp4">OCP MXFP4 (0.5313 B/p)</option>
                    <option value="janght">JANGHT Hybrid (~0.30 B/p)</option>
                    <option value="jangh2">JANGH2 2-bit (0.3125 B/p)</option>
                    <option value="bonsai">Bonsai 1.75-bit (0.25 B/p)</option>
                    <option value="exl3">EXL3 4.0-bpw (0.508 B/p)</option>
                    <option value="gguf4">GGUF Q4_K (0.56 B/p)</option>
                    <option value="mxfp8">OCP MXFP8 (1.0313 B/p)</option>
                    <option value="bf16">BF16 Dense (2.00 B/p)</option>
                  </select>
                </div>
                <div class="rf-ctrl">
                  <label><span>Step Regime</span><strong id="rf-tokens-val">S = 1</strong></label>
                  <div class="rf-modes">
                    <button class="chip-btn active" type="button" data-rf-mode="ar">S=1 AR</button>
                    <button class="chip-btn" type="button" data-rf-mode="verify">S=8 Verify</button>
                    <button class="chip-btn" type="button" data-rf-mode="prefill">4K Prefill</button>
                  </div>
                </div>
                <div class="rf-curve-box">
                  <svg id="rf-curve-svg" viewBox="0 0 420 176" fill="none" role="img" aria-label="Roofline ridge curve">
                    <path d="M40 20 V152 H402" stroke="#2c3144" stroke-width="1.2"/>
                    <path d="M40 53 H402 M40 86 H402 M40 119 H402" stroke="#181b28" stroke-width="1"/>
                    <text x="44" y="15" fill="#70788e" font-family="JetBrains Mono,monospace" font-size="8.5">THROUGHPUT (LOG) / RIDGE M_CRIT</text>
                    <path id="rf-roof-area" d="M40 152 L210 42 L402 42 L402 152 Z" fill="rgba(255,30,66,0.09)"/>
                    <path id="rf-roof-line" d="M40 152 L210 42 L402 42" stroke="#ff1e42" stroke-width="2.2"/>
                    <line id="rf-ridge-line" x1="210" y1="42" x2="210" y2="152" stroke="#22d3ee" stroke-dasharray="4 4" stroke-width="1.2"/>
                    <text id="rf-ridge-txt" x="216" y="144" fill="#22d3ee" font-family="JetBrains Mono,monospace" font-size="9">M_crit</text>
                    <circle id="rf-op-ring" cx="95" cy="116" r="9" fill="rgba(16,245,160,0.18)" stroke="#10f5a0" stroke-width="1.2"/>
                    <circle id="rf-op-dot" cx="95" cy="116" r="3.5" fill="#10f5a0"/>
                  </svg>
                </div>
              </div>
              <div class="rf-bars" id="roofline-bars" aria-live="polite"></div>
            </div>
          </div>

          <!-- Lab 3: Prefix Cache & Rule-0 SpecDec -->
          <div class="lab-panel" data-lab-panel="runtime">
            <div class="runtime-grid">
              <div class="sim-card">
                <h3>Odd-Boundary MFlashKV Prefix Cache</h3>
                <p>Exact unpadded boundaries (137, 317, 1025, 4097) across L1 GPU DAG, L2 Host RAM, and L3 4K-delta O_DIRECT / F_NOCACHE SSD with 0 MiB page-cache bloat.</p>
                <div class="ctrl-row">
                  <button class="chip-btn active" type="button" data-cache-tok="137">137 tok</button>
                  <button class="chip-btn" type="button" data-cache-tok="317">317 tok</button>
                  <button class="chip-btn" type="button" data-cache-tok="1025">1,025 tok</button>
                  <button class="chip-btn" type="button" data-cache-tok="4097">4,097 tok</button>
                  <button class="chip-btn" type="button" data-cache-tok="32768">32K replay</button>
                </div>
                <div class="tok-strip" id="token-strip" aria-hidden="true"></div>
                <div class="readout-grid">
                  <div class="ro"><small>Logical Len</small><strong id="cache-len">137 (0 pad)</strong></div>
                  <div class="ro"><small>SSD Flush</small><strong>0.57 us 4K</strong></div>
                  <div class="ro"><small>Parity</small><strong style="color:var(--mint)">0-ULP Exact</strong></div>
                </div>
              </div>

              <div class="sim-card">
                <h3>Rule-0 Adaptive SpecDec</h3>
                <p>Adaptive depth owns draft width at runtime (never hard-capped) across DFlash2, DFly2.1, DSpark, Native MTP, Eagle-3, and SkeletonSam.</p>
                <div class="ctrl-row">
                  <button class="chip-btn active" type="button" data-spec-lane="DFlash2">DFlash2</button>
                  <button class="chip-btn" type="button" data-spec-lane="DFly2">DFly2.1</button>
                  <button class="chip-btn" type="button" data-spec-lane="DSpark">DSpark</button>
                  <button class="chip-btn" type="button" data-spec-lane="MTP">MTP</button>
                  <button class="chip-btn" type="button" data-spec-lane="SAM">SAM</button>
                  <button class="chip-btn" id="spec-step-btn" type="button">Step</button>
                </div>
                <div class="hud-stream-tokens" id="spec-tokens" style="min-height:38px;margin-bottom:10px"></div>
                <div class="readout-grid">
                  <div class="ro"><small>Depth</small><strong id="spec-depth">D = 8 (uncapped)</strong></div>
                  <div class="ro"><small>Yield</small><strong id="spec-acc">6 + 1 bonus</strong></div>
                  <div class="ro"><small>Parity</small><strong style="color:var(--mint)">0-ULP == AR</strong></div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- Community & Contributors Preview -->
    <section id="community" class="section section--alt">
      <div class="wrap">
        <div class="community-banner plate reveal">
          <div>
            <h2 class="section-title" style="margin-bottom:6px">{e(t["community_title"])}</h2>
            <p class="section-lead">{e(t["community_lead"])}</p>
            <div class="avatar-stack">
              {top_avatars}
              <span class="avatar-more">{e(more_detail)}</span>
            </div>
          </div>
          <div style="display:flex;gap:10px;flex-wrap:wrap">
            <a class="btn btn-crimson" href="{route_url(p, 'contributors')}">{e(t["community_cta_contrib"])}</a>
            <a class="btn btn-wire" href="{route_url(p, 'contribute')}">{e(t["community_cta_help"])}</a>
          </div>
        </div>
      </div>
    </section>
  </main>"""


def render_install_main(t: dict[str, str]) -> str:
    agent_prompt = "Read https://bloodengine.ai/install.md and install BloodEngine on this machine, then run bloodengine discover and verify with a small model."
    return f"""  <main id="main">
    <section class="page-hero">
      <div class="wrap">
        <h1>{e(t["install_hero_h1"])}</h1>
        <p>{e(t["install_hero_lead"])}</p>
      </div>
    </section>

    <section class="section">
      <div class="wrap">
{render_hardware_picker_widget(t, show_subpage_links=False)}
      </div>
    </section>

    <section class="section section--alt">
      <div class="wrap">
        <div class="section-head">
          <h2 class="section-title">{e(t["install_agent_title"])}</h2>
          <p class="section-lead">{e(t["install_agent_desc"])}</p>
        </div>
        <div class="plate reticle" style="padding:20px">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:10px">
            <span class="mono" style="font-size:12.5px;color:var(--cyan)">https://bloodengine.ai/install.md</span>
            <div style="display:flex;gap:8px;align-items:center">
              <a class="chip-btn" href="/install.md">{e(t["install_raw_md"])}</a>
              {copy_button(t, text=agent_prompt)}
            </div>
          </div>
          <pre class="term-box" style="white-space:pre-wrap"><code>{e(agent_prompt)}</code></pre>
        </div>
      </div>
    </section>

    <section class="section">
      <div class="wrap">
        <div class="section-head">
          <h2 class="section-title">{e(t["install_pkg_title"])}</h2>
        </div>
        <div class="pkg-grid">
          <article class="pkg-card plate">
            <div class="pkg-card-head"><h3>Quick Shell Script</h3>{copy_button(t, text='curl -fsSL https://bloodengine.ai/install.sh | sh\nexport PATH="$HOME/.bloodengine/bin:$PATH"')}</div>
            <p>Auto-detects Apple Silicon, DGX Spark, Blackwell, or Vulkan, verifies SHA-256 checksums, and falls back to building from source for CUDA.</p>
            <pre class="term-box"><code>curl -fsSL https://bloodengine.ai/install.sh | sh
export PATH="$HOME/.bloodengine/bin:$PATH"</code></pre>
          </article>
          <article class="pkg-card plate">
            <div class="pkg-card-head"><h3>Homebrew</h3>{copy_button(t, text="brew install jjang-ai/bloodengine/bloodengine")}</div>
            <p>Prebuilt Apple Silicon Metal &amp; Linux Vulkan bottles via official tap (not CUDA or Windows yet).</p>
            <pre class="term-box"><code>brew install jjang-ai/bloodengine/bloodengine</code></pre>
          </article>
          <article class="pkg-card plate">
            <div class="pkg-card-head"><h3>PyPI (pip / uv)</h3>{copy_button(t, text="uv tool install bloodengine")}</div>
            <p>Prebuilt wheels for Apple Silicon (macOS 15+) &amp; Linux Vulkan (no Windows or CUDA wheels yet).</p>
            <pre class="term-box"><code>uv tool install bloodengine
# or: pip install bloodengine</code></pre>
          </article>
          <article class="pkg-card plate">
            <div class="pkg-card-head"><h3>npm / npx</h3>{copy_button(t, text="npm install -g bloodengine")}</div>
            <p>Native platform packages for Apple Silicon Metal &amp; Linux Vulkan (no Windows or CUDA packages yet).</p>
            <pre class="term-box"><code>npm install -g bloodengine
npx bloodengine doctor</code></pre>
          </article>
          <article class="pkg-card plate">
            <div class="pkg-card-head"><h3>Docker (Build Locally)</h3>{copy_button(t, text="git clone https://github.com/jjang-ai/bloodengine.git && ls bloodengine/packaging/docker")}</div>
            <p>Dockerfiles in <code>packaging/docker/</code> (Roadmap D3). Prebuilt GHCR images are not published yet.</p>
            <pre class="term-box"><code>git clone https://github.com/jjang-ai/bloodengine.git
ls bloodengine/packaging/docker</code></pre>
          </article>
          <article class="pkg-card plate">
            <div class="pkg-card-head"><h3>Nix Flake</h3>{copy_button(t, text="nix develop github:jjang-ai/bloodengine")}</div>
            <p>Reproducible build shell with Clang 18, CMake, Ninja, and Vulkan toolchain.</p>
            <pre class="term-box"><code>nix develop github:jjang-ai/bloodengine</code></pre>
          </article>
        </div>
      </div>
    </section>

    <section class="section section--alt">
      <div class="wrap">
        <div class="section-head">
          <h2 class="section-title">{e(t["install_verify_title"])}</h2>
        </div>
        <div class="plate" style="padding:18px">
          <pre class="term-box"><code>bloodengine discover
bloodengine serve --model /path/to/Qwen3-1.7B-Q8_0.gguf --max-batch 1 --max-context 4096 --port 8080
# On Vulkan (AMD / Intel / older NVIDIA), add --backend vulkan and use Qwen3-0.6B-Q8_0.gguf</code></pre>
        </div>
      </div>
    </section>
  </main>"""


def render_contributors_main(t: dict[str, Any], contrib_data: dict[str, Any]) -> str:
    stats = contrib_data.get("stats", {})
    inline_json = json.dumps(contrib_data, ensure_ascii=False).replace("</", "<\\/")
    contrib_i18n = json.dumps({
        "pr_one": t["ui_pr_one"],
        "pr_many": t["ui_pr_many"],
        "report_one": t["ui_report_one"],
        "report_many": t["ui_report_many"],
        "release_many": t["ui_release_many"],
        "in_main": t["ui_in_main"],
        "upcoming": t["ui_upcoming"],
        "issue_kind": t["ui_issue_kind"],
        "cats": t.get("cat_labels", {}),
    }, ensure_ascii=False).replace("</", "<\\/")
    return f"""  <main id="main">
    <section class="page-hero">
      <div class="wrap">
        <h1>{e(t["contributors_hero_h1"])}</h1>
        <p>{e(t["contributors_hero_lead"])}</p>
        <div class="contrib-stats">
          <div class="metric-cell"><small>{e(t["contributors_stat_people"])}</small><strong><em>{stats.get("contributor_count", 0)}</em></strong></div>
          <div class="metric-cell"><small>{e(t["contributors_stat_prs"])}</small><strong><em>{stats.get("total_merged_prs", 0)}</em></strong></div>
          <div class="metric-cell"><small>{e(t["contributors_stat_reports"])}</small><strong><em>{stats.get("total_reports", 0)}</em></strong></div>
          <div class="metric-cell"><small>{e(t["contributors_stat_release"])}</small><strong><em>{e(contrib_data.get("latest_release", "v0.1.0-beta.1"))}</em></strong></div>
        </div>
      </div>
    </section>

    <section class="section">
      <div class="wrap" id="contributors-app"
           data-details-label="{e(t['contributors_details'])}"
           data-all-cat-label="{e(t['contributors_all_cat'])}">
        <div class="contrib-toolbar">
          <div class="contrib-controls-row">
            <input class="contrib-input" id="contrib-search" type="search" placeholder="{e(t['contributors_search_ph'])}" aria-label="Search contributors">
            <select class="contrib-select" id="contrib-release" aria-label="Filter by release">
              <option value="all">{e(t["contributors_all_rel"])}</option>
            </select>
            <select class="contrib-select" id="contrib-sort" aria-label="Sort contributors">
              <option value="top">{e(t["contributors_sort_top"])}</option>
              <option value="recent">{e(t["contributors_sort_recent"])}</option>
              <option value="az">{e(t["contributors_sort_az"])}</option>
            </select>
          </div>
          <div class="contrib-cats" id="contrib-cats" role="group" aria-label="Filter by hardware or area"></div>
        </div>

        <div class="contrib-grid" id="contrib-grid"></div>
        <p id="contrib-empty" style="display:none;color:var(--ink-3);padding:24px 0">{e(t["contributors_empty"])} <a href="{route_url(t['prefix'], 'contribute')}" style="color:var(--crimson-2);text-decoration:underline">{e(t["contributors_empty_cta"])}</a>.</p>
        <div style="margin-top:18px;text-align:center">
          <button class="btn btn-wire" id="contrib-show-more" type="button" style="display:none">{e(t["contributors_show_more"])}</button>
        </div>
      </div>
    </section>
    <script id="contributors-i18n-data" type="application/json">{contrib_i18n}</script>
    <script id="contributors-inline-data" type="application/json">{inline_json}</script>
  </main>"""


def render_contribute_main(t: dict[str, str]) -> str:
    agent_prompt = "Read https://bloodengine.ai/contribute.md, run python3 scripts/contribute.py to analyze this machine, and recommend the best open job from docs/ROADMAP.md."
    return f"""  <main id="main">
    <section class="page-hero">
      <div class="wrap">
        <h1>{e(t["contribute_hero_h1"])}</h1>
        <p>{e(t["contribute_hero_lead"])}</p>
      </div>
    </section>

    <section class="section">
      <div class="wrap">
        <div class="section-head">
          <h2 class="section-title">{e(t["contribute_kit_title"])}</h2>
          <p class="section-lead">Probes your GPU/chip, matches open jobs in <code>docs/ROADMAP.md</code>, strips local paths &amp; hostnames, and prints a ready-to-file GitHub report.</p>
        </div>
        <div class="plate reticle" style="padding:20px">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:10px">
            <span class="mono" style="font-size:12.5px;color:var(--mint)">Zero-dependency Python 3.9+ stdlib</span>
            {copy_button(t, target_id="contrib-kit-cmd")}
          </div>
          <pre class="term-box"><code id="contrib-kit-cmd">git clone https://github.com/jjang-ai/bloodengine.git &amp;&amp; cd bloodengine
python3 scripts/contribute.py
# Optional: include selftest or run full 8-step server check on a local model:
python3 scripts/contribute.py --run-selftest --model /path/to/Qwen3-1.7B-Q8_0.gguf</code></pre>
        </div>
      </div>
    </section>

    <section class="section section--alt">
      <div class="wrap">
        <div class="section-head">
          <h2 class="section-title">{e(t["contribute_suite_title"])}</h2>
        </div>
        <div class="pkg-grid">
          <article class="pkg-card plate">
            <h3>Server Smoke Test (8 checks)</h3>
            <p>Verifies chat, streaming, tool call, JSON schema, cancel, and clean restart.</p>
            <pre class="term-box"><code>python3 scripts/server_test.py \
  --model /path/to/Qwen3-1.7B-Q8_0.gguf</code></pre>
          </article>
          <article class="pkg-card plate">
            <h3>Shared Benchmark (T6)</h3>
            <p>Records machine, commit, flags, and 3-run medians across decode &amp; prefill tiers.</p>
            <pre class="term-box"><code>python3 scripts/benchmark.py \
  --model /path/to/model</code></pre>
          </article>
          <article class="pkg-card plate">
            <h3>Accuracy Parity Gate (T5)</h3>
            <p>Compares exact token IDs and decoded text against pinned FP32 CPU reference.</p>
            <pre class="term-box"><code>python3 scripts/accuracy_test.py \
  --model /path/to/qwen2-0.5b</code></pre>
          </article>
        </div>
      </div>
    </section>

    <section class="section">
      <div class="wrap">
        <div class="section-head">
          <h2 class="section-title">{e(t["contribute_agent_title"])}</h2>
        </div>
        <div class="plate" style="padding:18px;display:flex;justify-content:space-between;align-items:center;gap:14px;flex-wrap:wrap">
          <code style="font-size:13px;color:var(--ink)">{e(agent_prompt)}</code>
          <div style="display:flex;gap:8px;align-items:center">
            <a class="chip-btn" href="/contribute.md">{e(t["contribute_raw_md"])}</a>
            {copy_button(t, text=agent_prompt)}
          </div>
        </div>
      </div>
    </section>
  </main>"""


def generate_sitemap(today: str) -> str:
    urls = []
    for route in ROUTES:
        prio = "1.0" if route == "" else "0.9"
        for lc in LOCALES:
            pref = "" if lc == "en" else f"/{lc}"
            loc = f"{BASE_URL}{route_url(pref, route)}"
            alts = []
            for alc in LOCALES:
                apref = "" if alc == "en" else f"/{alc}"
                hl = "zh-Hans" if alc == "zh" else ("ko" if alc == "kr" else ("ja" if alc == "jp" else alc))
                alts.append(f'    <xhtml:link rel="alternate" hreflang="{hl}" href="{BASE_URL}{route_url(apref, route)}"/>')
            alts.append(f'    <xhtml:link rel="alternate" hreflang="x-default" href="{BASE_URL}{route_url("", route)}"/>')
            urls.append(
                f"  <url>\n    <loc>{loc}</loc>\n    <lastmod>{today}</lastmod>\n"
                f"    <changefreq>weekly</changefreq>\n    <priority>{prio}</priority>\n"
                + "\n".join(alts)
                + "\n  </url>"
            )
    for raw_path in ("/install.md", "/contribute.md", "/llms.txt", "/llms-full.txt"):
        urls.append(
            f"  <url>\n    <loc>{BASE_URL}{raw_path}</loc>\n    <lastmod>{today}</lastmod>\n"
            f"    <changefreq>weekly</changefreq>\n    <priority>0.8</priority>\n  </url>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"\n'
        '        xmlns:xhtml="http://www.w3.org/1999/xhtml">\n'
        + "\n".join(urls)
        + "\n</urlset>\n"
    )


def generate_robots() -> str:
    return f"""# BloodEngine — Search Engine & AI Agent Policy
User-agent: *
Allow: /
Disallow: /logos/

Sitemap: {BASE_URL}/sitemap.xml
"""


def generate_llms_txt(contrib_data: dict[str, Any]) -> str:
    latest = contrib_data.get("latest_release", "v0.1.0-beta.1")
    stats = contrib_data.get("stats", {})
    return f"""# BloodEngine

> Native, hardware-first LLM and omnimodal inference engine written in Blood (`v0.0.30`), uniting one zero-GC runtime with four dedicated native GPU engines: Apple Silicon Metal (M1-M5), 1x-4x NVIDIA DGX Spark GB10, NVIDIA Blackwell (GB300 / B300 / RTX PRO 6000 / RTX 50), and Vulkan (AMD, Intel, older NVIDIA, Android).

- Canonical Site: {BASE_URL}
- Localized Editions: {BASE_URL}/ (EN) | {BASE_URL}/zh/ (ZH) | {BASE_URL}/kr/ (KR) | {BASE_URL}/jp/ (JP) | {BASE_URL}/ru/ (RU)
- Interactive Hardware Picker & Install: {BASE_URL}/install/
- Agent-Executable Install Guide: {BASE_URL}/install.md
- Agent-Executable Contributor Guide: {BASE_URL}/contribute.md
- Dynamic Community Contributors ({stats.get("contributor_count", 0)} contributors, updated on every release tag): {BASE_URL}/contributors/
- Latest Release: {latest}
- Source Repository: https://github.com/jjang-ai/bloodengine
- Authors: Jinho "Eric" Jang (@jjang-ai / @dealignai) & Blackwellboy (@Blackwellboy)
- License: MIT (please credit BloodEngine and link back to https://github.com/jjang-ai/bloodengine)

## Four Native GPU Backends

1. **Apple Silicon Metal (`pkg/metal`, `native/metal`)** — M1-M5 Max/Ultra, Metal 3.2 & Metal 4.0 NAX, 0.67 ms AOT startup, INT8 KV default, 10M context, MFlashKV 4K-delta SSD prefix caching, 9 MFLUX diffusion families, Wan 2.1 video, Parakeet/Whisper/Moonshine STT, Kokoro TTS.
2. **NVIDIA DGX Spark (`pkg/cuda_spark`, `native/cuda/spark`)** — 1x/2x/3x/4x GB10 (`sm_121a`), switchless ConnectX-7 RoCEv2 (13.8 us AllReduce), 8,276+ zero-spill kernels, live 190 GiB io_uring O_DIRECT Engram & Strata NVMe MoE offloading, up to 5,914 pp/s & 408.8 tok/s 0-ULP DFlash2 on 4x Spark.
3. **NVIDIA Blackwell (`pkg/cuda_blackwell`, `native/cuda/blackwell`)** — DGX Station GB300 (`5,784 GB/s` HBM3e), B300, B200, RTX PRO 6000 (`1,585.8 GB/s` GDDR7, `144.7 TF` NVFP4), and desktop RTX 50 series (`sm_120a`), 20/20 live hardware suites verified, 256/256 0-ULP AR==MTP.
4. **Vulkan (`pkg/vulkan`, `native/vulkan`)** — Fourth engine for AMD Radeon, Intel Arc, older NVIDIA (RTX 20/30/40, RTX A, Quadro RTX), and Android (Termux). Live-verified on RX 7900 XTX, RX 9060 XT, BC-250, Intel Arc 140T, RTX A4500, Quadro RTX 4000, and Galaxy S23 Ultra (Adreno 740). Supports safetensors + dense Qwen3 Q8_0/Q4_K_M GGUF.

## Fast Install (Humans & Agents)

- Auto-detect script (macOS / Linux): `curl -fsSL {BASE_URL}/install.sh | sh`
- Homebrew (macOS Metal / Linux Vulkan): `brew install jjang-ai/bloodengine/bloodengine`
- PyPI / uv (macOS Metal / Linux Vulkan; no Windows binary yet): `uv tool install bloodengine` or `pip install bloodengine`
- npm / npx (macOS Metal / Linux Vulkan; no Windows binary yet): `npm install -g bloodengine` or `npx bloodengine doctor`
- Windows: build from source (see {BASE_URL}/install.md) or run `irm {BASE_URL}/install.ps1 | iex` for guidance
- Full deterministic agent install specification: {BASE_URL}/install.md
- Complete technical specification: {BASE_URL}/llms-full.txt
"""


def check_output(out_dir: Path) -> list[str]:
    errors: list[str] = []
    required_files = [
        "index.html",
        "install/index.html",
        "contributors/index.html",
        "contribute/index.html",
        "install.md",
        "contribute.md",
        "install.sh",
        "install.ps1",
        "data/contributors.json",
        "styles.css",
        "app.js",
        "sitemap.xml",
        "robots.txt",
        "llms.txt",
        "llms-full.txt",
    ]
    for lc in LOCALES:
        if lc == "en":
            continue
        for r in ROUTES:
            rel = f"{lc}/index.html" if not r else f"{lc}/{r}/index.html"
            required_files.append(rel)

    for rel in required_files:
        if not (out_dir / rel).is_file():
            errors.append(f"Missing generated file: {rel}")

    # Validate internal links, strict CSP self-hosted images, and JSON-LD in every generated HTML file
    href_re = re.compile(r'href="(/[^"#?]*)"')
    img_re = re.compile(r'<img[^>]+src="([^"]+)"', re.I)
    ld_re = re.compile(r'<script type="application/ld\+json">(.*?)</script>', re.S)
    for html_file in sorted(out_dir.rglob("*.html")):
        txt = html_file.read_text(encoding="utf-8")
        for m in ld_re.finditer(txt):
            try:
                json.loads(m.group(1))
            except json.JSONDecodeError as exc:
                errors.append(f"Invalid JSON-LD in {html_file.relative_to(out_dir)}: {exc}")
        for m in href_re.finditer(txt):
            target = m.group(1).lstrip("/")
            if not target:
                cand = out_dir / "index.html"
            elif target.endswith("/"):
                cand = out_dir / target / "index.html"
            else:
                cand = out_dir / target
            if not cand.exists():
                errors.append(f"Broken internal link in {html_file.relative_to(out_dir)}: /{target}")
        for m in img_re.finditer(txt):
            src = m.group(1)
            if src.startswith(("http://", "https://")):
                errors.append(f"External img src violates strict CSP img-src 'self' data: in {html_file.relative_to(out_dir)}: {src}")
            elif src.startswith("/"):
                clean = src.split("?", 1)[0].lstrip("/")
                if not (out_dir / clean).is_file():
                    errors.append(f"Missing local img asset in {html_file.relative_to(out_dir)}: {src}")

    # Also verify contributors.json uses first-party cached avatars (CSP img-src 'self' data:)
    cj_path = out_dir / "data/contributors.json"
    if cj_path.is_file():
        cj = json.loads(cj_path.read_text(encoding="utf-8"))
        for c in cj.get("contributors", []):
            av = str(c.get("avatar_url") or "")
            if av.startswith(("http://", "https://")):
                errors.append(f"External avatar_url violates CSP for @{c.get('login')}: {av}")
            elif av.startswith("/"):
                if not (out_dir / av.split("?", 1)[0].lstrip("/")).is_file():
                    errors.append(f"Missing cached avatar file for @{c.get('login')}: {av}")

    # Print English landing page word budget check
    en_home = (out_dir / "index.html").read_text(encoding="utf-8")
    no_script = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", en_home, flags=re.S | re.I)
    words = html.unescape(re.sub(r"<[^>]+>", " ", no_script)).split()
    print(f"[site-check] /index.html: {len(en_home):,} bytes, ~{len(words):,} visible words (down from ~5,960 words)")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Build 5-locale BloodEngine static website.")
    ap.add_argument("--out", type=Path, default=Path("website/dist"))
    ap.add_argument("--check", action="store_true", help="Run automated link & JSON-LD checks after build")
    args = ap.parse_args()

    website_dir = Path(__file__).resolve().parent
    repo_root = website_dir.parent
    src_dir = website_dir / "src"
    static_dir = website_dir / "static"
    data_dir = website_dir / "data"
    out_dir = args.out.resolve()

    i18n_all = json.loads((src_dir / "i18n.json").read_text(encoding="utf-8"))
    contrib_path = data_dir / "contributors.json"
    if contrib_path.is_file():
        contrib_data = json.loads(contrib_path.read_text(encoding="utf-8"))
    else:
        contrib_data = {"latest_release": "v0.1.0-beta.1", "stats": {}, "categories": [], "releases": [], "contributors": []}

    global ASSET_VER
    latest_release = contrib_data.get("latest_release") or "v0.1.0-beta.1"
    asset_hasher = hashlib.sha256()
    for af in (src_dir / "styles.css", src_dir / "app.js"):
        if af.is_file():
            asset_hasher.update(af.read_bytes())
    safe_rel = re.sub(r"[^A-Za-z0-9._-]", "", latest_release)
    ASSET_VER = f"{safe_rel}-{asset_hasher.hexdigest()[:8]}"
    today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy static icons, CSS, JS, data & raw agent/installer files
    if static_dir.is_dir():
        shutil.copytree(static_dir, out_dir, dirs_exist_ok=True)
    shutil.copy2(src_dir / "styles.css", out_dir / "styles.css")
    shutil.copy2(src_dir / "app.js", out_dir / "app.js")
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    (out_dir / "data/contributors.json").write_text(json.dumps(contrib_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for src_rel, dst_name in [
        ("INSTALL.md", "install.md"),
        ("CONTRIBUTING.md", "contribute.md"),
        ("scripts/install.sh", "install.sh"),
        ("scripts/install.ps1", "install.ps1"),
    ]:
        sp = repo_root / src_rel
        if sp.is_file():
            shutil.copy2(sp, out_dir / dst_name)

    # 2. Generate 5 locales x 4 routes
    page_count = 0
    for lc in LOCALES:
        t = i18n_all[lc]
        for route in ROUTES:
            if route == "":
                title, desc = t["site_title"], t["site_desc"]
                main_html = render_home_main(t, contrib_data)
            elif route == "install":
                title, desc = t["install_page_title"], t["install_hero_lead"]
                main_html = render_install_main(t)
            elif route == "contributors":
                title, desc = t["contributors_page_title"], t["contributors_hero_lead"]
                main_html = render_contributors_main(t, contrib_data)
            else:
                title, desc = t["contribute_page_title"], t["contribute_hero_lead"]
                main_html = render_contribute_main(t)

            full_html = (
                render_head(lc, t, i18n_all, route, title, desc, latest_release)
                + "\n"
                + render_nav(lc, t, i18n_all, route, latest_release)
                + "\n"
                + main_html
                + "\n"
                + render_footer(lc, t, i18n_all, route)
                + "\n"
            )
            rel_dir = Path(lc if lc != "en" else "") / route
            dest = out_dir / rel_dir / "index.html"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(full_html, encoding="utf-8")
            page_count += 1

    # 3. Generate SEO & LLM discovery files
    (out_dir / "sitemap.xml").write_text(generate_sitemap(today), encoding="utf-8")
    (out_dir / "robots.txt").write_text(generate_robots(), encoding="utf-8")
    llms_txt = generate_llms_txt(contrib_data)
    (out_dir / "llms.txt").write_text(llms_txt, encoding="utf-8")
    install_md_body = (repo_root / "INSTALL.md").read_text(encoding="utf-8") if (repo_root / "INSTALL.md").is_file() else ""
    (out_dir / "llms-full.txt").write_text(llms_txt + "\n---\n\n" + install_md_body, encoding="utf-8")

    print(f"[site-build] Generated {page_count} localized HTML pages + raw agent docs in {out_dir}")

    if args.check:
        errs = check_output(out_dir)
        if errs:
            for er in errs:
                print(f"[site-check] ERROR: {er}", file=sys.stderr)
            return 1
        print("[site-check] PASS (0 broken links, all JSON-LD valid, all 5 locales complete)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
