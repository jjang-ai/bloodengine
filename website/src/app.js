/* BloodEngine — Industrial Silicon Motion, Interactive Hardware Picker & Dynamic Contributors Engine (v4) */
(function () {
  "use strict";

  const DOC_LANG = document.documentElement.getAttribute("data-lang") || "en";
  const reducedMotion = () =>
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ========================================================================
     1. Mobile Drawer & Scroll Laser
     ======================================================================== */
  const menuBtn = document.getElementById("mobile-menu-btn");
  const drawer = document.getElementById("mobile-drawer");
  let menuOpen = false;

  function setDrawer(open) {
    if (!menuBtn || !drawer || open === menuOpen) return;
    menuOpen = open;
    drawer.classList.toggle("open", open);
    drawer.setAttribute("aria-hidden", open ? "false" : "true");
    menuBtn.setAttribute("aria-expanded", open ? "true" : "false");
    document.body.style.overflow = open ? "hidden" : "";
  }
  if (menuBtn && drawer) {
    menuBtn.addEventListener("click", () => setDrawer(!menuOpen));
    drawer.querySelectorAll("a").forEach((a) => a.addEventListener("click", () => setDrawer(false)));
    window.addEventListener("keydown", (e) => { if (e.key === "Escape" && menuOpen) setDrawer(false); });
    window.addEventListener("resize", () => { if (menuOpen && window.innerWidth > 1080) setDrawer(false); }, { passive: true });
  }

  const laser = document.getElementById("scroll-laser");
  function onScroll() {
    const h = document.documentElement.scrollHeight - window.innerHeight;
    const p = h > 0 ? Math.min(1, Math.max(0, window.scrollY / h)) : 0;
    if (laser) laser.style.transform = `scaleX(${p.toFixed(4)})`;
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  /* Cursor spotlight on machined plates */
  if (window.matchMedia("(pointer: fine)").matches && !reducedMotion()) {
    document.querySelectorAll(".plate").forEach((el) => {
      el.addEventListener("pointermove", (e) => {
        const r = el.getBoundingClientRect();
        el.style.setProperty("--mx", `${(e.clientX - r.left).toFixed(0)}px`);
        el.style.setProperty("--my", `${(e.clientY - r.top).toFixed(0)}px`);
      });
    });
  }

  /* Scroll Reveal */
  const reveals = document.querySelectorAll(".reveal");
  if ("IntersectionObserver" in window && !reducedMotion()) {
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); }
      });
    }, { threshold: 0.06 });
    reveals.forEach((el) => io.observe(el));
  } else {
    reveals.forEach((el) => el.classList.add("in"));
  }

  /* Widest-label Zero-CLS Copy Buttons */
  function bindCopyButtons(root) {
    (root || document).querySelectorAll("[data-copy-target], [data-copy-text]").forEach((btn) => {
      if (btn.dataset.copyBound) return;
      btn.dataset.copyBound = "1";
      btn.addEventListener("click", async () => {
        let text = btn.getAttribute("data-copy-text") || "";
        const targetId = btn.getAttribute("data-copy-target");
        if (targetId) {
          const el = document.getElementById(targetId);
          if (el) text = el.textContent.trim();
        }
        if (!text) return;
        try {
          await navigator.clipboard.writeText(text);
        } catch (_) {
          const ta = document.createElement("textarea");
          ta.value = text;
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          document.body.removeChild(ta);
        }
        btn.classList.add("is-copied");
        setTimeout(() => btn.classList.remove("is-copied"), 1600);
      });
    });
  }
  bindCopyButtons(document);

  /* ========================================================================
     2. Hero 60fps 3D Perspective Silicon Wavefield + Arterial Packet Streams
     ======================================================================== */
  const canvas = document.getElementById("hero-canvas");
  if (canvas && !reducedMotion()) {
    const ctx = canvas.getContext("2d");
    let w = 0, h = 0, dpr = 1, t = 0, raf = null, active = true;
    const pointer = { x: 0.5, y: 0.5, tx: 0.5, ty: 0.5 };
    let packets = [];

    function initCanvas() {
      const rect = canvas.parentElement.getBoundingClientRect();
      w = rect.width;
      h = rect.height;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(1, Math.floor(w * dpr));
      canvas.height = Math.max(1, Math.floor(h * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const nPackets = w < 640 ? 16 : 30;
      packets = Array.from({ length: nPackets }, (_, i) => ({
        x: Math.random() * w,
        lane: i % 10,
        speed: 1.3 + Math.random() * 2.5,
        len: 30 + Math.random() * 72,
        kind: i % 4,
      }));
    }

    function renderCanvas() {
      if (!active) return;
      t += 0.015;
      pointer.x += (pointer.tx - pointer.x) * 0.05;
      pointer.y += (pointer.ty - pointer.y) * 0.05;
      ctx.clearRect(0, 0, w, h);

      const cols = w < 640 ? 12 : 24;
      const rows = 10;
      const horizonY = h * 0.2;
      const spanY = h * 0.84;

      ctx.lineWidth = 1;
      for (let r = 0; r < rows; r++) {
        const v = r / (rows - 1);
        const depth = Math.pow(v, 1.45);
        const yBase = horizonY + depth * spanY;
        ctx.beginPath();
        for (let c = 0; c <= cols; c++) {
          const u = c / cols;
          const spread = 0.65 + depth * 0.85;
          const x = w * 0.5 + (u - 0.5) * w * spread + (pointer.x - 0.5) * 38 * depth;
          const wave =
            Math.sin(u * 7.2 + t * 1.4 + r * 0.55) * (8 + depth * 16) +
            Math.cos(u * 12.5 - t * 0.85 + r) * (3.5 + depth * 5);
          const y = yBase + wave + (pointer.y - 0.5) * 24 * depth;
          if (c === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = r % 3 === 0 ? "#ff1e42" : "rgba(255,255,255,0.032)";
        ctx.globalAlpha = r % 3 === 0 ? 0.14 + depth * 0.18 : 0.7;
        ctx.stroke();
      }

      const palette = ["#ff1e42", "#22d3ee", "#10f5a0", "#ffb020"];
      for (let i = 0; i < packets.length; i++) {
        const p = packets[i];
        p.x += p.speed;
        if (p.x - p.len > w + 30) p.x = -p.len - Math.random() * 140;
        const py = h * (0.14 + ((p.lane + 0.5) / 10) * 0.76) + Math.sin(p.x * 0.008 + t * 1.5 + p.lane) * 12;
        const col = palette[p.kind];
        const grad = ctx.createLinearGradient(p.x - p.len, py, p.x, py);
        grad.addColorStop(0, "transparent");
        grad.addColorStop(0.75, col);
        grad.addColorStop(1, "#ffffff");
        ctx.globalAlpha = p.kind === 0 ? 0.65 : 0.42;
        ctx.strokeStyle = grad;
        ctx.lineWidth = p.kind === 0 ? 2 : 1.4;
        ctx.beginPath();
        ctx.moveTo(p.x - p.len, py);
        ctx.lineTo(p.x, py);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
      raf = requestAnimationFrame(renderCanvas);
    }

    const hero = document.getElementById("top");
    if (hero) {
      hero.addEventListener("pointermove", (e) => {
        const r = hero.getBoundingClientRect();
        pointer.tx = (e.clientX - r.left) / Math.max(1, r.width);
        pointer.ty = (e.clientY - r.top) / Math.max(1, r.height);
      });
    }
    if ("IntersectionObserver" in window) {
      new IntersectionObserver((entries) => {
        const vis = entries[0] && entries[0].isIntersecting;
        if (vis && !active) { active = true; renderCanvas(); }
        else if (!vis && active) { active = false; if (raf) cancelAnimationFrame(raf); }
      }, { threshold: 0.02 }).observe(canvas);
    }
    window.addEventListener("resize", initCanvas, { passive: true });
    initCanvas();
    renderCanvas();
  }

  /* ========================================================================
     3. Hero 4-Engine Bus HUD Tabs, Oscilloscope & Live Verified Ticker
     ======================================================================== */
  document.querySelectorAll("[data-hud-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-hud-tab");
      document.querySelectorAll("[data-hud-tab]").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll("[data-hud-panel]").forEach((p) => {
        p.classList.toggle("active", p.getAttribute("data-hud-panel") === target);
      });
    });
  });

  const hudWave = document.getElementById("hud-wave");
  if (hudWave && !reducedMotion()) {
    let phase = 0;
    function animWave() {
      phase += 0.085;
      let d = "M 14 212";
      for (let x = 22; x <= 486; x += 12) {
        const env = Math.sin(((x - 14) / 472) * Math.PI);
        const y = 210 - (Math.sin(x * 0.055 - phase) * 8 + Math.cos(x * 0.13 + phase * 1.4) * 4.5) * env;
        d += ` L ${x} ${y.toFixed(1)}`;
      }
      hudWave.setAttribute("d", d);
      requestAnimationFrame(animWave);
    }
    animWave();
  }

  const hudStream = document.getElementById("hud-stream-tokens");
  const hudLaneEl = document.getElementById("hud-lane");
  const hudParityEl = document.getElementById("hud-parity");
  if (hudStream) {
    const cycles = [
      {
        lane: "4x DGX Spark (Switchless RoCEv2)",
        parity: "5,914 pp/s / 408.8 tok/s DFlash2",
        toks: [["TP4", "acc"], ["RoCEv2", "acc"], ["JANGH2", "acc"], ["NVFP4", "acc"], ["0-ULP", "bon"], ["switch", "rej"]],
      },
      {
        lane: "Apple M5 Max + M1-M4 Metal Parity",
        parity: "12,606 pp/s / 0.67 ms AOT",
        toks: [["M5-NAX", "acc"], ["M1-M4", "acc"], ["EXL3-412GB/s", "acc"], ["Q8-KV", "acc"], ["444-PASS", "bon"], ["jit", "rej"]],
      },
      {
        lane: "Blackwell GB300 & RTX PRO 6000 / 5090",
        parity: "5,784 / 1,586 GB/s (88.5%)",
        toks: [["GB300", "acc"], ["PRO-6000", "acc"], ["RTX-50", "acc"], ["OMMA.SF", "acc"], ["256/256", "bon"], ["spill", "rej"]],
      },
      {
        lane: "Vulkan 4th Engine (AMD / Intel / NV / Android)",
        parity: "RX 9060 XT / Arc 140T / S23 Ultra",
        toks: [["RX-7900XTX", "acc"], ["Arc-140T", "acc"], ["A4500", "acc"], ["S23-Ultra", "acc"], ["Q4_K_M", "bon"], ["llvmpipe", "rej"]],
      },
    ];
    let idx = 0;
    function tickHud() {
      const c = cycles[idx++ % cycles.length];
      if (hudLaneEl) hudLaneEl.textContent = c.lane;
      if (hudParityEl) hudParityEl.textContent = c.parity;
      hudStream.innerHTML = c.toks
        .map(([w, k]) => `<span class="htok htok--${k}">${k === "bon" ? "+ " : ""}${w}</span>`)
        .join("");
    }
    tickHud();
    if (!reducedMotion()) setInterval(tickHud, 3000);
  }

  /* ========================================================================
     4. INTERACTIVE HARDWARE PICKER TOOL (WebGPU + WebGL + UA Auto-Detection)
     ======================================================================== */
  const HW_PROFILES = {
    "apple-m5": {
      label: "Apple M5 (Max / Pro / Ultra)",
      dot: "mint",
      status: "Full Metal 4 NAX + Metal 3 parity, 0.67 ms AOT startup, INT8 KV default, 10M context.",
      model: "Qwen3-1.7B-Q8_0.gguf (1.8 GB) or Qwen4-35B-A3B-JANGHT2.3",
      receipt: "Qwen4-35B: 5,596 pp/s, 112.6 AR, 202.6 DFlash2 · MiniCPM5: 12,606 pp/s",
      jobs: ["A4", "M3", "M6", "A5"],
      cmds: {
        script: "curl -fsSL https://bloodengine.ai/install.sh | sh\nexport PATH=\"$HOME/.bloodengine/bin:$PATH\"\nbloodengine discover",
        brew: "brew install jjang-ai/bloodengine/bloodengine\nbloodengine discover",
        pypi: "uv tool install bloodengine   # or: pip install bloodengine\nbloodengine discover",
        npm: "npm install -g bloodengine\nbloodengine discover",
        source: "curl -fsSL https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.sh | sh -s -- --version 0.0.30\nexport PATH=\"$HOME/.blood/bin:$PATH\"\ngit clone https://github.com/jjang-ai/bloodengine.git && cd bloodengine\nblood build bloodengine.cli.main -o ./bloodengine\n./scripts/build_metal_lib.sh --with-aot\n./bloodengine serve --model /path/to/Qwen3-1.7B-Q8_0.gguf --port 8080",
      },
    },
    "apple-m1-m4": {
      label: "Apple M1 / M2 / M3 / M4",
      dot: "mint",
      status: "Full Metal 3 acceleration verified (latest report: M2 Pro 16 GB #235). Use --max-batch 1 --max-context 4096 on <=32 GB Macs.",
      model: "Qwen3-1.7B-Q8_0.gguf (1.8 GB · Qwen/Qwen3-1.7B-GGUF)",
      receipt: "Gemma-4-26B MXFP4: 132.5 tok/s · Qwen3-VL-2B: 390.9 tok/s · M3 Q8_0 Direct-X +17.5%",
      jobs: ["A4", "T6", "M3", "X11"],
      cmds: {
        script: "curl -fsSL https://bloodengine.ai/install.sh | sh\nexport PATH=\"$HOME/.bloodengine/bin:$PATH\"\nbloodengine discover",
        brew: "brew install jjang-ai/bloodengine/bloodengine\nbloodengine discover",
        pypi: "uv tool install bloodengine\nbloodengine discover",
        npm: "npm install -g bloodengine\nbloodengine discover",
        source: "curl -fsSL https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.sh | sh -s -- --version 0.0.30\nexport PATH=\"$HOME/.blood/bin:$PATH\"\ngit clone https://github.com/jjang-ai/bloodengine.git && cd bloodengine\nblood build bloodengine.cli.main -o ./bloodengine\n./scripts/build_metal_lib.sh\n./bloodengine serve --model /path/to/Qwen3-1.7B-Q8_0.gguf --max-batch 1 --max-context 4096 --port 8080",
      },
    },
    "dgx-spark": {
      label: "NVIDIA DGX Spark (1x-4x GB10)",
      dot: "cyan",
      status: "Full 1x/2x/3x/4x switchless RoCEv2 cluster, 8,276+ zero-spill kernels, io_uring O_DIRECT SSD Engram & Strata.",
      model: "Qwen3-1.7B-Q8_0.gguf (smoke) or Qwen4-35B-A3B / DeepSeek-V4.1 / Hy4.1",
      receipt: "4x 30B: 5,914 pp/s & 408.8 tok/s DFlash2 · 2x Hy4.1: 95.3 tok/s · 1x Qwen4: 75.6 tok/s",
      jobs: ["A4", "T8", "M1", "M7", "N4"],
      cmds: {
        script: "curl -fsSL https://bloodengine.ai/install.sh | sh\nexport PATH=\"$HOME/.bloodengine/bin:$PATH\"\nbloodengine discover",
        brew: "# No prebuilt CUDA Spark bottle yet: use the shell script (builds from source):\ncurl -fsSL https://bloodengine.ai/install.sh | sh\nexport PATH=\"$HOME/.bloodengine/bin:$PATH\"",
        pypi: "# No prebuilt CUDA Spark wheel yet: use the shell script (builds from source):\ncurl -fsSL https://bloodengine.ai/install.sh | sh\nexport PATH=\"$HOME/.bloodengine/bin:$PATH\"",
        npm: "# No prebuilt CUDA Spark npm package yet: use the shell script (builds from source):\ncurl -fsSL https://bloodengine.ai/install.sh | sh\nexport PATH=\"$HOME/.bloodengine/bin:$PATH\"",
        source: "curl -fsSL https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.sh | sh -s -- --version 0.0.30\nexport PATH=\"$HOME/.blood/bin:$PATH\"\ngit clone https://github.com/jjang-ai/bloodengine.git && cd bloodengine\nblood build bloodengine.cli.main -o ./bloodengine\ncmake -S native/cuda -B native/cuda/build -DBE_SPARK_ARCHS=121a -DBE_BUILD_BLACKWELL=OFF\ncmake --build native/cuda/build -j\n./bloodengine serve --model /path/to/model --max-context 32768 --port 8080",
      },
    },
    "blackwell-rtx": {
      label: "RTX 50 Series & RTX PRO 6000",
      dot: "hot",
      status: "Live-verified on RTX PRO 6000 (96 GB), RTX 5090, 5080, 5070 Ti, 5060 Ti & 5080 Laptop (Linux, WSL2, and native Windows 11, CUDA 13).",
      model: "Qwen3-1.7B-Q8_0.gguf (smoke) or Qwen4-35B-A3B (~2b EXL3 fits 16 GB @ ~84 tok/s, #241)",
      receipt: "RTX PRO 6000: 1,585.8 GB/s (88.5% peak), 144.7 TF NVFP4, 256/256 0-ULP AR==MTP",
      jobs: ["A4", "M9", "N2", "X3"],
      cmds: {
        script: "curl -fsSL https://bloodengine.ai/install.sh | sh\nexport PATH=\"$HOME/.bloodengine/bin:$PATH\"\nbloodengine discover",
        brew: "# No prebuilt CUDA Blackwell bottle yet: use the shell script (builds from source):\ncurl -fsSL https://bloodengine.ai/install.sh | sh\nexport PATH=\"$HOME/.bloodengine/bin:$PATH\"",
        pypi: "# No prebuilt CUDA Blackwell wheel yet: use the shell script (builds from source):\ncurl -fsSL https://bloodengine.ai/install.sh | sh\nexport PATH=\"$HOME/.bloodengine/bin:$PATH\"",
        npm: "# No prebuilt CUDA Blackwell npm package yet: use the shell script (builds from source):\ncurl -fsSL https://bloodengine.ai/install.sh | sh\nexport PATH=\"$HOME/.bloodengine/bin:$PATH\"",
        source: "curl -fsSL https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.sh | sh -s -- --version 0.0.30\nexport PATH=\"$HOME/.blood/bin:$PATH\"\ngit clone https://github.com/jjang-ai/bloodengine.git && cd bloodengine\nblood build bloodengine.cli.main -o ./bloodengine\ncmake -S native/cuda -B native/cuda/build -DBE_SPARK_ARCHS=120a -DBE_BLACKWELL_ARCHS=120a\ncmake --build native/cuda/build -j\n./bloodengine serve --model /path/to/model --max-batch 1 --max-context 4096 --port 8080",
      },
    },
    "blackwell-dc": {
      label: "DGX Station GB300 / B200 / B300",
      dot: "hot",
      status: "20/20 Blackwell sm_103a kernel subsystems verified live on GB300; full end-to-end checkpoint runs open in job N3.",
      model: "Qwen3-1.7B-Q8_0.gguf (first smoke), then large HBM3e + Grace C2C checkpoints",
      receipt: "GB300 HBM3e: 5,784 GB/s BF16 GEMV · 119.4 us 2,048-route MoE · 256/256 0-ULP",
      jobs: ["N3", "A4", "N2"],
      cmds: {
        script: "curl -fsSL https://bloodengine.ai/install.sh | sh -s -- --backend cuda-blackwell\nexport PATH=\"$HOME/.bloodengine/bin:$PATH\"\nbloodengine discover",
        brew: "# No prebuilt CUDA Blackwell bottle yet: use the shell script (builds from source):\ncurl -fsSL https://bloodengine.ai/install.sh | sh -s -- --backend cuda-blackwell\nexport PATH=\"$HOME/.bloodengine/bin:$PATH\"",
        pypi: "# No prebuilt CUDA Blackwell wheel yet: use the shell script (builds from source):\ncurl -fsSL https://bloodengine.ai/install.sh | sh -s -- --backend cuda-blackwell\nexport PATH=\"$HOME/.bloodengine/bin:$PATH\"",
        npm: "# No prebuilt CUDA Blackwell npm package yet: use the shell script (builds from source):\ncurl -fsSL https://bloodengine.ai/install.sh | sh -s -- --backend cuda-blackwell\nexport PATH=\"$HOME/.bloodengine/bin:$PATH\"",
        source: "curl -fsSL https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.sh | sh -s -- --version 0.0.30\nexport PATH=\"$HOME/.blood/bin:$PATH\"\ngit clone https://github.com/jjang-ai/bloodengine.git && cd bloodengine\nblood build bloodengine.cli.main -o ./bloodengine\ncmake -S native/cuda -B native/cuda/build -DBE_SPARK_ARCHS=103a -DBE_BLACKWELL_ARCHS=103a\ncmake --build native/cuda/build -j\n./bloodengine discover && ./bloodengine selftest",
      },
    },
    "amd-vulkan": {
      label: "AMD Radeon (Vulkan)",
      dot: "amb",
      status: "4th engine live on RX 7900 XTX, RX 9060 XT, and BC-250! Exact output on safetensors + Qwen3 Q8_0/Q4_K_M GGUF; V5 speedups active.",
      model: "Qwen3-0.6B-Q8_0.gguf (0.6 GB · Qwen/Qwen3-0.6B-GGUF)",
      receipt: "Verified exact words on RX 7900 XTX (Win11 #178), RX 9060 XT (#255), BC-250 (Linux #157)",
      jobs: ["V9", "V5", "V6", "V4", "X10"],
      cmds: {
        script: "curl -fsSL https://bloodengine.ai/install.sh | sh -s -- --backend vulkan\nexport PATH=\"$HOME/.bloodengine/bin:$PATH\"\nbloodengine discover",
        brew: "brew install jjang-ai/bloodengine/bloodengine\nbloodengine discover",
        pypi: "pip install bloodengine\nbloodengine discover",
        npm: "npm install -g bloodengine\nbloodengine discover",
        source: "sudo apt install -y git curl clang cmake g++ glslang-tools spirv-tools vulkan-tools mesa-vulkan-drivers\ncurl -fsSL https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.sh | sh -s -- --version 0.0.30\nexport PATH=\"$HOME/.blood/bin:$PATH\"\ngit clone https://github.com/jjang-ai/bloodengine.git && cd bloodengine\nblood build bloodengine.cli.main -o ./bloodengine\ncmake -S native/vulkan -B native/vulkan/build && cmake --build native/vulkan/build -j\n./bloodengine serve --backend vulkan --model /path/to/Qwen3-0.6B-Q8_0.gguf --max-batch 1 --max-context 4096 --port 8080",
      },
    },
    "intel-vulkan": {
      label: "Intel Arc (Vulkan)",
      dot: "amb",
      status: "Live-verified on Intel Arc 140T (Arrow Lake-P, Linux #201) including Qwen3-1.7B server checks. Discrete Arc card reports welcome!",
      model: "Qwen3-0.6B-Q8_0.gguf (0.6 GB · Qwen/Qwen3-0.6B-GGUF)",
      receipt: "Intel Arc 140T: all Vulkan ops & Qwen2/Qwen3 server checks PASS (#201, #234)",
      jobs: ["V9", "V5", "V6", "V4"],
      cmds: {
        script: "curl -fsSL https://bloodengine.ai/install.sh | sh -s -- --backend vulkan\nexport PATH=\"$HOME/.bloodengine/bin:$PATH\"\nbloodengine discover",
        brew: "brew install jjang-ai/bloodengine/bloodengine\nbloodengine discover",
        pypi: "pip install bloodengine\nbloodengine discover",
        npm: "npm install -g bloodengine\nbloodengine discover",
        source: "sudo apt install -y git curl clang cmake g++ glslang-tools spirv-tools vulkan-tools mesa-vulkan-drivers\ncurl -fsSL https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.sh | sh -s -- --version 0.0.30\nexport PATH=\"$HOME/.blood/bin:$PATH\"\ngit clone https://github.com/jjang-ai/bloodengine.git && cd bloodengine\nblood build bloodengine.cli.main -o ./bloodengine\ncmake -S native/vulkan -B native/vulkan/build && cmake --build native/vulkan/build -j\nBE_VULKAN_CPU_ONLY=0 BE_VULKAN_DEVICE=0 native/vulkan/build/be_vulkan_ops_test",
      },
    },
    "nvidia-vulkan": {
      label: "Older NVIDIA (RTX 20/30/40 / A / Quadro)",
      dot: "amb",
      status: "Runs through the Vulkan engine (CUDA backend targets Blackwell sm_100-121). Live-verified on RTX A4500 (#157) & Quadro RTX 4000 (#198).",
      model: "Qwen3-0.6B-Q8_0.gguf (0.6 GB · Qwen/Qwen3-0.6B-GGUF)",
      receipt: "RTX A4500 (Linux) & Quadro RTX 4000 (Win11): 100% Vulkan shader & model checks PASS",
      jobs: ["V9", "V5", "V6", "V4"],
      cmds: {
        script: "curl -fsSL https://bloodengine.ai/install.sh | sh -s -- --backend vulkan\nexport PATH=\"$HOME/.bloodengine/bin:$PATH\"\nbloodengine discover",
        brew: "brew install jjang-ai/bloodengine/bloodengine\nbloodengine discover",
        pypi: "pip install bloodengine\nbloodengine discover",
        npm: "npm install -g bloodengine\nbloodengine discover",
        source: "curl -fsSL https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.sh | sh -s -- --version 0.0.30\nexport PATH=\"$HOME/.blood/bin:$PATH\"\ngit clone https://github.com/jjang-ai/bloodengine.git && cd bloodengine\nblood build bloodengine.cli.main -o ./bloodengine\ncmake -S native/vulkan -B native/vulkan/build && cmake --build native/vulkan/build -j\n./bloodengine serve --backend vulkan --model /path/to/Qwen3-0.6B-Q8_0.gguf --max-batch 1 --max-context 4096 --port 8080",
      },
    },
    "android": {
      label: "Android (Termux / Vulkan)",
      dot: "amb",
      status: "First small model verified on Galaxy S23 Ultra (Adreno 740, Android 16 #242) built via Termux + Vulkan!",
      model: "Qwen3-0.6B-Q8_0.gguf (0.6 GB · Qwen/Qwen3-0.6B-GGUF)",
      receipt: "Galaxy S23 Ultra (Adreno 740): Vulkan checks & Qwen model execution verified (#242/#243)",
      jobs: ["V9", "V4", "V5"],
      cmds: {
        script: "# Run inside Termux on Android (Vulkan source build today):\npkg install -y git clang cmake ninja glslang spirv-tools",
        brew: "# Use Termux pkg on Android (see From Source tab)",
        pypi: "# Use Termux pkg + native/vulkan build on Android (see From Source tab)",
        npm: "# Use Termux pkg + native/vulkan build on Android (see From Source tab)",
        source: "pkg install -y git clang cmake ninja glslang spirv-tools\ngit clone https://github.com/jjang-ai/bloodengine.git && cd bloodengine\ncmake -G Ninja -S native/vulkan -B native/vulkan/build && cmake --build native/vulkan/build -j 4\nBE_VULKAN_CPU_ONLY=0 BE_VULKAN_DEVICE=0 native/vulkan/build/be_vulkan_ops_test",
      },
    },
    "windows-wsl": {
      label: "Windows 11 (Native RTX 50 / Vulkan or WSL2)",
      dot: "cyan",
      status: "No prebuilt Windows binary yet: build from source. Native Windows 11 works for RTX 50 CUDA and Vulkan (RX 7900 XTX, RX 9060 XT, Quadro RTX 4000, RTX 4070 Laptop), or use WSL2 Ubuntu 24.04.",
      model: "Qwen3-0.6B-Q8_0.gguf (Vulkan) or Qwen3-1.7B-Q8_0.gguf (RTX 50)",
      receipt: "RTX 5070 Ti Win11 (#235/#305), RTX 4070 Laptop Vulkan (#290), RX 7900 XTX (#178), RX 9060 XT (#255)",
      jobs: ["X3", "V9", "A4"],
      cmds: {
        script: "# PowerShell helper (probes your GPU and prints exact native Windows / WSL2 steps):\nirm https://bloodengine.ai/install.ps1 | iex",
        brew: "# No native Windows Homebrew package: inside WSL2 Ubuntu 24.04 (Vulkan only):\nbrew install jjang-ai/bloodengine/bloodengine",
        pypi: "# No prebuilt Windows or CUDA wheel yet: build from source (From Source tab) or use install.sh inside WSL2:\ncurl -fsSL https://bloodengine.ai/install.sh | sh\nexport PATH=\"$HOME/.bloodengine/bin:$PATH\"",
        npm: "# No prebuilt Windows npm package yet: inside WSL2 Ubuntu 24.04 (Vulkan only):\nnpm install -g bloodengine",
        source: "# Native Windows 11 Vulkan (x64 Native Tools Command Prompt + Vulkan SDK):\ngit clone https://github.com/jjang-ai/bloodengine.git && cd bloodengine\ncmake -G Ninja -S native/vulkan -B native/vulkan/build -DCMAKE_BUILD_TYPE=Release\ncmake --build native/vulkan/build\nset BE_VULKAN_CPU_ONLY=0 && set BE_VULKAN_DEVICE=0 && native\\vulkan\\build\\be_vulkan_ops_test.exe\n# For native RTX 50 CUDA or bloodengine.exe, see https://bloodengine.ai/install.md",
      },
    },
  };

  const pickerRoot = document.getElementById("hw-picker");
  if (pickerRoot) {
    const qp = new URLSearchParams(window.location.search);
    let currentHw = HW_PROFILES[qp.get("hw")] ? qp.get("hw") : "apple-m5";
    let currentMethod = ["script", "brew", "pypi", "npm", "source"].includes(qp.get("method")) ? qp.get("method") : "script";

    const statusBadge = document.getElementById("picker-detect-status");
    const cmdCode = document.getElementById("picker-cmd-code");
    const fStatus = document.getElementById("pf-status");
    const fModel = document.getElementById("pf-model");
    const fReceipt = document.getElementById("pf-receipt");
    const fJobs = document.getElementById("pf-jobs");

    function syncUrl() {
      try {
        const u = new URL(window.location.href);
        u.searchParams.set("hw", currentHw);
        u.searchParams.set("method", currentMethod);
        history.replaceState(null, "", u.toString());
      } catch (_) {}
    }

    function renderPicker() {
      const p = HW_PROFILES[currentHw] || HW_PROFILES["apple-m5"];
      pickerRoot.querySelectorAll("[data-hw]").forEach((b) => {
        const on = b.getAttribute("data-hw") === currentHw;
        b.classList.toggle("active", on);
        b.setAttribute("aria-pressed", on ? "true" : "false");
      });
      pickerRoot.querySelectorAll("[data-method]").forEach((b) => {
        const on = b.getAttribute("data-method") === currentMethod;
        b.classList.toggle("active", on);
        b.setAttribute("aria-selected", on ? "true" : "false");
      });
      if (cmdCode) cmdCode.textContent = p.cmds[currentMethod] || p.cmds.script;
      if (fStatus) fStatus.textContent = p.status;
      if (fModel) fModel.textContent = p.model;
      if (fReceipt) fReceipt.textContent = p.receipt;
      if (fJobs) {
        fJobs.innerHTML = p.jobs
          .map((j) => `<a class="pf-job-pill" href="https://github.com/jjang-ai/bloodengine/blob/main/docs/ROADMAP.md" target="_blank" rel="noopener noreferrer">${j}</a>`)
          .join("");
      }
    }

    async function autoDetectHardware(updateUrl) {
      const ua = navigator.userAgent || "";
      const plat = (navigator.userAgentData && navigator.userAgentData.platform) || navigator.platform || "";
      let gpuStr = "";

      try {
        if (navigator.gpu) {
          const adapter = await navigator.gpu.requestAdapter();
          if (adapter) {
            const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : null);
            if (info) gpuStr = [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(" ");
          }
        }
      } catch (_) {}

      if (!gpuStr) {
        try {
          const c = document.createElement("canvas");
          const gl = c.getContext("webgl") || c.getContext("experimental-webgl");
          if (gl) {
            const dbg = gl.getExtension("WEBGL_debug_renderer_info");
            if (dbg) gpuStr = String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || "");
          }
        } catch (_) {}
      }

      const blob = `${plat} ${ua} ${gpuStr}`.toLowerCase();
      let picked = "apple-m1-m4";
      let note = gpuStr || plat || "Browser environment";

      if (/android/.test(blob)) {
        picked = "android";
      } else if (/mac|darwin/.test(plat.toLowerCase()) || /mac os x/.test(ua.toLowerCase())) {
        if (/\bm5\b|apple10/.test(blob)) {
          picked = "apple-m5";
          note = "macOS Apple M5";
        } else if (/\bm[1-4]\b/.test(blob)) {
          picked = "apple-m1-m4";
        } else {
          // Browsers mask exact Apple Silicon generation behind generic "apple metal-3"
          picked = "apple-m5";
          note = pickerRoot.dataset.appleNote || "Apple Silicon macOS — M5 & M1-M4 share the universal installer";
        }
      } else if (/win/.test(plat.toLowerCase())) {
        picked = "windows-wsl";
      } else if (/gb10|dgx spark/.test(blob)) {
        picked = "dgx-spark";
      } else if (/gb300|b300|b200/.test(blob)) {
        picked = "blackwell-dc";
      } else if (/rtx\s*50\d0|pro\s*[56]000|blackwell/.test(blob)) {
        picked = "blackwell-rtx";
      } else if (/amd|radeon|rx\s*\d|navi|rdna/.test(blob)) {
        picked = "amd-vulkan";
      } else if (/intel|arc\s|iris|xe/.test(blob)) {
        picked = "intel-vulkan";
      } else if (/nvidia|geforce|quadro|rtx\s*[234]0/.test(blob)) {
        picked = "nvidia-vulkan";
      } else if (/linux/.test(blob)) {
        picked = /aarch64|arm64/.test(blob) ? "dgx-spark" : "amd-vulkan";
      }

      if (!qp.get("hw") || updateUrl) {
        currentHw = picked;
        renderPicker();
        if (updateUrl) syncUrl();
      }
      if (statusBadge) {
        const cleanNote = note.replace(/^ANGLE \((.*)\)$/, "$1").slice(0, 76);
        const appleNote = pickerRoot.dataset.appleNote || "Apple Silicon";
        statusBadge.textContent = (cleanNote === appleNote || cleanNote.startsWith("Apple Silicon")) ? cleanNote : `${HW_PROFILES[currentHw].label} (${cleanNote})`;
      }
    }

    pickerRoot.querySelectorAll("[data-hw]").forEach((btn) => {
      btn.addEventListener("click", () => {
        currentHw = btn.getAttribute("data-hw");
        if (currentHw === "android" && ["brew", "pypi", "npm"].includes(currentMethod)) {
          currentMethod = "source";
        }
        if (statusBadge) statusBadge.textContent = HW_PROFILES[currentHw].label;
        renderPicker();
        syncUrl();
      });
    });
    pickerRoot.querySelectorAll("[data-method]").forEach((btn) => {
      btn.addEventListener("click", () => {
        currentMethod = btn.getAttribute("data-method");
        renderPicker();
        syncUrl();
      });
    });
    const redetectBtn = document.getElementById("picker-redetect");
    if (redetectBtn) redetectBtn.addEventListener("click", () => autoDetectHardware(true));

    renderPicker();
    autoDetectHardware(false);
  }

  /* ========================================================================
     5. Live Silicon Benchmarks Tabs + Show All Toggle
     ======================================================================== */
  document.querySelectorAll("[data-bench-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-bench-tab");
      document.querySelectorAll("[data-bench-tab]").forEach((b) => {
        const on = b === btn;
        b.classList.toggle("active", on);
        b.setAttribute("aria-selected", on ? "true" : "false");
      });
      document.querySelectorAll("[data-bench-panel]").forEach((p) => {
        p.classList.toggle("active", p.getAttribute("data-bench-panel") === target);
      });
    });
  });

  document.querySelectorAll("[data-bench-expand]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const panel = btn.closest(".bench-panel");
      if (!panel) return;
      const expanded = panel.classList.toggle("expanded");
      btn.textContent = expanded ? (btn.dataset.lessLabel || "Show summary") : (btn.dataset.moreLabel || "Show all rows");
    });
  });

  /* ========================================================================
     6. Interactive Silicon Lab Tabs (Bit-Packer / Roofline / Cache+SpecDec)
     ======================================================================== */
  document.querySelectorAll("[data-lab-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-lab-tab");
      document.querySelectorAll("[data-lab-tab]").forEach((b) => {
        const on = b === btn;
        b.classList.toggle("active", on);
        b.setAttribute("aria-selected", on ? "true" : "false");
      });
      document.querySelectorAll("[data-lab-panel]").forEach((p) => {
        p.classList.toggle("active", p.getAttribute("data-lab-panel") === target);
      });
    });
  });

  /* Bit-Packer */
  const bitMatrix = document.getElementById("bit-matrix");
  const PACK_SPECS = {
    bf16:   { data: 64, scale: 0, bpp: "2.000 B", ratio: "1.00x", size: "800 GB", kern: "HMMA / NAX / BF12" },
    mxfp8:  { data: 32, scale: 2, bpp: "1.031 B", ratio: "1.94x", size: "412 GB", kern: "QMMA.SF 99.6 TF/s" },
    nvfp4:  { data: 16, scale: 2, bpp: "0.563 B", ratio: "3.56x", size: "225 GB", kern: "OMMA.SF 144.7 TF/s" },
    gguf:   { data: 16, scale: 2, bpp: "0.560 B", ratio: "3.57x", size: "224 GB", kern: "DP4A / BeIqGrids 31x" },
    exl3:   { data: 16, scale: 1, bpp: "0.508 B", ratio: "3.94x", size: "203 GB", kern: "Native GPU MAT_EXL3" },
    jangh:  { data: 8,  scale: 2, bpp: "0.313 B", ratio: "6.40x", size: "125 GB", kern: "H32 NAX / DP4A 55.7/s" },
    janght: { data: 7,  scale: 2, bpp: "0.280 B", ratio: "7.14x", size: "112 GB", kern: "H128 + H32 + MXFP8" },
    bonsai: { data: 7,  scale: 1, bpp: "0.250 B", ratio: "8.00x", size: "100 GB", kern: "FWHT-1024 NAX 4.98x" },
  };
  if (bitMatrix) {
    for (let i = 0; i < 64; i++) {
      const c = document.createElement("div");
      c.className = "bit-cell";
      bitMatrix.appendChild(c);
    }
    const cells = bitMatrix.querySelectorAll(".bit-cell");
    function renderPack(key) {
      const s = PACK_SPECS[key] || PACK_SPECS.janght;
      cells.forEach((cell, idx) => {
        cell.className = "bit-cell " + (idx < s.data ? "data" : idx < s.data + s.scale ? "scale" : "saved");
      });
      const setT = (id, v) => { const e = document.getElementById(id); if (e) e.textContent = v; };
      setT("pk-bpp", s.bpp);
      setT("pk-ratio", s.ratio);
      setT("pk-size", s.size);
      setT("pk-kern", s.kern);
    }
    let locked = false;
    const keys = Object.keys(PACK_SPECS);
    let idx = 6;
    document.querySelectorAll("[data-pack]").forEach((btn) => {
      btn.addEventListener("click", () => {
        locked = true;
        document.querySelectorAll("[data-pack]").forEach((b) => b.classList.toggle("active", b === btn));
        renderPack(btn.getAttribute("data-pack"));
      });
    });
    renderPack("janght");
    if (!reducedMotion()) {
      setInterval(() => {
        if (locked) return;
        idx = (idx + 1) % keys.length;
        const k = keys[idx];
        document.querySelectorAll("[data-pack]").forEach((b) => b.classList.toggle("active", b.getAttribute("data-pack") === k));
        renderPack(k);
      }, 3400);
    }
  }

  /* Roofline Lab (ported from pkg/core/hardware.blood) */
  const PROFILES = [
    { name: "Apple M4 Max",      sub: "Metal 3 · 450 GB/s",   fam: "metal", tp: 1, bw: 450,  bf16: 28,    fp8: 28,    fp4: 28,    bar: 8.0,  mp: "bf16" },
    { name: "Apple M5 Max",      sub: "Metal 4 NAX · 504 GB/s", fam: "metal", tp: 1, bw: 504, bf16: 58,   fp8: 116,   fp4: 116,   bar: 10.0, mp: "fp8" },
    { name: "Apple M5 Ultra",    sub: "Metal 4 NAX · 1 TB/s", fam: "metal", tp: 1, bw: 1000, bf16: 140,   fp8: 280,   fp4: 280,   bar: 26.0, mp: "fp8" },
    { name: "1x DGX Spark GB10", sub: "sm_121a · 235 GB/s",   fam: "spark", tp: 1, bw: 235,  bf16: 124.2, fp8: 247.1, fp4: 493.7, bar: 3.0,  mp: "fp4" },
    { name: "4x DGX Spark GB10", sub: "RoCEv2 TP4 · 940 GB/s", fam: "spark", tp: 4, bw: 235, bf16: 124.2, fp8: 247.1, fp4: 493.7, bar: 3.0,  mp: "fp4" },
    { name: "1x RTX PRO 6000",   sub: "sm_120a · 1,586 GB/s", fam: "bw",    tp: 1, bw: 1586, bf16: 420,   fp8: 840,   fp4: 1680,  bar: 2.5,  mp: "fp4" },
    { name: "DGX Station GB300", sub: "sm_103a · HBM3e",      fam: "bw",    tp: 1, bw: 6100, bf16: 2250,  fp8: 4500,  fp4: 13500, bar: 2.0,  mp: "fp4" },
    { name: "8x NVIDIA B300",    sub: "NVLink 5 · 54.4 TB/s", fam: "bw",    tp: 8, bw: 6800, bf16: 2250,  fp8: 4500,  fp4: 14500, bar: 2.0,  mp: "fp4" },
  ];
  const QUANTS = {
    nvfp4: { bpp: 0.5625, prec: "fp4" }, mxfp4: { bpp: 0.53125, prec: "fp4" },
    janght: { bpp: 0.30, prec: "fp8" },  jangh2: { bpp: 0.3125, prec: "fp8" },
    bonsai: { bpp: 0.25, prec: "fp8" },  exl3: { bpp: 0.508, prec: "fp8" },
    gguf4: { bpp: 0.56, prec: "fp8" },   mxfp8: { bpp: 1.03125, prec: "fp8" },
    bf16: { bpp: 2.0, prec: "bf16" },
  };
  let rfMode = "ar";
  const rfParams = document.getElementById("rf-params");
  const rfQuant = document.getElementById("rf-quant");
  const rfBars = document.getElementById("roofline-bars");

  function calcFloor(p, activeParams, bpp, dPrec, tokens) {
    const activeBytes = activeParams * bpp;
    const flops = 2.0 * activeParams * tokens;
    const cbw = p.bw * p.tp;
    let prec = dPrec;
    if (p.mp === "bf16") prec = "bf16";
    else if (p.mp === "fp8" && prec === "fp4") prec = "fp8";
    const tf = (prec === "fp4" ? p.fp4 : prec === "fp8" ? p.fp8 : p.bf16) * p.tp;
    const bwMs = activeBytes / (cbw * 1e6);
    const cpMs = flops / (tf * 1e9);
    const dpMs = (160 * p.bar) / 1000.0;
    let ms = bwMs, reg = "BW", cls = "rf-reg--bw";
    if (cpMs >= ms) { ms = cpMs; reg = "COMP"; cls = "rf-reg--comp"; }
    if (dpMs > ms)  { ms = dpMs; reg = "DISP"; cls = "rf-reg--disp"; }
    return { tokS: (tokens * 1000.0) / ms, reg, cls, mCrit: Math.round((bpp * tf * 1000.0) / (2.0 * cbw)) };
  }
  function fmtTok(v) {
    if (v >= 1e6) return (v / 1e6).toFixed(2) + "M/s";
    if (v >= 1000) return Math.round(v).toLocaleString("en-US") + "/s";
    return v.toFixed(1) + "/s";
  }
  function renderRoofline() {
    if (!rfBars || !rfParams || !rfQuant) return;
    const paramsB = Number(rfParams.value);
    const q = QUANTS[rfQuant.value] || QUANTS.nvfp4;
    const tokens = rfMode === "prefill" ? 4096 : rfMode === "verify" ? 8 : 1;
    const setT = (id, v) => { const e = document.getElementById(id); if (e) e.textContent = v; };
    setT("rf-params-val", `${paramsB}B`);
    setT("rf-bpp-val", `${q.bpp} B/p`);
    setT("rf-tokens-val", `S = ${tokens}`);

    const rows = PROFILES.map((p) => ({ p, r: calcFloor(p, paramsB * 1e9, q.bpp, q.prec, tokens) }));
    const maxLog = Math.log10(Math.max(...rows.map((x) => x.r.tokS), 10) + 1);
    rfBars.innerHTML = rows.map(({ p, r }) => {
      const pct = Math.max(6, Math.min(100, (Math.log10(r.tokS + 1) / maxLog) * 100));
      return `<div class="rf-row">
        <div><div class="rf-name">${p.name}</div><span class="rf-meta">${p.sub} (M_crit=${r.mCrit})</span></div>
        <div class="rf-track"><div class="rf-fill rf-fill--${p.fam}" style="width:${pct.toFixed(1)}%"></div></div>
        <div class="rf-num">${fmtTok(r.tokS)}</div>
        <div class="rf-reg ${r.cls}">${r.reg}</div>
      </div>`;
    }).join("");

    const gb10 = rows[3].r;
    const xKnee = Math.max(120, Math.min(320, 40 + (Math.log2(Math.max(gb10.mCrit, 2)) / 12) * 340));
    const xOp = 40 + (Math.log2(tokens) / 12) * 350;
    const yOp = xOp < xKnee ? 152 - ((xOp - 40) / (xKnee - 40)) * 110 : 42;
    const setAttr = (id, k, v) => { const e = document.getElementById(id); if (e) e.setAttribute(k, v); };
    setAttr("rf-roof-area", "d", `M40 152 L${xKnee.toFixed(1)} 42 L402 42 L402 152 Z`);
    setAttr("rf-roof-line", "d", `M40 152 L${xKnee.toFixed(1)} 42 L402 42`);
    setAttr("rf-ridge-line", "x1", xKnee.toFixed(1));
    setAttr("rf-ridge-line", "x2", xKnee.toFixed(1));
    setAttr("rf-ridge-txt", "x", (xKnee + 6).toFixed(1));
    setAttr("rf-op-ring", "cx", xOp.toFixed(1));
    setAttr("rf-op-ring", "cy", yOp.toFixed(1));
    setAttr("rf-op-dot", "cx", xOp.toFixed(1));
    setAttr("rf-op-dot", "cy", yOp.toFixed(1));
  }
  if (rfParams && rfQuant) {
    rfParams.addEventListener("input", renderRoofline);
    rfQuant.addEventListener("change", renderRoofline);
    document.querySelectorAll("[data-rf-mode]").forEach((b) => {
      b.addEventListener("click", () => {
        rfMode = b.getAttribute("data-rf-mode");
        document.querySelectorAll("[data-rf-mode]").forEach((x) => x.classList.toggle("active", x === b));
        renderRoofline();
      });
    });
    renderRoofline();
  }

  /* Odd-Boundary Prefix Cache + Rule-0 SpecDec Simulators */
  const tokenStrip = document.getElementById("token-strip");
  let cacheTok = 137;
  function renderCache() {
    if (!tokenStrip) return;
    const hitCount = cacheTok === 32768 ? 16 : cacheTok === 4097 ? 13 : cacheTok === 1025 ? 10 : cacheTok === 317 ? 7 : 5;
    tokenStrip.innerHTML = "";
    for (let i = 0; i < 16; i++) {
      const d = document.createElement("div");
      d.className = "tcell " + (i < hitCount - 1 ? "hit" : i === hitCount - 1 ? "cut" : "sfx");
      tokenStrip.appendChild(d);
    }
    const lbl = document.getElementById("cache-len");
    if (lbl) lbl.textContent = cacheTok === 32768 ? "32,768 (full replay)" : `${cacheTok.toLocaleString("en-US")} (0 pad)`;
  }
  document.querySelectorAll("[data-cache-tok]").forEach((b) => {
    b.addEventListener("click", () => {
      cacheTok = Number(b.getAttribute("data-cache-tok"));
      document.querySelectorAll("[data-cache-tok]").forEach((x) => x.classList.toggle("active", x === b));
      renderCache();
    });
  });
  renderCache();

  const specBox = document.getElementById("spec-tokens");
  let specLane = "DFlash2", specTick = 0;
  const SPEC_META = {
    DFlash2: { depth: 8, acc: 6 },
    DFly2: { depth: 7, acc: 5 },
    DSpark: { depth: 7, acc: 6 },
    MTP: { depth: 5, acc: 4 },
    SAM: { depth: 8, acc: 7 },
  };
  const SPEC_WORDS = ["pub", "fn", "price", "_step", "_floor", "(", "prof", ",", "tp", ")", "->", "Roofline"];
  function renderSpec() {
    if (!specBox) return;
    const m = SPEC_META[specLane] || SPEC_META.DFlash2;
    specBox.innerHTML = "";
    for (let i = 0; i < m.depth; i++) {
      const s = document.createElement("span");
      s.className = "htok " + (i < m.acc ? "htok--acc" : "htok--rej");
      s.textContent = SPEC_WORDS[(i + specTick * 2) % SPEC_WORDS.length];
      specBox.appendChild(s);
    }
    const bon = document.createElement("span");
    bon.className = "htok htok--bon";
    bon.textContent = "+ " + SPEC_WORDS[(m.depth + specTick * 2) % SPEC_WORDS.length];
    specBox.appendChild(bon);
    const dEl = document.getElementById("spec-depth");
    const aEl = document.getElementById("spec-acc");
    if (dEl) dEl.textContent = `D = ${m.depth} (uncapped)`;
    if (aEl) aEl.textContent = `${m.acc} + 1 bonus`;
  }
  document.querySelectorAll("[data-spec-lane]").forEach((b) => {
    b.addEventListener("click", () => {
      specLane = b.getAttribute("data-spec-lane");
      document.querySelectorAll("[data-spec-lane]").forEach((x) => x.classList.toggle("active", x === b));
      renderSpec();
    });
  });
  const specStep = document.getElementById("spec-step-btn");
  if (specStep) specStep.addEventListener("click", () => { specTick++; renderSpec(); });
  renderSpec();

  /* ========================================================================
     7. DYNAMIC RELEASE-TAGGED CONTRIBUTORS ENGINE (/contributors/)
     ======================================================================== */
  const contribApp = document.getElementById("contributors-app");
  if (contribApp) {
    const grid = document.getElementById("contrib-grid");
    const catBar = document.getElementById("contrib-cats");
    const relSel = document.getElementById("contrib-release");
    const sortSel = document.getElementById("contrib-sort");
    const searchInput = document.getElementById("contrib-search");
    const showMoreBtn = document.getElementById("contrib-show-more");
    const emptyMsg = document.getElementById("contrib-empty");
    const detailsLbl = contribApp.dataset.detailsLabel || "PRs & reports";
    const allCatLbl = contribApp.dataset.allCatLabel || "All Categories";

    const esc = (s) =>
      String(s || "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));

    let rawData = null;
    const inlineScript = document.getElementById("contributors-inline-data");
    if (inlineScript) {
      try { rawData = JSON.parse(inlineScript.textContent); } catch (_) {}
    }
    let ci18n = {};
    const i18nScript = document.getElementById("contributors-i18n-data");
    if (i18nScript) {
      try { ci18n = JSON.parse(i18nScript.textContent); } catch (_) {}
    }
    const locCats = ci18n.cats || {};
    const catName = (cid, fallback) => locCats[cid] || fallback || cid;

    const qp = new URLSearchParams(window.location.search);
    let activeCat = qp.get("category") || "all";
    let activeRel = qp.get("release") || "all";
    let activeSort = qp.get("sort") || "top";
    let query = qp.get("q") || "";
    let limit = 24;

    if (searchInput && query) searchInput.value = query;
    if (sortSel) sortSel.value = activeSort;

    function syncContribUrl() {
      try {
        const u = new URL(window.location.href);
        activeCat === "all" ? u.searchParams.delete("category") : u.searchParams.set("category", activeCat);
        activeRel === "all" ? u.searchParams.delete("release") : u.searchParams.set("release", activeRel);
        activeSort === "top" ? u.searchParams.delete("sort") : u.searchParams.set("sort", activeSort);
        query ? u.searchParams.set("q", query) : u.searchParams.delete("q");
        history.replaceState(null, "", u.toString());
      } catch (_) {}
    }

    function renderContributors() {
      if (!rawData || !grid) return;
      const catLabelMap = {};
      const catGroupMap = {};
      (rawData.categories || []).forEach((c) => { catLabelMap[c.id] = catName(c.id, c.label); catGroupMap[c.id] = c.group; });

      // Populate category pills once
      if (catBar && !catBar.dataset.built) {
        catBar.dataset.built = "1";
        const pills = [`<button class="chip-btn ${activeCat === "all" ? "active" : ""}" data-ccat="all">${esc(allCatLbl)} (${rawData.contributors.length})</button>`];
        (rawData.categories || []).forEach((c) => {
          pills.push(`<button class="chip-btn ${activeCat === c.id ? "active" : ""}" data-ccat="${esc(c.id)}">${esc(catName(c.id, c.label))} (${c.count})</button>`);
        });
        catBar.innerHTML = pills.join("");
        catBar.querySelectorAll("[data-ccat]").forEach((b) => {
          b.addEventListener("click", () => {
            activeCat = b.getAttribute("data-ccat");
            limit = 24;
            catBar.querySelectorAll("[data-ccat]").forEach((x) => x.classList.toggle("active", x === b));
            syncContribUrl();
            renderContributors();
          });
        });
      }

      // Populate release selector once
      if (relSel && !relSel.dataset.built) {
        relSel.dataset.built = "1";
        (rawData.releases || []).forEach((r) => {
          const opt = document.createElement("option");
          opt.value = r.tag;
          const rLabel = r.tag === "next" ? (ci18n.upcoming || r.name) : r.name;
          opt.textContent = `${rLabel} (${r.contributor_count})`;
          relSel.appendChild(opt);
        });
        relSel.value = activeRel;
      }

      const qLow = query.trim().toLowerCase();
      let list = (rawData.contributors || []).filter((c) => {
        if (activeCat !== "all" && !(c.categories || []).includes(activeCat)) return false;
        if (activeRel !== "all" && !(c.releases || []).includes(activeRel)) return false;
        if (qLow) {
          const hay = [c.login, c.name, c.summary, ...(c.hardware_chips || []), ...(c.categories || []).map((k) => catLabelMap[k] || k), ...(c.categories || [])].join(" ").toLowerCase();
          if (!hay.includes(qLow)) return false;
        }
        return true;
      });

      list = list.slice();
      if (activeSort === "recent") {
        list.sort((a, b) => (b.latest_date || "").localeCompare(a.latest_date || "") || b.total_contributions - a.total_contributions);
      } else if (activeSort === "az") {
        list.sort((a, b) => (a.name || a.login).localeCompare(b.name || b.login));
      } else {
        list.sort((a, b) => b.total_contributions - a.total_contributions || b.pr_count - a.pr_count || a.login.localeCompare(b.login));
      }

      const shown = list.slice(0, limit);
      if (emptyMsg) emptyMsg.style.display = shown.length ? "none" : "block";
      if (showMoreBtn) showMoreBtn.style.display = list.length > limit ? "inline-flex" : "none";

      const prOne = ci18n.pr_one || "PR";
      const prMany = ci18n.pr_many || "PRs";
      const repOne = ci18n.report_one || "report";
      const repMany = ci18n.report_many || "reports";
      const relMany = ci18n.release_many || "releases";
      const inMain = ci18n.in_main || "in main";
      const issKind = ci18n.issue_kind || "Issue";

      grid.innerHTML = shown.map((c) => {
        const parts = [];
        if (c.pr_count) parts.push(`${c.pr_count} ${c.pr_count === 1 ? prOne : prMany}`);
        if (c.report_count) parts.push(`${c.report_count} ${c.report_count === 1 ? repOne : repMany}`);
        const relSpan = c.release_count > 1 ? `${c.release_count} ${relMany}` : (c.latest_release === "next" ? inMain : c.latest_release);

        const chipTags = (c.hardware_chips || []).slice(0, 4).map((ch) => `<span class="ctag ctag--chip">${esc(ch)}</span>`).join("");
        const catTags = (c.categories || []).map((cid) => {
          const cls = catGroupMap[cid] === "hardware" ? "ctag ctag--hw" : "ctag";
          return `<span class="${cls}">${esc(catLabelMap[cid] || cid)}</span>`;
        }).join("");

        const itemsHtml = (c.items || []).slice(0, 15).map((it) => `
          <li>
            <span class="citem-num">${it.kind === "pr" ? "PR" : esc(issKind)} #${it.number}</span>
            <a href="${esc(it.url)}" target="_blank" rel="noopener noreferrer">${esc(it.title)}</a>
            <span class="citem-rel">${esc(it.release === "next" ? inMain : it.release)}</span>
          </li>`).join("");

        return `<article class="contrib-card plate">
          <div class="contrib-head">
            <div class="contrib-person">
              <img class="contrib-avatar" src="${esc(c.avatar_url)}" alt="${esc(c.login)}" width="42" height="42" loading="lazy">
              <div style="min-width:0">
                <a class="contrib-name" href="${esc(c.profile_url)}" target="_blank" rel="noopener noreferrer">${esc(c.name || c.login)}</a>
                <span class="contrib-handle">@${esc(c.login)}</span>
              </div>
            </div>
            <div class="contrib-counts">
              <span class="contrib-total">${c.total_contributions}x</span>
              <span class="contrib-breakdown">${esc(parts.join(" + "))} (${esc(relSpan)})</span>
            </div>
          </div>
          <p class="contrib-summary">${esc(c.summary)}</p>
          <div class="contrib-tags">${chipTags}${catTags}</div>
          <details class="contrib-details">
            <summary>${esc(detailsLbl)} (${(c.items || []).length})</summary>
            <ul class="contrib-items-list">${itemsHtml}</ul>
          </details>
        </article>`;
      }).join("");
    }

    if (relSel) relSel.addEventListener("change", () => { activeRel = relSel.value; limit = 24; syncContribUrl(); renderContributors(); });
    if (sortSel) sortSel.addEventListener("change", () => { activeSort = sortSel.value; syncContribUrl(); renderContributors(); });
    if (searchInput) searchInput.addEventListener("input", () => { query = searchInput.value; limit = 24; syncContribUrl(); renderContributors(); });
    if (showMoreBtn) showMoreBtn.addEventListener("click", () => { limit += 24; renderContributors(); });

    if (rawData) renderContributors();
    fetch("/data/contributors.json")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => { if (d && d.contributors) { rawData = d; renderContributors(); } })
      .catch(() => {});
  }
})();
