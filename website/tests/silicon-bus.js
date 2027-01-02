// Run in the homepage console with motion enabled. Watch one complete rotation.
(async () => {
  await document.fonts.ready;
  const hud = document.querySelector(".hero-hud");
  const bus = hud.querySelector('[data-hud-tab="bus"]');
  bus.click();
  const initial = hud.getBoundingClientRect();
  const lanes = new Set();
  const deadline = performance.now() + 15000;
  while (lanes.size < 4 && performance.now() < deadline) {
    const heads = [...hud.querySelectorAll(".hud-stream-head")]
      .filter(el => getComputedStyle(el).visibility === "visible");
    if (heads.length !== 1) throw new Error("Expected one visible reading");
    const lane = heads[0].innerText;
    if (lanes.has(lane)) {
      await new Promise(resolve => setTimeout(resolve, 100));
      continue;
    }
    lanes.add(lane);
    for (const tab of hud.querySelectorAll("[data-hud-tab]")) {
      tab.click();
      const rect = hud.getBoundingClientRect();
      if (rect.width !== initial.width || rect.height !== initial.height || rect.top !== initial.top) {
        throw new Error("HUD moved or resized on " + tab.textContent);
      }
    }
    bus.click();
  }
  if (lanes.size !== 4) throw new Error("Expected all four engine readings");
  console.log("Stable across all four readings and three tabs");
})();
