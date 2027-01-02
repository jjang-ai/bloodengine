#!/usr/bin/env node
"use strict";

const { spawn, spawnSync } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");

const PLATFORM_PKGS = {
  "darwin:arm64": "@bloodengine/darwin-arm64",
  "linux:x64": "@bloodengine/linux-x64",
  "linux:arm64": "@bloodengine/linux-arm64",
};

function resolveBinary() {
  const key = `${process.platform}:${process.arch}`;
  const pkgName = PLATFORM_PKGS[key];
  const exe = process.platform === "win32" ? "bloodengine.exe" : "bloodengine";

  if (pkgName) {
    try {
      const pkgJson = require.resolve(`${pkgName}/package.json`);
      const cand = path.join(path.dirname(pkgJson), "bin", exe);
      if (fs.existsSync(cand)) return { bin: cand, root: path.dirname(pkgJson) };
    } catch (_) {}
  }

  const userHome = process.env.BLOODENGINE_HOME || path.join(os.homedir(), ".bloodengine");
  const userBin = path.join(userHome, "bin", exe);
  if (fs.existsSync(userBin)) return { bin: userBin, root: userHome };

  return null;
}

const args = process.argv.slice(2);

if (args[0] === "doctor") {
  const found = resolveBinary();
  console.log(`BloodEngine npm launcher (${process.platform}/${process.arch})`);
  console.log(`Binary     : ${found ? found.bin : "not installed yet"}`);
  console.log("Install    : https://bloodengine.ai/install.md");
  console.log("Contribute : https://bloodengine.ai/contribute.md");
  if (found) {
    const res = spawnSync(found.bin, ["discover"], { stdio: "inherit" });
    process.exit(res.status ?? 0);
  }
  process.exit(0);
}

const found = resolveBinary();
if (!found) {
  console.error(
    `[bloodengine] No prebuilt binary found for ${process.platform}/${process.arch}.\n` +
      "  Run the auto-detect installer: curl -fsSL https://bloodengine.ai/install.sh | sh\n" +
      "  Or see platform steps:         https://bloodengine.ai/install.md"
  );
  process.exit(1);
}

if (process.platform !== "win32") {
  try {
    fs.accessSync(found.bin, fs.constants.X_OK);
  } catch (_) {
    try { fs.chmodSync(found.bin, 0o755); } catch (_) {}
  }
}

const env = { ...process.env };
const metallibDir = path.join(found.root, "metallib");
if (fs.existsSync(metallibDir) && !env.BLOODENGINE_AOT_DIR) {
  env.BLOODENGINE_AOT_DIR = metallibDir;
}

const child = spawn(found.bin, args, { stdio: "inherit", env });
// A stop signal to this process must reach the engine. Ctrl-C reaches it twice, and the first one ends it.
const signals = ["SIGTERM", "SIGHUP", "SIGINT"];
for (const sig of signals) process.on(sig, () => child.kill(sig));
child.on("error", (err) => {
  console.error(`[bloodengine] ${err.message}`);
  process.exit(1);
});
child.on("exit", (code, sig) => {
  if (!sig) process.exit(code ?? 1);
  // End by the same signal, so the caller sees a stop and not a crash.
  for (const s of signals) process.removeAllListeners(s);
  process.kill(process.pid, sig);
});
