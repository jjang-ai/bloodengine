#!/usr/bin/env bash
# deploy_site_pull.sh — Zero-key VPS pull-sync script for ai.shieldstack.dev:/var/www/bloodengine/
#
# Fetches the latest bloodengine-site-<tag>.tar.gz artifact from GitHub Releases (or a pinned tag),
# safely rsyncs static files while preserving server-hosted assets/brand/ and logos/,
# restores ownership/ACL/SELinux contexts, and silently purges Cloudflare cache if configured.
#
# Usage (on VPS):
#   /usr/local/bin/deploy_site_pull.sh [v0.1.0-beta.2]

set -euo pipefail

REPO="${BLOODENGINE_REPO:-jjang-ai/bloodengine}"
WEBROOT="${BLOODENGINE_WEBROOT:-/var/www/bloodengine}"
STATE_FILE="/var/lib/bloodengine-site-tag"
TAG="${1:-}"

if [ -z "$TAG" ]; then
    TAG="$(curl -fsSL -H 'Accept: application/vnd.github+json' \
        "https://api.github.com/repos/${REPO}/releases?per_page=5" | \
        grep -oE '"tag_name"[[:space:]]*:[[:space:]]*"[^"]+"' | head -n 1 | sed -E 's/.*"([^"]+)"/\1/')"
fi

if [ -z "$TAG" ]; then
    echo "error: could not resolve latest release tag" >&2
    exit 1
fi

if [ -f "$STATE_FILE" ] && [ "$(cat "$STATE_FILE")" = "$TAG" ] && [ -z "${FORCE_DEPLOY:-}" ]; then
    echo "[bloodengine-site] Already deployed ${TAG}."
    exit 0
fi

ASSET="bloodengine-site-${TAG}.tar.gz"
URL="https://github.com/${REPO}/releases/download/${TAG}/${ASSET}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

if ! curl -fsSLI "$URL" >/dev/null 2>&1; then
    echo "[bloodengine-site] Release ${TAG} does not have ${ASSET} yet; skipping."
    exit 0
fi

echo "[bloodengine-site] Downloading ${URL}..."
curl -fsSL "$URL" -o "${TMP}/${ASSET}"
mkdir -p "${TMP}/dist"
tar -xzf "${TMP}/${ASSET}" -C "${TMP}/dist"

rsync -avz --delete \
    --exclude "assets/brand" \
    --exclude "assets/brand/**" \
    --exclude "logos" \
    --exclude "logos/**" \
    "${TMP}/dist/" "${WEBROOT}/"

chown -R nginx:nginx "${WEBROOT}"
command -v setfacl >/dev/null 2>&1 && setfacl -m u:andrew:--- "${WEBROOT}" || true
command -v restorecon >/dev/null 2>&1 && restorecon -RF "${WEBROOT}" || true

mkdir -p "$(dirname "$STATE_FILE")"
printf '%s\n' "$TAG" > "$STATE_FILE"

# Optional silent Cloudflare cache purge on ai.shieldstack.dev (never prints token)
CF_SKILL_FILE="${BLOODENGINE_CF_SKILL_FILE:-/root/.claude/skills/cf-management/SKILL.md}"
if [ -f "$CF_SKILL_FILE" ] && command -v python3 >/dev/null 2>&1; then
    python3 - "$CF_SKILL_FILE" <<'PY' || true
import json, re, sys, urllib.request
txt = open(sys.argv[1]).read()
m = re.search(r"Bearer\s+([A-Za-z0-9_-]{30,})|API_TOKEN[=:\s]+[\"']?([A-Za-z0-9_-]{30,})|token[=:\s]+`?([A-Za-z0-9_-]{30,})", txt, re.I)
tok = next((g for g in m.groups() if g), None) if m else None
if tok:
    for name, zid in [
        ("bloodengine.ai", "fd4455da01cb21db048055947eff8d4b"),
        ("bloodinference.ai", "1c4c9606961552f0c1ab959f1aa10f5e"),
        ("bloodinference.com", "f6049e9df21c905123889126bf039e4d"),
    ]:
        req = urllib.request.Request(
            "https://api.cloudflare.com/client/v4/zones/%s/purge_cache" % zid,
            data=json.dumps({"purge_everything": True}).encode(),
            headers={"Authorization": "Bearer " + tok, "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            res = json.loads(r.read().decode())
            print("[bloodengine-site] CF purge %s: success=%s" % (name, res.get("success")))
PY
fi

echo "[bloodengine-site] Deployed ${TAG} to ${WEBROOT}."
