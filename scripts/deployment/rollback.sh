#!/usr/bin/env bash
# rollback.sh — restore the previous known-good gitm on THIS node: swap the image
# back and restore the most recent node-script backups, then re-verify. Runs as
# root. Touches only the gitm image + /usr/local/bin gitm scripts — no other GPU
# services. Safe to run even if a deploy only partially completed.
set -uo pipefail
[[ $EUID -eq 0 ]] || { echo "rollback: run as root" >&2; exit 2; }

CONFIG=/etc/gitm-gpu/config
IMAGE="$(grep -E '^DEFAULT_IMAGE=' "$CONFIG" 2>/dev/null | cut -d= -f2)"
IMAGE="${IMAGE:-/var/lib/gitm/images/gitm-vllm.sqsh}"
HERE="$(cd "$(dirname "$0")" && pwd)"
img_fail=0

# 1. restore the previous image (atomic rename back; keeps DEFAULT_IMAGE path)
prev_sha=""
if [[ -f "$IMAGE.prev" ]]; then
  prev_sha="$(cat "$IMAGE.prev.sha" 2>/dev/null || echo unknown)"
  mv -f "$IMAGE.prev" "$IMAGE"
  rm -f "$IMAGE.prev.sha"
  echo "rollback: image restored to previous (gitm ${prev_sha:0:12})"
else
  echo "rollback: no previous image at $IMAGE.prev — image NOT rolled back"
  img_fail=1
fi

# 2. restore the most recent backup of each synced node script
for f in gitm-job gitm-submit gitm-node-health gitm-node-report health-check.sh gitm-slack-notify; do
  dst="/usr/local/bin/$f"
  last_bak="$(ls -1t "$dst".bak-* 2>/dev/null | head -1 || true)"
  if [[ -n "$last_bak" ]]; then
    cp -a "$last_bak" "$dst"
    echo "rollback: restored $f from $(basename "$last_bak")"
  fi
done

# 3. record + re-verify against the previous SHA
if [[ -n "$prev_sha" && "$prev_sha" != unknown ]]; then
  printf '{"gitm_sha":"%s","installed":"%s","note":"rolled back"}\n' \
    "$prev_sha" "$(date -u +%FT%TZ)" > /etc/gitm-gpu/deployed-gitm
  if bash "$HERE/verify.sh" --sha "$prev_sha" >/tmp/rollback-verify.$$ 2>&1; then
    echo "rollback: SUCCESS — previous version re-verified (gitm ${prev_sha:0:12})"
    rm -f /tmp/rollback-verify.$$
    exit 0
  else
    echo "rollback: WARNING — restored previous image but it did not re-verify:"
    tail -4 /tmp/rollback-verify.$$ ; rm -f /tmp/rollback-verify.$$
    exit 1
  fi
fi

[[ "$img_fail" == 0 ]] && { echo "rollback: image restored (previous SHA unknown; skipped re-verify)"; exit 0; }
echo "rollback: FAILED — nothing to roll back to"; exit 1
