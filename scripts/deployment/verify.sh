#!/usr/bin/env bash
# verify.sh — confirm the gitm deploy on THIS node is correct. Runs as root.
# Read-only against production (only updates transaction metadata). Hard gates:
#   1. the baked image's provenance SHA matches the expected commit
#   2. gitm is importable INSIDE the image (proves the wheel installed)
#   3. the node health check passes (power_cap-ONLY failure = warning, not a gate)
# On success, marks the current deploy transaction state=verified.
#
#   verify.sh --sha <commit-sha> [--with-slurm-smoke]
set -uo pipefail   # not -e: run every check and aggregate

HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=lib.sh
. "$HERE/lib.sh"

SHA="" ; SLURM_SMOKE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --sha) SHA="$2"; shift 2 ;;
    --with-slurm-smoke) SLURM_SMOKE=1; shift ;;
    *) echo "verify: unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ "${GITM_ALLOW_NONROOT:-0}" == 1 || $EUID -eq 0 ]] || { echo "verify: run as root" >&2; exit 2; }
[[ -n "$SHA" ]] || { echo "verify: missing --sha" >&2; exit 2; }

# Operate under the shared node lock so verify runs against a stable transaction
# (no install/rollback can interleave) and can pin this txn as verified.
acquire_lock || { echo "verify: another deploy op holds the lock ($TXN_ROOT/.lock) — try again shortly" >&2; exit 2; }

IMAGE="$(image_path)"
fail=0

# 1. image provenance SHA
got_sha="$(image_marker_sha "$IMAGE")"
if [[ "$got_sha" == "$SHA" ]]; then
  echo "verify: [ok] image marker SHA ${got_sha:0:12} == expected"
else
  echo "verify: [FAIL] image marker SHA ${got_sha:0:12} != expected ${SHA:0:12}"; fail=1
fi

# 2. gitm importable inside the image (GPU-void)
export ENROOT_DATA_PATH="${ENROOT_DATA_PATH:-/var/lib/enroot/data/root}"
export ENROOT_CACHE_PATH="${ENROOT_CACHE_PATH:-/var/lib/enroot/cache/root}"
export ENROOT_RUNTIME_PATH="${ENROOT_RUNTIME_PATH:-/run/enroot/root}"
NAME="gitm-verify-$$"; RC="$(mktemp)"
cleanup() { enroot remove --force "$NAME" >/dev/null 2>&1 || true; rm -f "$RC"; release_lock; }
trap cleanup EXIT
cat > "$RC" <<'RCEOF'
#!/bin/sh
exec python3 -c 'import gitm; print(getattr(gitm, "__version__", "?"))'
RCEOF
if enroot create --name "$NAME" "$IMAGE" >/dev/null 2>&1; then
  ver="$(enroot start --root --rc "$RC" --env NVIDIA_VISIBLE_DEVICES=void "$NAME" 2>/dev/null | tr -d '[:space:]')"
  if [[ -n "$ver" && "$ver" != "?" ]]; then
    echo "verify: [ok] gitm imports inside the image (version $ver)"
  else
    echo "verify: [FAIL] gitm not importable inside the image"; fail=1
  fi
else
  echo "verify: [FAIL] could not unpack the image to verify gitm import"; fail=1
fi

# 3. node health check (power_cap-only failure = warning)
if [[ -x "$SCRIPT_DST_DIR/health-check.sh" || -f "$SCRIPT_DST_DIR/health-check.sh" ]]; then
  hc_out="$(bash "$SCRIPT_DST_DIR/health-check.sh" --out "/tmp/gitm-verify-hc-$$" 2>&1)"; hc_rc=$?
  rm -rf "/tmp/gitm-verify-hc-$$" 2>/dev/null || true
  if [[ "$hc_rc" == 0 ]]; then
    echo "verify: [ok] node health check passed"
  elif printf '%s' "$hc_out" | grep -qiE 'power_cap' \
       && ! printf '%s' "$hc_out" | grep -qiE 'driver|cuda|nccl|ecc|xid|vllm'; then
    echo "verify: [warn] health check flagged power_cap only (load-sensitive) — not gating"
  else
    echo "verify: [FAIL] node health check failed:"; printf '%s\n' "$hc_out" | tail -4; fail=1
  fi
else
  echo "verify: [FAIL] health-check.sh not found — health gate cannot run"; fail=1
fi

# 4. optional Slurm smoke
if [[ "$SLURM_SMOKE" == 1 ]]; then
  echo "verify: [info] submitting a Qwen smoke via gitm-job"
  out="$(SLURM_CONF=/etc/slurm/slurm.conf gitm-job submit --name gitm-deploy-smoke \
        --model Qwen/Qwen3-0.6B --node "$(hostname -s)" --max-hours 1 2>&1)"
  jid="$(printf '%s' "$out" | grep -oE '[0-9]{2,}' | tail -1)"
  echo "verify: [info] smoke job ${jid:-?} submitted — poll on the controller for COMPLETED"
fi

if [[ "$fail" == 0 ]]; then
  id="$(current_txn)"; [[ -n "$id" && -f "$(manifest_path "$id")" ]] && set_state "$id" "verified"
  echo "verify: PASS (gitm @ ${SHA:0:12})"; exit 0
fi
echo "verify: FAIL"; exit 1
