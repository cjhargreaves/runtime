#!/usr/bin/env bash
# verify.sh — confirm the gitm deploy on THIS node is correct. Runs as root.
# Hard gates (nonzero exit on failure):
#   1. the baked image's provenance SHA matches the expected commit
#   2. gitm is importable INSIDE the image (proves the wheel installed + builds)
#   3. the node health check passes (gitm-node-health via health-check.sh)
# The health check's power_cap signal is load-sensitive (fires transiently when
# another job is driving the GPUs); a power_cap-ONLY failure is a WARNING, not a
# gate, so a busy node doesn't fail an otherwise-good deploy.
#
#   verify.sh --sha <commit-sha> [--with-slurm-smoke]
set -uo pipefail   # not -e: we want to run every check and aggregate

SHA="" ; SLURM_SMOKE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --sha) SHA="$2"; shift 2 ;;
    --with-slurm-smoke) SLURM_SMOKE=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ $EUID -eq 0 ]] || { echo "verify: run as root" >&2; exit 2; }
[[ -n "$SHA" ]] || { echo "verify: missing --sha" >&2; exit 2; }

CONFIG=/etc/gitm-gpu/config
IMAGE="$(grep -E '^DEFAULT_IMAGE=' "$CONFIG" 2>/dev/null | cut -d= -f2)"
IMAGE="${IMAGE:-/var/lib/gitm/images/gitm-vllm.sqsh}"
fail=0

# 1. image provenance SHA
marker="$(unsquashfs -cat "$IMAGE" etc/gitm-image-version 2>/dev/null)"
got_sha="$(printf '%s' "$marker" | sed -n 's/.*"gitm_sha":"\([0-9a-f]*\)".*/\1/p')"
if [[ "$got_sha" == "$SHA" ]]; then
  echo "verify: [ok] image marker SHA ${got_sha:0:12} == expected"
else
  echo "verify: [FAIL] image marker SHA ${got_sha:0:12} != expected ${SHA:0:12}"; fail=1
fi

# 2. gitm importable inside the image (GPU-void; no Slurm, no GPU needed)
export ENROOT_DATA_PATH=/var/lib/enroot/data/root ENROOT_CACHE_PATH=/var/lib/enroot/cache/root
export ENROOT_RUNTIME_PATH=/run/enroot/root
NAME="gitm-verify-$$"; RC="$(mktemp)"
cleanup() { enroot remove --force "$NAME" >/dev/null 2>&1 || true; rm -f "$RC"; }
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

# 3. node health check (power_cap-only failure = warning, not a gate)
hc_out="$(bash /usr/local/bin/health-check.sh --out "/tmp/gitm-verify-hc-$$" 2>&1)"; hc_rc=$?
rm -rf "/tmp/gitm-verify-hc-$$" 2>/dev/null || true
if [[ "$hc_rc" == 0 ]]; then
  echo "verify: [ok] node health check passed"
elif printf '%s' "$hc_out" | grep -qiE 'power_cap' \
     && ! printf '%s' "$hc_out" | grep -qiE 'driver|cuda|nccl|ecc|xid|vllm'; then
  echo "verify: [warn] health check flagged power_cap only (load-sensitive; GPUs busy) — not gating"
else
  echo "verify: [FAIL] node health check failed:"; printf '%s\n' "$hc_out" | tail -4; fail=1
fi

# 4. optional: full Slurm smoke (only meaningful from the controller; best-effort)
if [[ "$SLURM_SMOKE" == 1 ]]; then
  echo "verify: [info] --with-slurm-smoke requested; submitting a Qwen smoke via gitm-job"
  out="$(SLURM_CONF=/etc/slurm/slurm.conf gitm-job submit --name gitm-deploy-smoke \
        --model Qwen/Qwen3-0.6B --node "$(hostname -s)" --max-hours 1 2>&1)"
  jid="$(printf '%s' "$out" | grep -oE '[0-9]{2,}' | tail -1)"
  echo "verify: [info] smoke job ${jid:-?} submitted — poll jobcomp.log on the controller (gm2) for COMPLETED"
fi

if [[ "$fail" == 0 ]]; then echo "verify: PASS (gitm @ ${SHA:0:12})"; exit 0; fi
echo "verify: FAIL"; exit 1
