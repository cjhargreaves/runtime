#!/usr/bin/env bash
# deploy.sh — orchestrate a GitM deploy from the deployment runner to the H200
# nodes. Runs on the org-managed runner, NOT on a node. Deploys sequentially
# (gm1 then gm2); verifies each; rolls that node back and stops on any failure.
#
#   deploy.sh --wheel dist/gitm_labs-X.whl --sha <commit-sha> [--dry-run] [--with-slurm-smoke]
#
# Config comes from the environment (nothing hardcoded, no secrets in the repo):
#   DEPLOY_NODES        space-separated ssh targets, in order. e.g.
#                       "gitm-deploy@gm1.internal gitm-deploy@gm2.internal"
#   DEPLOY_SSH_KEY      path to the deploy private key (on the runner only)
#   DEPLOY_KNOWN_HOSTS  path to a known_hosts file pinning the nodes' host keys
#   DRY_RUN=1           same as --dry-run
# Never prints the key or any secret. Enforces host-key verification (no
# StrictHostKeyChecking=no).
set -euo pipefail

WHEEL="" ; SHA="" ; DRY_RUN="${DRY_RUN:-0}" ; WITH_SLURM_SMOKE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --wheel) WHEEL="$2"; shift 2 ;;
    --sha)   SHA="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --with-slurm-smoke) WITH_SLURM_SMOKE=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

die() { echo "deploy: $*" >&2; exit 1; }
[[ -n "$WHEEL" && -f "$WHEEL" ]] || die "missing/!exist --wheel ($WHEEL)"
[[ -n "$SHA" ]] || die "missing --sha"
NODES="${DEPLOY_NODES:-}"; [[ -n "$NODES" ]] || die "DEPLOY_NODES is empty (set the node ssh targets)"
KEY="${DEPLOY_SSH_KEY:-}"; [[ -n "$KEY" && -r "$KEY" ]] || die "DEPLOY_SSH_KEY unreadable"
KH="${DEPLOY_KNOWN_HOSTS:-}"; [[ -n "$KH" && -r "$KH" ]] || die "DEPLOY_KNOWN_HOSTS unreadable (host-key pinning is required)"

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
WHEEL_BASE="$(basename "$WHEEL")"
# Host-key verification enforced; no StrictHostKeyChecking=no anywhere.
SSH_OPTS=(-i "$KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes
          -o UserKnownHostsFile="$KH" -o ConnectTimeout=15 -o ServerAliveInterval=30)

# Integrity: checksum the wheel; verify against a sidecar if present.
CHK="$(sha256sum "$WHEEL" | cut -d' ' -f1)"
if [[ -f "$WHEEL.sha256" ]]; then
  grep -q "$CHK" "$WHEEL.sha256" || die "wheel sha256 does not match $WHEEL.sha256"
fi
echo "deploy: wheel=$WHEEL_BASE sha256=$CHK commit=$SHA dry_run=$DRY_RUN"
echo "deploy: nodes (in order): $NODES"

run() {  # run a step, or just print it under --dry-run
  if [[ "$DRY_RUN" == 1 ]]; then echo "DRYRUN> $*"; return 0; fi
  "$@"
}

# The deploy account can't be granted sudo with wildcard args (this sudo build
# forbids them), so privileged steps go through a FIXED root-owned wrapper invoked
# with fixed mode words. deploy.sh only stages data (wheel + scripts) into the
# account's own dir and triggers install|verify|rollback. See docs/DEPLOYMENT.md.
STAGE="/home/gitm-deploy/stage"
rc_overall=0
for TARGET in $NODES; do
  echo; echo "=== [$TARGET] deploy start ==="
  # 1. stage the bundle in the deploy account's own dir (no sudo needed to write)
  run ssh "${SSH_OPTS[@]}" "$TARGET" "rm -rf $STAGE && mkdir -p $STAGE"
  run scp "${SSH_OPTS[@]}" "$WHEEL" "$TARGET:$STAGE/"
  run scp "${SSH_OPTS[@]}" -r "$REPO_ROOT/scripts/deployment" "$REPO_ROOT/deploy/h200" "$TARGET:$STAGE/"
  run ssh "${SSH_OPTS[@]}" "$TARGET" "printf '%s\n' '$WHEEL_BASE' > $STAGE/WHEEL; printf '%s\n' '$SHA' > $STAGE/SHA"
  # 2. install via the fixed wrapper (backs up previous image/scripts; atomic swap)
  if ! run ssh "${SSH_OPTS[@]}" "$TARGET" "sudo /usr/local/sbin/gitm-deploy-apply install"; then
    echo "### [$TARGET] INSTALL FAILED — rolling back"
    run ssh "${SSH_OPTS[@]}" "$TARGET" "sudo /usr/local/sbin/gitm-deploy-apply rollback" || true
    rc_overall=1; break
  fi
  # 3. verify (image marker SHA, gitm importable in the image, health check)
  if ! run ssh "${SSH_OPTS[@]}" "$TARGET" "sudo /usr/local/sbin/gitm-deploy-apply verify"; then
    echo "### [$TARGET] VERIFY FAILED — rolling back this node"
    run ssh "${SSH_OPTS[@]}" "$TARGET" "sudo /usr/local/sbin/gitm-deploy-apply rollback" || true
    rc_overall=1; break
  fi
  echo "=== [$TARGET] OK — gitm @ ${SHA:0:12} installed + verified ==="
done

echo
if [[ "$rc_overall" == 0 ]]; then
  echo "deploy: SUCCESS — all nodes on gitm @ ${SHA:0:12}"
else
  echo "deploy: FAILED — partial rollout. The failed node was rolled back; earlier nodes"
  echo "        (already succeeded) are LEFT ON THE NEW VERSION. Per the documented policy"
  echo "        (docs/DEPLOYMENT.md), investigate before re-running; roll earlier nodes back"
  echo "        manually with scripts/deployment/rollback.sh if a uniform version is required."
fi
exit "$rc_overall"
