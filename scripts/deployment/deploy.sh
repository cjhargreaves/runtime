#!/usr/bin/env bash
# deploy.sh — orchestrate a GitM deploy from the deployment runner to the H200
# nodes. Runs on the org-managed runner, NOT on a node. Deploys sequentially
# (gm1 then gm2); verifies each; rolls a node back ONLY if it failed AFTER
# mutating that node. Sequential; stops on first failure.
#
#   deploy.sh --wheel dist/gitm_labs-X.whl --sha <commit-sha> [--dry-run] [--with-slurm-smoke]
#
# Env config (nothing hardcoded, no secrets in the repo):
#   DEPLOY_NODES        space-separated ssh targets, in order
#   DEPLOY_SSH_KEY      path to the deploy private key (runner only)
#   DEPLOY_KNOWN_HOSTS  known_hosts pinning the nodes' host keys
#   DRY_RUN=1           same as --dry-run (prints node actions, mutates nothing)
#
# Bundle staged to each node's $STAGE (must match install.sh's expected layout):
#   $STAGE/deployment/*   (scripts/deployment)   $STAGE/h200/*  (deploy/h200)
#   $STAGE/<wheel> + $STAGE/<wheel>.sha256        $STAGE/SHA  $STAGE/WHEEL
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

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"

# --- local bundle validation BEFORE anything ships --------------------------
[[ -n "$WHEEL" && -f "$WHEEL" ]] || die "missing/!exist --wheel ($WHEEL)"
[[ -n "$SHA" ]] || die "missing --sha"
[[ -d "$REPO_ROOT/scripts/deployment" ]] || die "repo missing scripts/deployment"
[[ -f "$REPO_ROOT/deploy/h200/build-image.sh" ]] || die "repo missing deploy/h200/build-image.sh"
for s in lib.sh install.sh verify.sh rollback.sh; do
  [[ -f "$REPO_ROOT/scripts/deployment/$s" ]] || die "repo missing scripts/deployment/$s"
done
# wheel checksum sidecar: use the build's if present, else compute; always ship it
sha_tool() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"|cut -d' ' -f1; else shasum -a 256 "$1"|cut -d' ' -f1; fi; }
CHK="$(sha_tool "$WHEEL")"
if [[ -f "$WHEEL.sha256" ]]; then
  grep -q "$CHK" "$WHEEL.sha256" || die "wheel sha256 does not match sidecar $WHEEL.sha256"
else
  printf '%s  %s\n' "$CHK" "$(basename "$WHEEL")" > "$WHEEL.sha256"
fi

NODES="${DEPLOY_NODES:-}"; [[ -n "$NODES" ]] || die "DEPLOY_NODES is empty"
KEY="${DEPLOY_SSH_KEY:-}"; [[ -n "$KEY" && -r "$KEY" ]] || die "DEPLOY_SSH_KEY unreadable"
KH="${DEPLOY_KNOWN_HOSTS:-}"; [[ -n "$KH" && -r "$KH" ]] || die "DEPLOY_KNOWN_HOSTS unreadable (host-key pinning required)"
SSH_OPTS=(-i "$KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes
          -o UserKnownHostsFile="$KH" -o ConnectTimeout=15 -o ServerAliveInterval=30)
WHEEL_BASE="$(basename "$WHEEL")"
STAGE="/home/gitm-deploy/stage"
smoke_flag=""; [[ "$WITH_SLURM_SMOKE" == 1 ]] && smoke_flag="--with-slurm-smoke"

echo "deploy: wheel=$WHEEL_BASE sha256=$CHK commit=$SHA dry_run=$DRY_RUN"
echo "deploy: bundle validated locally; nodes (in order): $NODES"

run() {  # execute, or just print under --dry-run (dry-run mutates NOTHING on a node)
  if [[ "$DRY_RUN" == 1 ]]; then echo "DRYRUN> $*"; return 0; fi
  "$@"
}

rc_overall=0
for TARGET in $NODES; do
  echo; echo "=== [$TARGET] deploy start ==="
  # 1. stage the complete bundle in the deploy account's own dir
  run ssh "${SSH_OPTS[@]}" "$TARGET" "rm -rf $STAGE && mkdir -p $STAGE"
  run scp "${SSH_OPTS[@]}" "$WHEEL" "$WHEEL.sha256" "$TARGET:$STAGE/"
  run scp "${SSH_OPTS[@]}" -r "$REPO_ROOT/scripts/deployment" "$TARGET:$STAGE/deployment"
  run scp "${SSH_OPTS[@]}" -r "$REPO_ROOT/deploy/h200" "$TARGET:$STAGE/h200"
  run ssh "${SSH_OPTS[@]}" "$TARGET" "printf '%s\n' '$WHEEL_BASE' > $STAGE/WHEEL; printf '%s\n' '$SHA' > $STAGE/SHA"

  # 2. install via the fixed root wrapper. Capture the exact exit code:
  #    10 = preflight (no mutation) | 11 = lock busy (no mutation) | 1 = failed after mutation
  irc=0
  run ssh "${SSH_OPTS[@]}" "$TARGET" "sudo /usr/local/sbin/gitm-deploy-apply install" || irc=$?
  if [[ "$irc" != 0 ]]; then
    if [[ "$irc" == 10 || "$irc" == 11 ]]; then
      echo "### [$TARGET] INSTALL PREFLIGHT/LOCK FAILED (rc=$irc) — node NOT mutated, NOT rolling back"
    else
      echo "### [$TARGET] INSTALL FAILED after mutation (rc=$irc) — rolling back this node"
      run ssh "${SSH_OPTS[@]}" "$TARGET" "sudo /usr/local/sbin/gitm-deploy-apply rollback" || true
    fi
    rc_overall=1; break
  fi

  # 3. verify; roll back this node on failure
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
  echo "deploy: FAILED — partial rollout. The failed node was handled per policy"
  echo "        (preflight/lock failure = untouched; post-mutation failure = rolled back)."
  echo "        Earlier nodes that already succeeded are LEFT ON THE NEW VERSION; roll them"
  echo "        back manually with gitm-deploy-apply rollback if a uniform version is required."
fi
exit "$rc_overall"
