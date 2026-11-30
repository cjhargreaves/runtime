#!/usr/bin/env bash
# install.sh — install a tested gitm wheel on THIS node as an atomic TRANSACTION.
# Runs as root (via sudo) from the staged bundle. The node wrapper calls:
#     install.sh --wheel <wheel> --sha <sha> --bundle <STAGE>
#
# Guarantees:
#   * The COMPLETE bundle is validated BEFORE anything on the node is mutated.
#     Preflight failure exits 10 and changes NOTHING (caller must NOT roll back).
#   * Fail-closed: if any required BACKUP fails we abort pre-mutation (exit 10);
#     if any APPLY step fails we return 1 and do NOT mark the txn installed.
#   * Every file this run will change is backed up into a per-transaction dir and
#     recorded in a manifest + ledger, so rollback restores exactly this txn.
#   * A node-level lock prevents overlapping installs/verifies/rollbacks.
#   * --dry-run prints intended actions and exits before mutating.
#
# Exit codes: 0 ok | 10 preflight/backup (no mutation) | 11 lock busy (no mutation)
#             | 1 failure AFTER mutation (caller should roll back) | 2 usage
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=lib.sh
. "$HERE/lib.sh"

WHEEL="" ; SHA="" ; BUNDLE="" ; SYNC_SCRIPTS=1 ; DRY_RUN="${DRY_RUN:-0}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --wheel) WHEEL="$2"; shift 2 ;;
    --sha) SHA="$2"; shift 2 ;;
    --bundle) BUNDLE="$2"; shift 2 ;;
    --no-scripts) SYNC_SCRIPTS=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "install: unknown argument: $1" >&2; exit 2 ;;
  esac
done
pre_die() { echo "install: [preflight] $*" >&2; exit 10; }   # nothing mutated
die()     { echo "install: $*" >&2; exit 1; }                # mutation may have happened

[[ "${GITM_ALLOW_NONROOT:-0}" == 1 || $EUID -eq 0 ]] || pre_die "run as root"

# ---------------------------------------------------------------------------
# 1. PREFLIGHT — validate the COMPLETE bundle before touching the node.
# ---------------------------------------------------------------------------
[[ -n "$SHA" ]]    || pre_die "missing --sha"
[[ -n "$BUNDLE" ]] || pre_die "missing --bundle"
[[ -d "$BUNDLE" ]] || pre_die "bundle dir not found: $BUNDLE"
[[ -n "$WHEEL" && -f "$WHEEL" ]] || pre_die "wheel not found: ${WHEEL:-<unset>}"
for req in deployment/lib.sh deployment/verify.sh deployment/rollback.sh h200/build-image.sh; do
  [[ -f "$BUNDLE/$req" ]] || pre_die "incomplete bundle: missing $req (looked in $BUNDLE)"
done
[[ -f "$WHEEL.sha256" ]] || pre_die "missing wheel checksum sidecar: $WHEEL.sha256"
want_sum="$(cut -d' ' -f1 < "$WHEEL.sha256")"
got_sum="$(sha256_of "$WHEEL")"
[[ -n "$want_sum" && "$want_sum" == "$got_sum" ]] \
  || pre_die "wheel checksum mismatch (sidecar=$want_sum actual=$got_sum)"

IMAGE="$(image_path)"
DEPLOY_ID="$(stamp_id)-${SHA:0:12}"
echo "install: node=$(hostname -s 2>/dev/null) sha=${SHA:0:12} deploy_id=$DEPLOY_ID image=$IMAGE dry_run=$DRY_RUN"
echo "install: [preflight] bundle complete, wheel checksum OK"

if [[ "$DRY_RUN" == 1 ]]; then
  echo "install: [dry-run] would lock, back up image+marker+scripts under $(txn_dir "$DEPLOY_ID"), bake wheel, sync scripts. No changes made."
  exit 0
fi

# ---------------------------------------------------------------------------
# 2. LOCK — no overlapping install/verify/rollback on this node.
# ---------------------------------------------------------------------------
acquire_lock || { echo "install: another deploy op holds the lock ($TXN_ROOT/.lock) — aborting, no changes" >&2; exit 11; }
trap 'release_lock' EXIT

# ---------------------------------------------------------------------------
# 3. OPEN TRANSACTION + BACK UP — still pre-mutation; state stays 'staged'.
#    Fail-closed: any backup copy failure aborts here (exit 10), node unchanged.
# ---------------------------------------------------------------------------
BK="$(backup_dir "$DEPLOY_ID")"
mkdir -p "$BK" || pre_die "cannot create transaction dir $BK"
write_manifest "$DEPLOY_ID" "$SHA" "$(basename "$WHEEL")" "staged"
set_current "$DEPLOY_ID"
prune_txns 3 "$DEPLOY_ID"    # keep only the newest 3 txn backup dirs (image hardlinks ~19GB)

bk_die() { echo "install: [preflight] backup failed ($*) — aborting, node unchanged" >&2; exit 10; }

# image: hardlink (instant). build-image.sh swaps in a NEW inode, so the hardlink
# keeps the old image for a scoped restore.
if [[ -e "$IMAGE" ]]; then
  ln -f "$IMAGE" "$BK/image.sqsh" 2>/dev/null || cp -p "$IMAGE" "$BK/image.sqsh" || bk_die "image $IMAGE"
  ledger_record "$DEPLOY_ID" image "$IMAGE" "$BK/image.sqsh"
fi
# deployed marker: backed up so rollback restores the EXACT prior record
if [[ -e "$DEPLOYED_MARKER" ]]; then cp -p "$DEPLOYED_MARKER" "$BK/deployed-gitm" || bk_die "$DEPLOYED_MARKER"; fi
ledger_record "$DEPLOY_ID" marker "$DEPLOYED_MARKER" "$BK/deployed-gitm"
# node scripts that will actually change
if [[ "$SYNC_SCRIPTS" == 1 ]]; then
  for f in "${SYNCED_SCRIPTS[@]}"; do
    src="$BUNDLE/h200/$f"; dst="$SCRIPT_DST_DIR/$f"
    [[ -f "$src" ]] || continue
    [[ -f "$dst" ]] && cmp -s "$src" "$dst" && continue   # unchanged: skip (idempotent)
    if [[ -f "$dst" ]]; then cp -p "$dst" "$BK/$f" || bk_die "$dst"; fi
    ledger_record "$DEPLOY_ID" script "$dst" "$BK/$f"
  done
fi

# ---------------------------------------------------------------------------
# 4. APPLY — now we mutate. A failure here => state stays 'installing' so the
#    caller rolls this transaction back. We NEVER advance to 'installed' on error.
# ---------------------------------------------------------------------------
set_state "$DEPLOY_ID" "installing"
refresh_flag=""; [[ -e "$IMAGE" ]] && refresh_flag="--refresh"
echo "install: baking tested wheel into image ${refresh_flag:+(fast refresh)}…"
# pass --out "$IMAGE" so --refresh reads AND writes the configured DEFAULT_IMAGE,
# not build-image.sh's hardcoded default path.
bash "$BUNDLE/h200/build-image.sh" $refresh_flag --out "$IMAGE" --gitm-wheel "$WHEEL" --gitm-sha "$SHA" \
  || die "build-image.sh failed (state left 'installing' for rollback)"
if [[ "$SYNC_SCRIPTS" == 1 ]]; then
  while IFS=$'\t' read -r kind live bak _sum _perms _existed; do
    [[ "$kind" == script ]] || continue
    f="$(basename "$live")"; src="$BUNDLE/h200/$f"
    install -m 0755 "$src" "$live" || die "failed to install $f (state left 'installing' for rollback)"
    echo "install: synced $f (backup $bak)"
  done < "$(ledger_path "$DEPLOY_ID")"
fi

# ---------------------------------------------------------------------------
# 5. RECORD — only on FULL success: write the deployed marker, mark installed.
# ---------------------------------------------------------------------------
mkdir -p "$(dirname "$DEPLOYED_MARKER")"
printf '{"gitm_sha":"%s","deploy_id":"%s","installed":"%s","wheel":"%s"}\n' \
  "$SHA" "$DEPLOY_ID" "$(now_utc)" "$(basename "$WHEEL")" > "$DEPLOYED_MARKER" \
  || die "failed to write deployed marker (state left 'installing' for rollback)"
set_state "$DEPLOY_ID" "installed"
echo "install: done — gitm @ ${SHA:0:12} baked + scripts synced (deploy_id=$DEPLOY_ID)"
