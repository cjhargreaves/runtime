#!/usr/bin/env bash
# rollback.sh — undo EXACTLY the current deploy transaction on THIS node, using
# its manifest + file ledger. Runs as root. The node wrapper calls it with no
# args; it resolves the active transaction from $TXN_ROOT/current.
#
# Safety properties:
#   * Takes the SAME node lock as install/verify, so it never races a deploy and
#     only ever acts on the transaction pinned in $TXN_ROOT/current (it cannot
#     clobber a newer deployment).
#   * Restores ONLY files recorded in this transaction's ledger — never a bare
#     $IMAGE.prev and never an arbitrary *.bak-* (those caused the Nov 29 regression).
#   * If the transaction never mutated production (state=staged) there is nothing
#     to undo: clean no-op, exit 0.
#   * state is set to rolled_back ONLY after ALL restores succeed; a partial/failed
#     rollback leaves state unchanged so a re-run retries.
#   * Idempotent: once state=rolled_back, running again is a no-op, exit 0.
#   * --dry-run prints intended restores and exits without touching anything.
#
# Exit codes: 0 ok / nothing-to-do | 1 a restore failed (retryable) | 2 usage
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=lib.sh
. "$HERE/lib.sh"

DRY_RUN="${DRY_RUN:-0}"; TXN_OVERRIDE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --deploy-id) TXN_OVERRIDE="$2"; shift 2 ;;   # for tests / manual targeting
    *) echo "rollback: unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ "${GITM_ALLOW_NONROOT:-0}" == 1 || $EUID -eq 0 ]] || { echo "rollback: run as root" >&2; exit 2; }

# Take the shared node lock BEFORE reading `current` / restoring, so we never race
# an install and always act on a stable transaction identity. (dry-run stays lock-free.)
if [[ "$DRY_RUN" != 1 ]]; then
  acquire_lock || { echo "rollback: another deploy op holds the lock ($TXN_ROOT/.lock) — try again shortly" >&2; exit 1; }
  trap 'release_lock' EXIT
fi

ID="${TXN_OVERRIDE:-$(current_txn)}"
if [[ -z "$ID" || ! -f "$(manifest_path "$ID")" ]]; then
  echo "rollback: no deploy transaction to roll back (nothing to do)"; exit 0
fi
state="$(manifest_state "$ID")"
echo "rollback: transaction $ID (state=$state)"
case "$state" in
  rolled_back) echo "rollback: already rolled back — no-op (idempotent)"; exit 0 ;;
  staged)      echo "rollback: transaction never mutated production — nothing to undo"; exit 0 ;;
esac

ledger="$(ledger_path "$ID")"
if [[ ! -f "$ledger" ]]; then
  echo "rollback: no file ledger for $ID — nothing recorded as changed, no-op"
  [[ "$DRY_RUN" == 1 ]] || set_state "$ID" "rolled_back"; exit 0
fi

if [[ "$DRY_RUN" == 1 ]]; then
  echo "rollback: [dry-run] would restore the following from transaction $ID:"
  while IFS=$'\t' read -r kind live bak _sum _perms existed; do
    if [[ "$existed" == 1 ]]; then echo "  $kind: $live  <-  $bak"
    else echo "  $kind: $live  (did not exist before; would remove)"; fi
  done < "$ledger"
  exit 0
fi

rc=0
IMAGE="$(image_path)"
while IFS=$'\t' read -r kind live bak sum perms existed; do
  if [[ "$existed" != 1 ]]; then
    [[ -e "$live" ]] && { rm -f "$live" && echo "rollback: removed $live (new in this txn)" || { echo "rollback: FAILED to remove $live" >&2; rc=1; }; }
    continue
  fi
  if [[ ! -e "$bak" ]]; then
    echo "rollback: WARNING backup missing for $live ($bak) — cannot restore" >&2; rc=1; continue
  fi
  if [[ "$kind" == image ]]; then
    ln -f "$bak" "$live" 2>/dev/null || cp -p "$bak" "$live" || { echo "rollback: FAILED to restore image $live" >&2; rc=1; continue; }
  else
    cp -p "$bak" "$live" || { echo "rollback: FAILED to restore $live" >&2; rc=1; continue; }
    [[ -n "$perms" ]] && chmod "$perms" "$live" 2>/dev/null || true
  fi
  if [[ -n "$sum" ]]; then
    now="$(sha256_of "$live")"
    [[ "$now" == "$sum" ]] && echo "rollback: restored $live (sha ${sum:0:12}… verified)" \
      || { echo "rollback: WARNING restored $live but checksum differs" >&2; rc=1; }
  else
    echo "rollback: restored $live"
  fi
done < "$ledger"

# Deployed marker: the ledger restores the exact prior marker. If it is somehow
# absent (older txn without a marker entry), derive gitm_sha from the RESTORED
# image rather than writing "unknown".
if [[ ! -e "$DEPLOYED_MARKER" && -e "$IMAGE" ]]; then
  rsha="$(image_marker_sha "$IMAGE")"
  printf '{"gitm_sha":"%s","deploy_id":"%s","note":"rolled back","rolled_back":"%s"}\n' \
    "${rsha:-unknown}" "$ID" "$(now_utc)" > "$DEPLOYED_MARKER" 2>/dev/null || true
fi

if [[ "$rc" == 0 ]]; then
  set_state "$ID" "rolled_back"
  echo "rollback: SUCCESS — transaction $ID undone (only its own files)"
else
  echo "rollback: FAILED/PARTIAL — state left '$state' so a re-run retries" >&2
fi
exit "$rc"
