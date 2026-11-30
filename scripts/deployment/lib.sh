#!/usr/bin/env bash
# lib.sh — shared transaction/manifest/lock helpers for the gitm deploy pipeline.
#
# A deploy is a TRANSACTION with a unique id ("<UTC>-<sha12>"). Everything a
# transaction touches is recorded in a per-transaction manifest + file ledger so
# that rollback can restore EXACTLY what this transaction changed and nothing else
# (never a stale .prev or an arbitrary .bak-*). All state lives under $TXN_ROOT.
#
# Every path here is overridable by an env var so the whole lifecycle can run
# against a fake node root in tests (see scripts/deployment/tests/).
#
# Portable on purpose: no jq, no flock, no GNU-only stat/sha flags — runs on the
# Ubuntu nodes and in the macOS/Linux test harness alike.

# ---- overridable locations -------------------------------------------------
TXN_ROOT="${GITM_DEPLOY_TXN_ROOT:-/var/lib/gitm/deploy}"
CONFIG="${GITM_GPU_CONFIG:-/etc/gitm-gpu/config}"
DEPLOYED_MARKER="${GITM_DEPLOYED_MARKER:-/etc/gitm-gpu/deployed-gitm}"
SCRIPT_DST_DIR="${GITM_SCRIPT_DST_DIR:-/usr/local/bin}"

# Node scripts this pipeline is allowed to sync/roll back (the ONLY script files
# a transaction may ever touch). Keep in sync with deploy/h200.
SYNCED_SCRIPTS=(gitm-job gitm-submit gitm-node-health gitm-node-report health-check.sh gitm-slack-notify)

# ---- small portable primitives ---------------------------------------------
now_utc() { date -u +%FT%TZ; }
stamp_id() { printf '%sT%sZ' "$(date -u +%Y%m%d)" "$(date -u +%H%M%S)"; }

sha256_of() {
  [ -f "$1" ] || { printf ''; return 0; }
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}
file_perms() { stat -c '%a' "$1" 2>/dev/null || stat -f '%Lp' "$1" 2>/dev/null || echo 0755; }

image_path() {
  local img
  img="$(grep -E '^DEFAULT_IMAGE=' "$CONFIG" 2>/dev/null | cut -d= -f2)"
  printf '%s' "${img:-/var/lib/gitm/images/gitm-vllm.sqsh}"
}
image_marker_sha() {  # extract gitm_sha from an image's provenance marker (stubbable unsquashfs)
  unsquashfs -cat "$1" etc/gitm-image-version 2>/dev/null \
    | sed -n 's/.*"gitm_sha":"\([0-9a-f]*\)".*/\1/p'
}

# ---- transaction paths ------------------------------------------------------
txn_dir()      { printf '%s/txn/%s' "$TXN_ROOT" "$1"; }
manifest_path(){ printf '%s/manifest.json' "$(txn_dir "$1")"; }
ledger_path()  { printf '%s/files.tsv' "$(txn_dir "$1")"; }
backup_dir()   { printf '%s/backup' "$(txn_dir "$1")"; }
current_txn()  { cat "$TXN_ROOT/current" 2>/dev/null || true; }
set_current()  { mkdir -p "$TXN_ROOT"; printf '%s\n' "$1" > "$TXN_ROOT/current.tmp" && mv -f "$TXN_ROOT/current.tmp" "$TXN_ROOT/current"; }

# ---- manifest (tiny JSON, sed-parsed; no jq) --------------------------------
write_manifest() {  # id sha wheel state [created]
  local id="$1" sha="$2" wheel="$3" state="$4" created="${5:-$(now_utc)}" mp
  mp="$(manifest_path "$id")"; mkdir -p "$(dirname "$mp")"
  printf '{"deploy_id":"%s","git_sha":"%s","wheel":"%s","state":"%s","created":"%s","updated":"%s"}\n' \
    "$id" "$sha" "$wheel" "$state" "$created" "$(now_utc)" > "$mp.tmp" && mv -f "$mp.tmp" "$mp"
}
manifest_field() { sed -n 's/.*"'"$2"'":"\([^"]*\)".*/\1/p' "$(manifest_path "$1")" 2>/dev/null; }
manifest_state() { manifest_field "$1" state; }
set_state() {  # id newstate — preserve other fields
  local id="$1" new="$2"
  write_manifest "$id" "$(manifest_field "$id" git_sha)" "$(manifest_field "$id" wheel)" \
    "$new" "$(manifest_field "$id" created)"
}

# ---- file ledger: the authoritative list of what THIS txn modified ----------
# row: kind<TAB>live_path<TAB>backup_path<TAB>pre_sha256<TAB>pre_perms<TAB>pre_existed(0/1)
ledger_record() {  # id kind live_path backup_path
  local id="$1" kind="$2" live="$3" bak="$4" existed=0 sum='' perms=''
  if [ -e "$live" ]; then existed=1; sum="$(sha256_of "$live")"; perms="$(file_perms "$live")"; fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$kind" "$live" "$bak" "$sum" "$perms" "$existed" >> "$(ledger_path "$id")"
}

# ---- lock: portable, atomic mkdir lock (no flock) ---------------------------
# install, verify and rollback all take THIS lock, so they never interleave on a
# node. A rollback therefore only ever runs against the transaction pinned in
# $TXN_ROOT/current while no install is in flight (invariant: rollback undoes the
# current/most-recent transaction and cannot clobber a newer one).
_LOCK_DIR=""
acquire_lock() {  # 0 = acquired; 1 = a LIVE deploy op holds it
  local l="$TXN_ROOT/.lock" i pid
  mkdir -p "$TXN_ROOT"
  for i in 1 2 3; do
    if mkdir "$l" 2>/dev/null; then printf '%s\n' "$$" > "$l/pid"; _LOCK_DIR="$l"; return 0; fi
    pid="$(cat "$l/pid" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      return 1                               # live holder — never touch it
    fi
    # Stale (holder gone / pid unreadable). Claim removal ATOMICALLY: rename the
    # dir to a unique name — only one racer can rename a given dir; losers just
    # retry the mkdir. No "rm the dir I read a stale pid from" race.
    mv "$l" "$l.stale.$$.$i" 2>/dev/null && rm -rf "$l.stale.$$.$i" 2>/dev/null || true
  done
  mkdir "$l" 2>/dev/null && { printf '%s\n' "$$" > "$l/pid"; _LOCK_DIR="$l"; return 0; }
  return 1
}
release_lock() { [ -n "$_LOCK_DIR" ] && rm -rf "$_LOCK_DIR" 2>/dev/null; _LOCK_DIR=""; }

# ---- retention: cap per-txn backup dirs (each hardlinks a ~19GB image) -------
prune_txns() {  # keep newest N (default 3); never delete the active id
  local keep="${1:-3}" keep_id="${2:-}" root="$TXN_ROOT/txn" ids n drop base
  [ -d "$root" ] || return 0
  ids="$(ls -1 "$root" 2>/dev/null | sort)"           # deploy ids sort chronologically
  n="$(printf '%s\n' "$ids" | grep -c .)"
  [ "$n" -le "$keep" ] && return 0
  drop=$((n - keep))
  printf '%s\n' "$ids" | head -n "$drop" | while read -r base; do
    [ -z "$base" ] && continue
    [ "$base" = "$keep_id" ] && continue
    rm -rf "$root/$base" 2>/dev/null || true
  done
}
