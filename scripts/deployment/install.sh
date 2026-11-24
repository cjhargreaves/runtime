#!/usr/bin/env bash
# install.sh — install a tested gitm wheel on THIS H200 node by baking it into the
# job container image, and sync the versioned deploy/h200 node scripts. Runs as
# root (via sudo) from the deploy bundle. Preserves the previous image + scripts
# for rollback. Non-disruptive: the image build uses no GPUs and swaps atomically,
# so running jobs keep the old image until they finish.
#
#   install.sh --wheel <file.whl> --sha <commit-sha> --bundle <dir> [--no-scripts]
#
# "Approved install environment" on these nodes = the container image at
# $IMAGE (DEFAULT_IMAGE in /etc/gitm-gpu/config). gitm is NOT a host package, so
# we never pip-install into system Python.
set -euo pipefail

WHEEL="" ; SHA="" ; BUNDLE="" ; SYNC_SCRIPTS=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --wheel) WHEEL="$2"; shift 2 ;;
    --sha) SHA="$2"; shift 2 ;;
    --bundle) BUNDLE="$2"; shift 2 ;;
    --no-scripts) SYNC_SCRIPTS=0; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
die() { echo "install: $*" >&2; exit 1; }
[[ $EUID -eq 0 ]] || die "run as root"
[[ -f "$WHEEL" ]] || die "wheel not found: $WHEEL"
[[ -n "$SHA" ]] || die "missing --sha"
[[ -d "$BUNDLE/deploy/h200" ]] || die "bundle missing deploy/h200 ($BUNDLE)"

CONFIG=/etc/gitm-gpu/config
IMAGE="$(grep -E '^DEFAULT_IMAGE=' "$CONFIG" 2>/dev/null | cut -d= -f2)"
IMAGE="${IMAGE:-/var/lib/gitm/images/gitm-vllm.sqsh}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"

echo "install: node=$(hostname -s) sha=${SHA:0:12} image=$IMAGE"

# Note any running GPU jobs — we do NOT disrupt them (build is GPU-void + atomic swap).
if command -v squeue >/dev/null 2>&1; then
  running="$(SLURM_CONF=/etc/slurm/slurm.conf squeue -h -w "$(hostname -s)" -t RUNNING -o '%i' 2>/dev/null | wc -l || echo '?')"
  echo "install: $running job(s) currently running on this node (not disrupted)"
fi

# 1. Preserve the current image for rollback via a hardlink (instant, no extra
#    disk): build-image.sh replaces $IMAGE with a new inode; .prev keeps the old.
if [[ -f "$IMAGE" ]]; then
  prev_sha="$(unsquashfs -cat "$IMAGE" etc/gitm-image-version 2>/dev/null | sed -n 's/.*"gitm_sha":"\([0-9a-f]*\)".*/\1/p')"
  ln -f "$IMAGE" "$IMAGE.prev"
  printf '%s\n' "${prev_sha:-unknown}" > "$IMAGE.prev.sha"
  echo "install: previous image preserved at $IMAGE.prev (gitm ${prev_sha:0:12})"
fi

# 2. Bake the tested wheel into the image. Fast refresh when an image already exists
#    (reuse its toolchain, swap gitm only, ~minutes); full build only to bootstrap.
refresh_flag=""
[[ -f "$IMAGE" ]] && refresh_flag="--refresh"
echo "install: building image from the tested wheel ${refresh_flag:+(fast refresh)}…"
bash "$BUNDLE/deploy/h200/build-image.sh" $refresh_flag --gitm-wheel "$WHEEL" --gitm-sha "$SHA"

# 3. Sync the versioned node scripts (backup each changed one). gitm-node-health
#    and friends are maintained as standalone scripts, independent of the package.
if [[ "$SYNC_SCRIPTS" == 1 ]]; then
  for f in gitm-job gitm-submit gitm-node-health gitm-node-report health-check.sh gitm-slack-notify; do
    src="$BUNDLE/deploy/h200/$f"
    [[ -f "$src" ]] || continue
    dst="/usr/local/bin/$f"
    if [[ -f "$dst" ]] && cmp -s "$src" "$dst"; then continue; fi   # idempotent: skip unchanged
    [[ -f "$dst" ]] && cp -a "$dst" "$dst.bak-$TS"
    install -m 0755 -o root -g root "$src" "$dst"
    echo "install: synced $f$( [[ -f "$dst.bak-$TS" ]] && echo " (backup $dst.bak-$TS)")"
  done
fi

# 4. Record what is deployed, for `which commit is on each node` queries.
printf '{"gitm_sha":"%s","installed":"%s","wheel":"%s"}\n' \
  "$SHA" "$(date -u +%FT%TZ)" "$(basename "$WHEEL")" > /etc/gitm-gpu/deployed-gitm
echo "install: done — gitm @ ${SHA:0:12} baked + scripts synced on $(hostname -s)"
