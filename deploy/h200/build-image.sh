#!/usr/bin/env bash
# Build the gitm-ready job image on this node, once: the vLLM image plus what
# gitm's CUPTI collector needs to compile and run inside a job.
#
#   sudo ./build-image.sh                                  # from the pre-imported vLLM image
#   sudo ./build-image.sh --gitm-ref main                  # which gitm to build in
#   sudo ./build-image.sh --gitm-src /tmp/gitm-src.tar.gz  # use a pre-fetched source tree
#
# Adds to the image:
#   * a C compiler (build-essential)
#   * CUDA toolkit headers matching the image's own CUDA (cupti.h, cuda_runtime.h + crt/)
#   * libcupti matching the DRIVER's CUDA major (pip nvidia-cuda-cupti): CUPTI's
#     activity API refuses to start when the two majors differ
# then installs gitm and compiles the collector once as a check, so a broken
# toolchain fails here instead of inside someone's job.
# The result becomes the default job image (DEFAULT_IMAGE in /etc/gitm-gpu/config).
# Run on every GPU node. Idempotent; rebuilds when re-run.
#
# gitm (the repo is private) is obtained one of two ways, both host-side; the
# SOURCE TREE, never a credential, is copied into the build container and
# pip-installed from a local path. Nothing reaches the image or any job container.
#   1. --gitm-src <dir|tarball>  : a source tree fetched elsewhere (e.g. a laptop
#                                  that already has repo read access). No node creds.
#   2. otherwise                 : fetched here with the read-only deploy key
#                                  ($GITM_KEY), if it is registered on the repo.
set -euo pipefail

SRC=""
OUT="/var/lib/gitm/images/gitm-vllm.sqsh"
GITM_REF="main"
GITM_KEY="/etc/gitm-gpu/deploy_key_gitm_labs"   # read-only deploy key for GitM-Labs/runtime
GITM_REPO="git@github.com:GitM-Labs/runtime"
GITM_SRC=""                                     # pre-fetched source tree (dir or .tar.gz)
GITM_SHA_ARG=""                                 # provenance sha for a pre-fetched source
while [[ $# -gt 0 ]]; do
  case "$1" in
    --from)     SRC="$2"; shift 2 ;;
    --out)      OUT="$2"; shift 2 ;;
    --gitm-ref) GITM_REF="$2"; shift 2 ;;
    --gitm-key) GITM_KEY="$2"; shift 2 ;;
    --gitm-src) GITM_SRC="$2"; shift 2 ;;
    --gitm-sha) GITM_SHA_ARG="$2"; shift 2 ;;
    -h|--help)  sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 1 ;;
  esac
done
[[ $EUID -eq 0 ]] || { echo "run as root (sudo)" >&2; exit 1; }
SRC=${SRC:-$(ls /var/lib/gitm/images/vllm_vllm-openai_latest.sqsh 2>/dev/null || true)}
[[ -f "$SRC" ]] || { echo "source image not found; pass --from /path/to/image.sqsh" >&2; exit 1; }
DRIVER_MAJOR=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9]*\).*/\1/p' | head -1)
[[ -n "$DRIVER_MAJOR" ]] || { echo "could not read the driver's CUDA version from nvidia-smi" >&2; exit 1; }
step() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }

export ENROOT_DATA_PATH=/var/lib/enroot/data/root ENROOT_CACHE_PATH=/var/lib/enroot/cache/root
export ENROOT_RUNTIME_PATH=/run/enroot/root
mkdir -p "$ENROOT_DATA_PATH" "$ENROOT_CACHE_PATH" "$ENROOT_RUNTIME_PATH"
NAME="gitm-build-$$"
SRCDIR=$(mktemp -d)
cleanup() { enroot remove --force "$NAME" >/dev/null 2>&1 || true; rm -rf "$SRCDIR"; }
trap cleanup EXIT

if [[ -n "$GITM_SRC" ]]; then
  step "Using pre-fetched gitm source: $GITM_SRC"
  if [[ -d "$GITM_SRC" ]]; then
    cp -a "$GITM_SRC/." "$SRCDIR/"
  elif [[ -f "$GITM_SRC" ]]; then
    tar xzf "$GITM_SRC" -C "$SRCDIR"
    # a tarball built on macOS can carry AppleDouble ._* sidecars (and xattrs) with
    # odd perms; drop them so the tree is clean, installable, and removable.
    find "$SRCDIR" -name '._*' -delete 2>/dev/null || true
    # flatten a single top-level dir (e.g. a GitHub-style owner-repo-sha/ tarball)
    mapfile -t _top < <(ls -A "$SRCDIR")
    if [[ ${#_top[@]} -eq 1 && -d "$SRCDIR/${_top[0]}" ]]; then
      shopt -s dotglob; mv "$SRCDIR/${_top[0]}"/* "$SRCDIR/"; rmdir "$SRCDIR/${_top[0]}"; shopt -u dotglob
    fi
  else
    echo "gitm source not found: $GITM_SRC" >&2; exit 1
  fi
  [[ -f "$SRCDIR/pyproject.toml" || -f "$SRCDIR/setup.py" ]] \
    || { echo "provided source has no pyproject.toml/setup.py at its root" >&2; exit 1; }
  GITM_SHA="${GITM_SHA_ARG:-unknown}"
  echo "gitm source ready ($GITM_REF @ ${GITM_SHA:0:12})"
else
  [[ -r "$GITM_KEY" ]] || { echo "no --gitm-src given and deploy key not readable: $GITM_KEY" >&2; exit 1; }
  step "Fetching gitm source ($GITM_REF) with the read-only deploy key"
  export GIT_SSH_COMMAND="ssh -i $GITM_KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
  git init -q "$SRCDIR"
  git -C "$SRCDIR" remote add origin "$GITM_REPO"
  git -C "$SRCDIR" fetch -q --depth 1 origin "$GITM_REF"
  git -C "$SRCDIR" checkout -q FETCH_HEAD
  GITM_SHA=$(git -C "$SRCDIR" rev-parse HEAD)
  rm -rf "$SRCDIR/.git"
  echo "gitm $GITM_REF @ $GITM_SHA"
fi

step "Unpacking $SRC"
enroot create --name "$NAME" "$SRC" >/dev/null

step "Installing build tools, CUDA headers and libcupti ${DRIVER_MAJOR} inside the image"
# The vLLM image's entry point is `vllm serve`; a plain `enroot start NAME cmd`
# would hand cmd to it as arguments. So the build script is copied into the
# unpacked rootfs and run through a replacement rc file that skips the entry point.
ROOTFS="$ENROOT_DATA_PATH/$NAME"
[[ -d "$ROOTFS" ]] || { echo "unpacked rootfs not found at $ROOTFS" >&2; exit 1; }
rm -rf "$ROOTFS/gitm-src"
cp -a "$SRCDIR" "$ROOTFS/gitm-src"
cat > "$ROOTFS/gitm-build.sh" <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive PIP_ROOT_USER_ACTION=ignore
CUDA_VER=$(python3 -c 'import torch; print(torch.version.cuda or "")' 2>/dev/null || true)
if [[ -z "$CUDA_VER" && -f /usr/local/cuda/version.json ]]; then
  CUDA_VER=$(python3 -c 'import json; print(json.load(open("/usr/local/cuda/version.json"))["cuda"]["version"])')
fi
[[ -n "$CUDA_VER" ]] || { echo "cannot tell which CUDA this image uses" >&2; exit 1; }
MAJ=${CUDA_VER%%.*}; MIN=${CUDA_VER#*.}; MIN=${MIN%%.*}
echo "image CUDA $MAJ.$MIN, driver CUDA major $DRIVER_MAJOR"

apt-get update -qq
if ! apt-cache show "cuda-cudart-dev-$MAJ-$MIN" >/dev/null 2>&1; then
  # NVIDIA's CUDA apt repo, for images that don't ship it configured.
  . /etc/os-release
  REPO="ubuntu${VERSION_ID//./}"
  apt-get install -y -qq curl ca-certificates >/dev/null
  curl -fsSLo /tmp/keyring.deb "https://developer.download.nvidia.com/compute/cuda/repos/$REPO/x86_64/cuda-keyring_1.1-1_all.deb"
  dpkg -i /tmp/keyring.deb >/dev/null && rm -f /tmp/keyring.deb
  apt-get update -qq
fi
apt-get install -y -qq --no-install-recommends build-essential \
  "cuda-cudart-dev-$MAJ-$MIN" "cuda-cupti-dev-$MAJ-$MIN" "cuda-nvtx-$MAJ-$MIN" >/dev/null
[[ -e /usr/local/cuda ]] || ln -s "/usr/local/cuda-$MAJ.$MIN" /usr/local/cuda
rm -rf /var/lib/apt/lists/*

# libcupti whose major matches the driver (e.g. libcupti.so.13 on a CUDA 13 driver).
if [[ "$DRIVER_MAJOR" -ge 13 ]]; then
  pip install -q "nvidia-cuda-cupti>=${DRIVER_MAJOR},<$((DRIVER_MAJOR + 1))"
else
  pip install -q "nvidia-cuda-cupti-cu${DRIVER_MAJOR}"
fi

# Install gitm from the local source tree (fetched on the host) and compile the
# collector once, as a check of the toolchain. No network fetch, no credential.
pip install -q "/gitm-src[nvidia]"
export CUDA_HOME=/usr/local/cuda
python3 -m gitm.tracer._cupti.build
python3 - <<'PY'
from gitm.tracer import injection
p = injection.lib_path()
assert p.exists(), f"{p} was not built"
print("collector built:", p)
PY
# Let job users (non-root inside the container) rebuild it after reinstalling gitm.
chmod -R a+rwX "$(python3 -c 'import gitm, os; print(os.path.dirname(gitm.__file__))')"
echo 'export CUDA_HOME=/usr/local/cuda' > /etc/profile.d/gitm-cuda.sh
# Provenance marker (addresses the "no image version" gap): which gitm is baked in.
printf '{"gitm_ref":"%s","gitm_sha":"%s","built":"%s"}\n' \
  "$GITM_REF" "$GITM_SHA" "$(date -u +%FT%TZ)" > /etc/gitm-image-version
# cleanup must never fail the build (gitm is already installed); be defensive.
chmod -R u+rwX /gitm-src 2>/dev/null || true
rm -rf /gitm-build.sh /gitm-src 2>/dev/null || true
IN
RC=$(mktemp); trap 'rm -f "$RC"; cleanup' EXIT
printf '#!/bin/sh\nexec /bin/bash /gitm-build.sh\n' > "$RC"
# --root: root inside the container only. NVIDIA_VISIBLE_DEVICES=void: no GPUs
# are needed (or touched) to build.
enroot start --root --rw --rc "$RC" \
  --env NVIDIA_VISIBLE_DEVICES=void --env DRIVER_MAJOR="$DRIVER_MAJOR" \
  --env GITM_REF="$GITM_REF" --env GITM_SHA="$GITM_SHA" \
  "$NAME"

step "Saving $OUT"
rm -f "$OUT.tmp"
enroot export --output "$OUT.tmp" "$NAME" >/dev/null
mv -f "$OUT.tmp" "$OUT"; chmod 644 "$OUT"
touch /etc/gitm-gpu/config
if grep -q '^DEFAULT_IMAGE=' /etc/gitm-gpu/config; then
  sed -i "s#^DEFAULT_IMAGE=.*#DEFAULT_IMAGE=$OUT#" /etc/gitm-gpu/config
else
  echo "DEFAULT_IMAGE=$OUT" >> /etc/gitm-gpu/config
fi
step "Done: $OUT ($(du -h "$OUT" | cut -f1)) baked gitm $GITM_REF @ ${GITM_SHA:0:12} on $(hostname -s)"
