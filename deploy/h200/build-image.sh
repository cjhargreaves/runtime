#!/usr/bin/env bash
# Build the gitm-ready job image on this node, once: the vLLM image plus what
# gitm's CUPTI collector needs to compile and run inside a job.
#
#   sudo ./build-image.sh                                  # from the pre-imported vLLM image
#   sudo ./build-image.sh --gitm-ref main                  # which gitm to build in
#   sudo ./build-image.sh --gitm-src /tmp/gitm-src.tar.gz  # use a pre-fetched source tree
#   sudo ./build-image.sh --refresh --gitm-wheel w.whl --gitm-sha <sha>  # fast: swap gitm into the current image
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
# gitm (the repo is private) is obtained one of three ways, all host-side; the
# ARTIFACT (a prebuilt wheel, or the source tree) — never a credential — is copied
# into the build container and pip-installed from a local path. Nothing reaches the
# image or any job container.
#   1. --gitm-wheel <file.whl>   : a tested wheel built in CI (preferred for deploys;
#                                  no repo fetch at all). Pair with --gitm-sha.
#   2. --gitm-src <dir|tarball>  : a source tree fetched elsewhere (e.g. a laptop
#                                  that already has repo read access). No node creds.
#   3. otherwise                 : fetched here with the read-only deploy key
#                                  ($GITM_KEY), if it is registered on the repo.
set -euo pipefail

SRC=""
OUT="/var/lib/gitm/images/gitm-vllm.sqsh"
GITM_REF="main"
GITM_KEY="/etc/gitm-gpu/deploy_key_gitm_labs"   # read-only deploy key for GitM-Labs/runtime
GITM_REPO="git@github.com:GitM-Labs/runtime"
GITM_SRC=""                                     # pre-fetched source tree (dir or .tar.gz)
GITM_WHEEL=""                                   # prebuilt wheel (CI artifact); preferred for deploys
GITM_SHA_ARG=""                                 # provenance sha for a wheel / pre-fetched source
REFRESH=0                                       # fast path: reuse current image's toolchain, swap gitm only
while [[ $# -gt 0 ]]; do
  case "$1" in
    --from)      SRC="$2"; shift 2 ;;
    --out)       OUT="$2"; shift 2 ;;
    --gitm-ref)  GITM_REF="$2"; shift 2 ;;
    --gitm-key)  GITM_KEY="$2"; shift 2 ;;
    --gitm-src)  GITM_SRC="$2"; shift 2 ;;
    --gitm-wheel) GITM_WHEEL="$2"; shift 2 ;;
    --gitm-sha)  GITM_SHA_ARG="$2"; shift 2 ;;
    --refresh)   REFRESH=1; shift ;;
    -h|--help)  sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 1 ;;
  esac
done
# Compute the in-container wheel install spec ONCE so the dry-run self-test below
# and the real container install can never diverge on a mangled filename. pip
# requires the wheel keep its real name-version-python-abi-platform.whl basename,
# so stage it under /gitm-wheel/<basename> (NOT a renamed /gitm-pkg.whl).
WHEEL_BASENAME=""; GITM_INSTALL_SPEC=""; GITM_INSTALL_BARE=""
if [[ -n "$GITM_WHEEL" ]]; then
  WHEEL_BASENAME="$(basename "$GITM_WHEEL")"
  GITM_INSTALL_SPEC="/gitm-wheel/$WHEEL_BASENAME[nvidia]"
  GITM_INSTALL_BARE="/gitm-wheel/$WHEEL_BASENAME"
fi
# Parse-only self-test hook: validate the arg contract AND the wheel install spec
# WITHOUT touching the node (no root, no nvidia-smi, no enroot). The deploy test
# suite mocks `pip` to enforce wheel-filename validity, so a mangled basename
# fails here instead of on every real install.
if [[ "${GITM_BUILD_DRYRUN:-0}" == 1 ]]; then
  [[ -n "$GITM_WHEEL" || -n "$GITM_SRC" ]] || { echo "build-image: need --gitm-wheel or --gitm-src" >&2; exit 1; }
  if [[ -n "$GITM_WHEEL" ]]; then
    echo "build-image: [dryrun] pip install $GITM_INSTALL_SPEC"
    pip install "$GITM_INSTALL_SPEC" || { echo "build-image: pip rejected wheel spec ($GITM_INSTALL_SPEC)" >&2; exit 1; }
  fi
  echo "build-image: [dryrun] contract OK (refresh=$REFRESH wheel=$WHEEL_BASENAME sha=${GITM_SHA_ARG:-} src=${GITM_SRC:-} out=$OUT)"
  exit 0
fi
[[ $EUID -eq 0 ]] || { echo "run as root (sudo)" >&2; exit 1; }
if [[ "$REFRESH" == 1 ]]; then
  # fast refresh: build ON TOP of the current image (its toolchain is already baked),
  # swapping in only the new gitm wheel — ~minutes, not a full from-base rebuild.
  SRC=${SRC:-$OUT}
  [[ -f "$SRC" ]] || { echo "--refresh needs an existing image at $SRC; run a full build first" >&2; exit 1; }
else
  SRC=${SRC:-$(ls /var/lib/gitm/images/vllm_vllm-openai_latest.sqsh 2>/dev/null || true)}
  [[ -f "$SRC" ]] || { echo "source image not found; pass --from /path/to/image.sqsh" >&2; exit 1; }
fi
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

INSTALL_KIND=""
if [[ -n "$GITM_WHEEL" ]]; then
  [[ -f "$GITM_WHEEL" ]] || { echo "wheel not found: $GITM_WHEEL" >&2; exit 1; }
  case "$GITM_WHEEL" in *.whl) ;; *) echo "not a .whl file: $GITM_WHEEL" >&2; exit 1 ;; esac
  INSTALL_KIND=wheel
  GITM_SHA="${GITM_SHA_ARG:-unknown}"
  step "Using prebuilt gitm wheel: $(basename "$GITM_WHEEL") ($GITM_REF @ ${GITM_SHA:0:12})"
elif [[ -n "$GITM_SRC" ]]; then
  INSTALL_KIND=src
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
  INSTALL_KIND=src
  [[ -r "$GITM_KEY" ]] || { echo "no --gitm-wheel/--gitm-src given and deploy key not readable: $GITM_KEY" >&2; exit 1; }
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

if [[ "$REFRESH" == 1 ]]; then step "Refreshing gitm in the existing image (reusing its toolchain)"; else step "Installing build tools, CUDA headers and libcupti ${DRIVER_MAJOR} inside the image"; fi
# The vLLM image's entry point is `vllm serve`; a plain `enroot start NAME cmd`
# would hand cmd to it as arguments. So the build script is copied into the
# unpacked rootfs and run through a replacement rc file that skips the entry point.
ROOTFS="$ENROOT_DATA_PATH/$NAME"
[[ -d "$ROOTFS" ]] || { echo "unpacked rootfs not found at $ROOTFS" >&2; exit 1; }
rm -rf "$ROOTFS/gitm-src" "$ROOTFS/gitm-pkg.whl" "$ROOTFS/gitm-wheel"
if [[ "$INSTALL_KIND" == wheel ]]; then
  # keep the wheel's real basename; pip rejects a renamed wheel. SPEC/BARE were
  # computed from WHEEL_BASENAME right after arg parsing.
  mkdir -p "$ROOTFS/gitm-wheel"
  cp "$GITM_WHEEL" "$ROOTFS/gitm-wheel/$WHEEL_BASENAME"
else
  cp -a "$SRCDIR" "$ROOTFS/gitm-src"
  GITM_INSTALL_SPEC='/gitm-src[nvidia]'; GITM_INSTALL_BARE='/gitm-src'
fi
cat > "$ROOTFS/gitm-build.sh" <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive PIP_ROOT_USER_ACTION=ignore
if [ "${GITM_REFRESH:-0}" != 1 ]; then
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
else
  echo "refresh: reusing the existing image's build toolchain + libcupti"
fi

# Install gitm. Full build: with deps + nvidia extra. Refresh: force-reinstall just
# the gitm code (deps already present) so even a same-version wheel actually updates.
export CUDA_HOME=/usr/local/cuda
if [ "${GITM_REFRESH:-0}" = 1 ]; then
  pip install -q --force-reinstall --no-deps "$GITM_INSTALL_BARE"
else
  pip install -q "$GITM_INSTALL_SPEC"
fi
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
rm -rf /gitm-build.sh /gitm-src /gitm-pkg.whl /gitm-wheel 2>/dev/null || true
IN
RC=$(mktemp); trap 'rm -f "$RC"; cleanup' EXIT
printf '#!/bin/sh\nexec /bin/bash /gitm-build.sh\n' > "$RC"
# --root: root inside the container only. NVIDIA_VISIBLE_DEVICES=void: no GPUs
# are needed (or touched) to build.
enroot start --root --rw --rc "$RC" \
  --env NVIDIA_VISIBLE_DEVICES=void --env DRIVER_MAJOR="$DRIVER_MAJOR" \
  --env GITM_REF="$GITM_REF" --env GITM_SHA="$GITM_SHA" \
  --env GITM_INSTALL_SPEC="$GITM_INSTALL_SPEC" --env GITM_INSTALL_BARE="$GITM_INSTALL_BARE" \
  --env GITM_REFRESH="$REFRESH" \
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
step "Done ($([[ "$REFRESH" == 1 ]] && echo refresh || echo full)): $OUT ($(du -h "$OUT" | cut -f1)) baked gitm $GITM_REF @ ${GITM_SHA:0:12} on $(hostname -s)"
