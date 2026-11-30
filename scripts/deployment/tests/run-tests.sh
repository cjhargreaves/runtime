#!/usr/bin/env bash
# run-tests.sh — lifecycle + policy tests for the gitm deploy pipeline against an
# ISOLATED fake node root (no real nodes, no sudo). Stubs ssh/scp/enroot/
# unsquashfs/build-image.sh/squeue/health-check via a tmpdir + PATH shims. Every
# node path is redirected with GITM_* env overrides.
#
#   bash scripts/deployment/tests/run-tests.sh
set -uo pipefail

DEPLOY_DIR="$(cd "$(dirname "$0")/.." && pwd)"         # scripts/deployment
REAL_BUILD_IMAGE="$(cd "$DEPLOY_DIR/../.." && pwd)/deploy/h200/build-image.sh"
OLDSHA="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
NEWSHA="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
PASS=0; FAIL=0
note(){ printf '    %s\n' "$*"; }
ok(){ PASS=$((PASS+1)); printf '  \033[32mPASS\033[0m %s\n' "$1"; }
bad(){ FAIL=$((FAIL+1)); printf '  \033[31mFAIL\033[0m %s\n' "$1"; [ -n "${2:-}" ] && note "$2"; }
img_sha(){ sed -n 's/.*"gitm_sha":"\([0-9a-f]*\)".*/\1/p' "$1" 2>/dev/null; }

setup_env(){
  local ROOT="$1"; rm -rf "$ROOT"; mkdir -p "$ROOT"/{etc/gitm-gpu,images,usr/local/bin,stubs,bundle/h200,txnroot}
  printf '{"gitm_sha":"%s","built":"old"}\n' "$OLDSHA" > "$ROOT/images/gitm-vllm.sqsh"
  printf 'DEFAULT_IMAGE=%s\n' "$ROOT/images/gitm-vllm.sqsh" > "$ROOT/etc/gitm-gpu/config"
  mkdir -p "$ROOT/bundle/deployment"; cp "$DEPLOY_DIR"/{lib.sh,install.sh,verify.sh,rollback.sh,deploy.sh} "$ROOT/bundle/deployment/"
  for f in gitm-job gitm-submit gitm-node-health; do printf '#!/bin/sh\necho %s NEW\n' "$f" > "$ROOT/bundle/h200/$f"; chmod +x "$ROOT/bundle/h200/$f"; done
  cat > "$ROOT/bundle/h200/health-check.sh" <<'HC'
#!/usr/bin/env bash
case "${HEALTH_FAIL:-}" in
  driver) echo "health: driver error"; exit 1 ;;
  powercap) echo "health: power_cap exceeded"; exit 1 ;;
  *) echo "health: ok"; exit 0 ;;
esac
HC
  chmod +x "$ROOT/bundle/h200/health-check.sh"
  # build-image TEST DOUBLE — MIRRORS the real arg contract: require --gitm-wheel,
  # accept --refresh/--gitm-sha, reject unknown flags. The contract-lock test below
  # separately drives the REAL build-image.sh parser.
  cat > "$ROOT/bundle/h200/build-image.sh" <<'BI'
#!/usr/bin/env bash
set -uo pipefail
printf '%s\n' "$*" >> "${GITM_BUILD_ARGS_LOG:-/dev/null}"   # record args for refresh-path assertions
wheel=""; sha=""; refresh=0; out=""
while [ $# -gt 0 ]; do case "$1" in
  --gitm-wheel) wheel="$2"; shift 2 ;;
  --gitm-sha)   sha="$2"; shift 2 ;;
  --out)        out="$2"; shift 2 ;;
  --refresh)    refresh=1; shift ;;
  --from|--gitm-ref|--gitm-key|--gitm-src) shift 2 ;;
  *) echo "unknown argument: $1" >&2; exit 1 ;;
esac; done
[ -n "$wheel" ] || { echo "need --gitm-wheel or --gitm-src" >&2; exit 1; }
img="${out:-$(grep -E '^DEFAULT_IMAGE=' "${GITM_GPU_CONFIG}" | cut -d= -f2)}"
printf '{"gitm_sha":"%s","built":"new"}\n' "$sha" > "$img.tmp" && mv -f "$img.tmp" "$img"
exit "${BUILD_IMAGE_FAIL:-0}"
BI
  chmod +x "$ROOT/bundle/h200/build-image.sh"
  printf 'WHEELBYTES\n' > "$ROOT/bundle/gitm_labs-0.0.0-py3-none-any.whl"
  ( cd "$ROOT/bundle"; if command -v sha256sum >/dev/null 2>&1; then sha256sum gitm_labs-0.0.0-py3-none-any.whl; else shasum -a 256 gitm_labs-0.0.0-py3-none-any.whl; fi ) \
    | awk '{print $1"  gitm_labs-0.0.0-py3-none-any.whl"}' > "$ROOT/bundle/gitm_labs-0.0.0-py3-none-any.whl.sha256"
  cat > "$ROOT/stubs/unsquashfs" <<'US'
#!/usr/bin/env bash
img=""; for a in "$@"; do case "$a" in -*|etc/*) ;; *) img="$a";; esac; done
cat "$img" 2>/dev/null
US
  cat > "$ROOT/stubs/enroot" <<'EN'
#!/usr/bin/env bash
case "${1:-}" in create) exit 0 ;; start) echo "0.1.14" ;; remove) exit 0 ;; *) exit 0 ;; esac
EN
  printf '#!/usr/bin/env bash\nexit 0\n' > "$ROOT/stubs/squeue"
  cat > "$ROOT/stubs/ssh" <<'SSHX'
#!/usr/bin/env bash
cmd="${@: -1}"
case "$cmd" in
  *"gitm-deploy-apply install"*)  exit "${INSTALL_RC:-0}" ;;
  *"gitm-deploy-apply verify"*)   exit "${VERIFY_RC:-0}" ;;
  *"gitm-deploy-apply rollback"*) echo "ROLLBACK" >> "${POLICY_LOG:-/dev/null}"; exit 0 ;;
  *) exit 0 ;;
esac
SSHX
  printf '#!/usr/bin/env bash\nexit 0\n' > "$ROOT/stubs/scp"
  # mock pip: enforce wheel-filename validity (name-version-pyver-abi-platform.whl,
  # >=5 dash-separated parts). Rejects a renamed wheel like gitm-pkg.whl.
  cat > "$ROOT/stubs/pip" <<'PIP'
#!/usr/bin/env bash
target=""
for a in "$@"; do case "$a" in install|-q|--force-reinstall|--no-deps|-*) ;; *) target="$a";; esac; done
path="${target%%\[*}"   # strip [extras]
case "$path" in
  *.whl)
    base="$(basename "$path")"; stem="${base%.whl}"
    IFS='-' read -r -a p <<< "$stem"
    if [ "${#p[@]}" -lt 5 ]; then echo "ERROR: Invalid wheel filename (wrong number of parts): '$base'" >&2; exit 1; fi
    echo "pip(mock): ok $base" ;;
  *) echo "pip(mock): ok ($path)" ;;
esac
PIP
  chmod +x "$ROOT/stubs/"*
  export GITM_ALLOW_NONROOT=1
  export GITM_DEPLOY_TXN_ROOT="$ROOT/txnroot"
  export GITM_GPU_CONFIG="$ROOT/etc/gitm-gpu/config"
  export GITM_DEPLOYED_MARKER="$ROOT/etc/gitm-gpu/deployed-gitm"
  export GITM_SCRIPT_DST_DIR="$ROOT/usr/local/bin"
  export ENROOT_DATA_PATH="$ROOT/enroot" ENROOT_CACHE_PATH="$ROOT/enroot" ENROOT_RUNTIME_PATH="$ROOT/enroot"
  export PATH="$ROOT/stubs:$PATH"
  export BUILD_IMAGE_FAIL=0 HEALTH_FAIL="" INSTALL_RC=0 VERIFY_RC=0
  export GITM_BUILD_ARGS_LOG="$ROOT/build-args.log"; : > "$GITM_BUILD_ARGS_LOG"
  unset POLICY_LOG
  BUNDLE="$ROOT/bundle"; IMG="$ROOT/images/gitm-vllm.sqsh"; WHEEL="$ROOT/bundle/gitm_labs-0.0.0-py3-none-any.whl"
}
build_repo(){ local R="$1/repo"; mkdir -p "$R/scripts/deployment" "$R/deploy/h200" "$R/dist"
  cp "$DEPLOY_DIR"/{lib.sh,install.sh,verify.sh,rollback.sh,deploy.sh} "$R/scripts/deployment/"
  cp "$REAL_BUILD_IMAGE" "$R/deploy/h200/build-image.sh"
  printf 'W\n' > "$R/dist/w.whl"
  ( cd "$R/dist"; if command -v sha256sum >/dev/null 2>&1; then sha256sum w.whl; else shasum -a 256 w.whl; fi ) | awk '{print $1"  w.whl"}' > "$R/dist/w.whl.sha256"
  REPO="$R"; RWHEEL="$R/dist/w.whl"; }
ins(){ bash "$BUNDLE/deployment/install.sh" --wheel "$WHEEL" --sha "$NEWSHA" --bundle "$BUNDLE" "$@"; }
ver(){ bash "$BUNDLE/deployment/verify.sh" --sha "$NEWSHA" "$@"; }
rbk(){ bash "$BUNDLE/deployment/rollback.sh" "$@"; }
mpath(){ echo "$GITM_DEPLOY_TXN_ROOT/txn/$1/manifest.json"; }

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
echo "deploy-pipeline tests (isolated fake node root)"

# --- happy path -------------------------------------------------------------
setup_env "$TMP/happy"
out="$(ins 2>&1)"; rc=$?
[ $rc -eq 0 ] && [ "$(img_sha "$IMG")" = "$NEWSHA" ] && ok "happy: install bakes new image (rc0)" || bad "happy: install" "$out rc=$rc"
{ grep -q -- '--refresh' "$GITM_BUILD_ARGS_LOG" && grep -q -- "--out $IMG" "$GITM_BUILD_ARGS_LOG"; } && ok "refresh-path: install.sh passes --refresh --out <configured image>" || bad "refresh-path: build-image args wrong" "$(cat "$GITM_BUILD_ARGS_LOG")"
ver >/dev/null 2>&1 && ok "happy: verify passes" || bad "happy: verify"
grep -q '"state":"verified"' "$GITM_DEPLOY_TXN_ROOT"/txn/*/manifest.json && ok "happy: manifest=verified" || bad "happy: manifest state"

# --- fix1: REAL build-image.sh honors install.sh's exact flags --------------
setup_env "$TMP/contract"
out="$(GITM_BUILD_DRYRUN=1 bash "$REAL_BUILD_IMAGE" --refresh --gitm-wheel "$WHEEL" --gitm-sha "$NEWSHA" 2>&1)"; rc=$?
[ $rc -eq 0 ] && printf '%s' "$out" | grep -q "contract OK" && ok "contract: REAL build-image accepts install.sh flags" || bad "contract: real parser rejected install flags" "rc=$rc; $out"
GITM_BUILD_DRYRUN=1 bash "$REAL_BUILD_IMAGE" --bogus 2>/dev/null && bad "contract: accepted unknown flag" || ok "contract: REAL build-image rejects unknown flag"
GITM_BUILD_DRYRUN=1 bash "$REAL_BUILD_IMAGE" --refresh --gitm-sha "$NEWSHA" 2>/dev/null && bad "contract: accepted missing --gitm-wheel" || ok "contract: REAL build-image requires --gitm-wheel/--gitm-src"
# fix2: --refresh honors --out (configured image path), not the hardcoded default
out="$(GITM_BUILD_DRYRUN=1 bash "$REAL_BUILD_IMAGE" --out "$IMG" --refresh --gitm-wheel "$WHEEL" --gitm-sha "$NEWSHA" 2>&1)"; rc=$?
[ $rc -eq 0 ] && printf '%s' "$out" | grep -q "out=$IMG" && ok "contract: build-image --refresh honors --out (configured image)" || bad "contract: --out ignored" "rc=$rc; $out"
# fix1/fix3: wheel staged under its REAL basename; mock pip accepts it...
printf '%s' "$out" | grep -q "pip install /gitm-wheel/gitm_labs-0.0.0-py3-none-any.whl" && ok "contract: wheel installed under real basename (/gitm-wheel/<name>)" || bad "contract: wrong install spec" "$out"
# ...and a mangled basename (the old /gitm-pkg.whl bug) is REJECTED by pip
mangled="$BUNDLE/gitm-pkg.whl"; cp "$WHEEL" "$mangled"
GITM_BUILD_DRYRUN=1 bash "$REAL_BUILD_IMAGE" --gitm-wheel "$mangled" --gitm-sha "$NEWSHA" 2>/dev/null && bad "contract: mock pip accepted mangled wheel name" || ok "contract: mangled wheel basename REJECTED by pip filename guard"

# --- 1. missing bundle ------------------------------------------------------
setup_env "$TMP/missing"; rm -f "$BUNDLE/h200/build-image.sh"
out="$(ins 2>&1)"; rc=$?
[ $rc -eq 10 ] && ok "missing-bundle: exit 10 (preflight)" || bad "missing-bundle: want rc10" "rc=$rc; $out"
[ "$(img_sha "$IMG")" = "$OLDSHA" ] && ok "missing-bundle: image untouched" || bad "missing-bundle: image changed"
[ ! -e "$GITM_DEPLOY_TXN_ROOT/current" ] && ok "missing-bundle: no transaction opened" || bad "missing-bundle: txn opened"

# --- 2. failed preflight (bad checksum) + rollback no-op --------------------
setup_env "$TMP/badsum"; printf 'deadbeef  gitm_labs-0.0.0-py3-none-any.whl\n' > "$WHEEL.sha256"
out="$(ins 2>&1)"; rc=$?
[ $rc -eq 10 ] && ok "bad-checksum: exit 10 (preflight)" || bad "bad-checksum: want rc10" "rc=$rc; $out"
[ "$(img_sha "$IMG")" = "$OLDSHA" ] && ok "bad-checksum: NO mutation" || bad "bad-checksum: image changed"
out="$(rbk 2>&1)"; rc=$?
[ $rc -eq 0 ] && printf '%s' "$out" | grep -q "nothing to do" && ok "bad-checksum: rollback clean no-op" || bad "bad-checksum: rollback not no-op" "rc=$rc; $out"

# --- fix2: backup write failure -> abort pre-mutation, exit 10 --------------
setup_env "$TMP/bkfail"
printf 'OLD\n' > "$GITM_SCRIPT_DST_DIR/gitm-job"; chmod 000 "$GITM_SCRIPT_DST_DIR/gitm-job"
out="$(ins 2>&1)"; rc=$?
chmod 644 "$GITM_SCRIPT_DST_DIR/gitm-job"
[ $rc -eq 10 ] && printf '%s' "$out" | grep -qi "backup failed" && ok "backup-fail: aborts pre-mutation (exit 10)" || bad "backup-fail: want rc10+backup msg" "rc=$rc; $out"
[ "$(img_sha "$IMG")" = "$OLDSHA" ] && ok "backup-fail: image unchanged (no mutation)" || bad "backup-fail: image changed"

# --- 3. partial install -> scoped rollback; state only rolled_back on success
setup_env "$TMP/partial"; export BUILD_IMAGE_FAIL=1
out="$(ins 2>&1)"; rc=$?
[ $rc -eq 1 ] && ok "partial: install exits 1 (post-mutation)" || bad "partial: want rc1" "rc=$rc; $out"
id="$(cat "$GITM_DEPLOY_TXN_ROOT/current")"; grep -q '"state":"installing"' "$(mpath "$id")" && ok "partial: state=installing (NOT installed)" || bad "partial: wrong state" "$(cat "$(mpath "$id")" 2>&1)"
export BUILD_IMAGE_FAIL=0
out="$(rbk 2>&1)"; rc=$?
[ $rc -eq 0 ] && [ "$(img_sha "$IMG")" = "$OLDSHA" ] && ok "partial: rollback restores OLD image" || bad "partial: rollback" "rc=$rc sha=$(img_sha "$IMG"); $out"
grep -q '"state":"rolled_back"' "$(mpath "$id")" && ok "partial: state=rolled_back only after success" || bad "partial: state"

# --- fix3: failed rollback leaves state unchanged (retryable) ---------------
setup_env "$TMP/rbfail"; export BUILD_IMAGE_FAIL=1
ins >/dev/null 2>&1; id="$(cat "$GITM_DEPLOY_TXN_ROOT/current")"
rm -f "$GITM_DEPLOY_TXN_ROOT/txn/$id/backup/image.sqsh"   # corrupt backup -> restore fails
out="$(rbk 2>&1)"; rc=$?
{ [ $rc -ne 0 ] && ! grep -q '"state":"rolled_back"' "$(mpath "$id")"; } && ok "rollback-fail: nonzero + state NOT rolled_back (retryable)" || bad "rollback-fail: state wrongly advanced" "rc=$rc"

# --- 4. failed verification -> scoped rollback ------------------------------
setup_env "$TMP/verfail"; ins >/dev/null 2>&1
HEALTH_FAIL=driver ver >/dev/null 2>&1 && bad "verify-fail: verify should fail" || ok "verify-fail: verify exits 1 on health failure"
out="$(rbk 2>&1)"; rc=$?
[ $rc -eq 0 ] && [ "$(img_sha "$IMG")" = "$OLDSHA" ] && ok "verify-fail: rollback restores OLD image" || bad "verify-fail: rollback" "rc=$rc sha=$(img_sha "$IMG")"

# --- fix5: missing health-check.sh FAILS verification -----------------------
setup_env "$TMP/nohc"; ins >/dev/null 2>&1
rm -f "$GITM_SCRIPT_DST_DIR/health-check.sh"
out="$(ver 2>&1)"; rc=$?
[ $rc -eq 1 ] && printf '%s' "$out" | grep -q "health-check.sh not found" && ok "no-healthcheck: verify FAILS (not a warning)" || bad "no-healthcheck: want fail" "rc=$rc; $out"

# --- 5. stale .prev / .bak-* present -> untouched ---------------------------
setup_env "$TMP/stale"
printf '{"gitm_sha":"%s","built":"STALE"}\n' "cccccccccccccccccccccccccccccccccccccccc" > "$IMG.prev"
printf '#!/bin/sh\necho STALE-BAK\n' > "$GITM_SCRIPT_DST_DIR/gitm-job.bak-20200101"
cp "$IMG.prev" "$TMP/stale/prev.snapshot"
export BUILD_IMAGE_FAIL=1; ins >/dev/null 2>&1
out="$(rbk 2>&1)"
[ "$(img_sha "$IMG")" = "$OLDSHA" ] && ok "stale: image restored from TXN backup, not .prev" || bad "stale: wrong image"
cmp -s "$IMG.prev" "$TMP/stale/prev.snapshot" && ok "stale: .prev untouched" || bad "stale: .prev modified"
grep -q STALE-BAK "$GITM_SCRIPT_DST_DIR/gitm-job.bak-20200101" 2>/dev/null && ok "stale: .bak-* untouched" || bad "stale: .bak-* touched"
printf '%s' "$out" | grep -q "bak-20200101" && bad "stale: rollback referenced a .bak-*" || ok "stale: rollback never referenced .bak-*"

# --- fix7: rollback restores marker (no gitm_sha:unknown) -------------------
setup_env "$TMP/marker"
printf '{"gitm_sha":"%s","deploy_id":"prior","installed":"x"}\n' "$OLDSHA" > "$GITM_DEPLOYED_MARKER"
export BUILD_IMAGE_FAIL=1; ins >/dev/null 2>&1
rbk >/dev/null 2>&1
[ "$(img_sha "$GITM_DEPLOYED_MARKER")" = "$OLDSHA" ] && ok "marker: rollback restores prior marker (sha=OLD, not unknown)" || bad "marker: wrong marker" "$(cat "$GITM_DEPLOYED_MARKER" 2>&1)"

# --- 6. repeated rollback idempotent ----------------------------------------
setup_env "$TMP/idem"; export BUILD_IMAGE_FAIL=1
ins >/dev/null 2>&1; rbk >/dev/null 2>&1; s1="$(img_sha "$IMG")"
out="$(rbk 2>&1)"; rc=$?
[ $rc -eq 0 ] && printf '%s' "$out" | grep -qi "already rolled back" && ok "idempotent: 2nd rollback no-op (exit0)" || bad "idempotent: 2nd rollback" "rc=$rc; $out"
[ "$(img_sha "$IMG")" = "$s1" ] && [ "$s1" = "$OLDSHA" ] && ok "idempotent: image unchanged by 2nd rollback" || bad "idempotent: image changed"

# --- fix8: prune keeps only newest N txn dirs -------------------------------
setup_env "$TMP/prune"
for i in 1 2 3 4 5; do
  printf 'W%s\n' "$i" > "$WHEEL"
  ( cd "$BUNDLE"; if command -v sha256sum >/dev/null 2>&1; then sha256sum gitm_labs-0.0.0-py3-none-any.whl; else shasum -a 256 gitm_labs-0.0.0-py3-none-any.whl; fi ) | awk '{print $1"  gitm_labs-0.0.0-py3-none-any.whl"}' > "$WHEEL.sha256"
  ins >/dev/null 2>&1; sleep 1
done
n="$(ls -1 "$GITM_DEPLOY_TXN_ROOT/txn" | wc -l | tr -d ' ')"
[ "$n" -le 3 ] && ok "prune: kept only newest 3 txn dirs (found $n)" || bad "prune: too many txn dirs ($n)"

# --- 7. prior transaction untouched by a preflight-failed new install -------
setup_env "$TMP/prior"; ins >/dev/null 2>&1; ver >/dev/null 2>&1
A="$(cat "$GITM_DEPLOY_TXN_ROOT/current")"
printf 'deadbeef  gitm_labs-0.0.0-py3-none-any.whl\n' > "$WHEEL.sha256"
ins >/dev/null 2>&1
{ [ "$(cat "$GITM_DEPLOY_TXN_ROOT/current")" = "$A" ] && grep -q '"state":"verified"' "$(mpath "$A")"; } && ok "prior-txn: preflight-failed install leaves prior verified txn intact" || bad "prior-txn: prior disturbed"

# --- fix6: deploy.sh rollback POLICY (stubbed ssh/scp, NON-dry-run) ---------
policy(){ # name install_rc verify_rc expect_rollback(yes/no) expect_deploy_fail(0/1)
  local name="$1" irc="$2" vrc="$3" exp_rb="$4" exp_fail="$5"
  setup_env "$TMP/pol_$name"; build_repo "$TMP/pol_$name"
  export POLICY_LOG="$TMP/pol_$name/rb.log"; : > "$POLICY_LOG"
  export DEPLOY_NODES="gitm-deploy@n1"; : > "$TMP/pol_$name/key"; : > "$TMP/pol_$name/kh"
  export DEPLOY_SSH_KEY="$TMP/pol_$name/key" DEPLOY_KNOWN_HOSTS="$TMP/pol_$name/kh"
  export INSTALL_RC="$irc" VERIFY_RC="$vrc"
  bash "$REPO/scripts/deployment/deploy.sh" --wheel "$RWHEEL" --sha "$NEWSHA" >/dev/null 2>&1; local drc=$?
  local got_rb=no; grep -q ROLLBACK "$POLICY_LOG" && got_rb=yes
  if [ "$got_rb" = "$exp_rb" ]; then ok "policy[$name]: rollback=$got_rb (expected $exp_rb)"; else bad "policy[$name]: rollback=$got_rb expected $exp_rb"; fi
  local okok=no
  if { [ "$exp_fail" = 1 ] && [ $drc -ne 0 ]; } || { [ "$exp_fail" = 0 ] && [ $drc -eq 0 ]; }; then okok=yes; fi
  if [ "$okok" = yes ]; then ok "policy[$name]: deploy exit as expected (rc=$drc)"; else bad "policy[$name]: deploy exit wrong (rc=$drc exp_fail=$exp_fail)"; fi
  unset POLICY_LOG INSTALL_RC VERIFY_RC DEPLOY_NODES DEPLOY_SSH_KEY DEPLOY_KNOWN_HOSTS
}
policy preflight10 10 0 no  1
policy lock11      11 0 no  1
policy postmut1    1  0 yes 1
policy verifyfail  0  1 yes 1
policy success     0  0 no  0

echo
echo "RESULT: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
