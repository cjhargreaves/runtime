# gitm deploy pipeline — transactional, rollback-safe

Runs on the deployment runner (`deploy.sh`) and on each H200 node via the fixed
root wrapper `/usr/local/sbin/gitm-deploy-apply {install|verify|rollback}`.

## Why this was hardened (ENG-192, Nov 29 incident)

A real deploy failed at install and its rollback **reverted gm1 by weeks**. Two
root causes:

1. **Bundle path mismatch.** `deploy.sh` staged `deploy/h200` to `$STAGE/h200`,
   but `install.sh` looked for `$STAGE/deploy/h200` → died `bundle missing
   deploy/h200` and never baked.
2. **Destructive rollback.** `rollback.sh` restored a bare `$IMAGE.prev` (a
   months-old image) and the newest `*.bak-*` of each script (any ad-hoc backup),
   and `deploy.sh` ran rollback even when install failed at preflight having
   changed nothing.

## The model now

A deploy is a **transaction** `TXN_ROOT/txn/<UTC>-<sha12>/` with:

- `manifest.json` — `{deploy_id, git_sha, wheel, state, created, updated}` where
  state ∈ `staged → installing → installed → verified` or `rolled_back`.
- `files.tsv` — the **ledger**: one row per file this txn modifies
  (`kind, live_path, backup_path, pre_sha256, pre_perms, pre_existed`).
- `backup/` — per-transaction backups (image hardlink + script copies).
- `TXN_ROOT/current` — points at the active transaction.

### Guarantees

| Property | How |
|---|---|
| Complete bundle validated **before any mutation** | `install.sh` preflight checks `deployment/`, `h200/build-image.sh`, wheel + sha256 **match**; fails with **exit 10**, nothing changed |
| Lock busy = no mutation | **exit 11** |
| Transaction-scoped backups | per-`deploy_id` dir, never generic `.prev`/`.bak-*` |
| Rollback restores **only this txn's** files | driven by `files.tsv`; checksum-verified |
| Never touches stale `.prev`/`.bak-*` | they are never read |
| No rollback when preflight failed | `deploy.sh` skips rollback on exit 10/11; `rollback.sh` is a no-op when state=`staged`/no txn |
| Idempotent rollback | no-op once state=`rolled_back` |
| Dry-run cannot mutate | `deploy.sh` `run()` guard + `install.sh`/`rollback.sh` honor `--dry-run` |
| No overlapping installs | portable mkdir-lock (`$TXN_ROOT/.lock`) + workflow `concurrency` group |

### install.sh exit codes

`0` ok · `10` preflight failure (no mutation — caller must NOT roll back) ·
`11` lock busy (no mutation) · `1` failed after mutation (caller should roll back) · `2` usage.

## Tests

```
bash scripts/deployment/tests/run-tests.sh
```

Runs the full lifecycle against an **isolated fake node root** (stubbed
`ssh/scp/enroot/unsquashfs/build-image.sh/squeue/health-check`, no sudo, no real
nodes), covering: missing bundle, failed preflight (asserts no mutation + no
rollback), partial install, failed verification, stale `.prev`/`.bak-*` present
(asserts untouched), and repeated rollback (idempotent).
