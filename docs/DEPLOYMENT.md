# GitM automated deployment (gm1, gm2)

Automated CI/CD that builds and tests a gitm wheel once a day from `main` and
deploys it to the H200 nodes — with **no personal GitHub credentials, PATs, or
personal SSH keys on either node**, verified installation, and a safe rollback.

> **Status:** the workflow and scripts are in the repo and run build+test today.
> The **deploy** job is inert until an admin completes the one-time setup in
> [Admin one-time setup](#admin-one-time-setup) (a self-hosted runner, the
> `gitm-deploy` account/key, two repo secrets, and a variable).

## Architecture

The important fact that shapes this design: **gitm is not a host Python package on
the nodes.** `import gitm` fails on the host; `pip show gitm-labs` is empty. gitm
runs **inside the job container image** (`/var/lib/gitm/images/gitm-vllm.sqsh`),
and the node tooling (`gitm-job`, `gitm-node-health`, …) are standalone scripts in
`/usr/local/bin` sourced from `deploy/h200/`. So "deploy latest gitm" means two
things, neither of which is a host `pip install`:

| Unit | What | How it's deployed |
|------|------|-------------------|
| **Container image** | the gitm engine jobs run in | rebuilt with the tested wheel, **atomic `.sqsh` swap** |
| **Node scripts** | `deploy/h200/*` → `/usr/local/bin` | copied, with per-file backups |

```text
daily @ 09:00 UTC (or workflow_dispatch) · main
        │
        ▼  GitHub-hosted runners (deploy-gitm.yml)
   test (pytest 3.10, 3.12)  →  build wheel (python -m build)  →  upload artifact  (keyed to commit SHA)
        │
        ▼  self-hosted runner  [self-hosted, gitm-deploy]  (repo secrets)
   deploy.sh  ── gm1 first, then gm2 ──►  install.sh → verify.sh  (rollback.sh on failure)
        │
        ▼
   image baked from the tested wheel (no repo fetch, no credential in the image or any job container)
```

Why the wheel is baked into the image rather than fetched on the node: the repo is
private, so the node can't `pip install` from it without a credential. CI already
has the tested source, so it builds the wheel once and ships **that**; the node
never needs repo access. (`build-image.sh` also supports `--gitm-src` and a
read-only deploy key — see PR #256 — but `--gitm-wheel` is the deploy path.)

## CI/CD workflow (`.github/workflows/deploy-gitm.yml`)

- **Triggers:** `push` to `main` (i.e. merged PRs) and manual `workflow_dispatch`
  (with a `dry_run` toggle). **Never** `pull_request` — untrusted PR code is never
  built or deployed.
- **`test`**: full `pytest` on Python 3.10 and 3.12.
- **`build`**: `python -m build --wheel`, sha256 the wheel, upload as
  `gitm-wheel-<commit-sha>` (30-day retention). Only a wheel that passed `test`
  can be deployed.
- **`deploy`**: runs on `[self-hosted, gitm-deploy]` (repo-level secrets).
  Downloads the tested wheel and runs `scripts/deployment/deploy.sh`.
- **Permissions:** `contents: read` only. **Concurrency:** one production deploy at
  a time (`cancel-in-progress: false`), so deploys serialize instead of overlapping.

## Deployment scripts (`scripts/deployment/`)

| Script | Runs on | Does |
|--------|---------|------|
| `deploy.sh` | runner | ships the wheel + scripts to each node, calls install/verify, rolls back + stops on failure. Sequential gm1→gm2. `--dry-run` prints actions only. |
| `install.sh` | node (root) | preserves the current image (hardlink `.prev`), bakes the wheel via `build-image.sh --gitm-wheel`, syncs changed `deploy/h200` scripts (with backups), records the deployed SHA. Non-disruptive (GPU-void build + atomic swap). |
| `verify.sh` | node (root) | hard-gates on: image marker SHA == commit, gitm importable *inside the image*, node health check. A **power_cap-only** health failure is a warning (load-sensitive), not a gate. |
| `rollback.sh` | node (root) | restores the `.prev` image and the latest script backups, re-verifies. Touches only gitm artifacts. |

## Admin one-time setup

These require org/node admin and are **not** done by CI or by any automated agent.
Nothing here puts a personal credential on a node.

### 1. Deployment runner

Provision an **org-managed self-hosted runner** that has network reach to gm1/gm2
(the nodes are private; GitHub-hosted runners cannot and must not SSH in). Register
it with the label **`gitm-deploy`**. Prefer a dedicated host, **not** one of the
H200 nodes.

Required network access: outbound SSH (tcp/22) from the runner to gm1 and gm2 only.
No inbound access to the nodes from GitHub is opened.

### 2. `gitm-deploy` account + deploy key (on each node)

```bash
# On an admin workstation — generate a dedicated deploy key (NOT a personal key):
ssh-keygen -t ed25519 -C "gitm-deploy" -f gitm-deploy -N ""

# On each node (gm1, gm2) — least-privilege deploy account:
sudo useradd -m -s /bin/bash gitm-deploy
sudo install -d -m 700 -o gitm-deploy -g gitm-deploy /home/gitm-deploy/.ssh
sudo tee /home/gitm-deploy/.ssh/authorized_keys < gitm-deploy.pub >/dev/null
sudo chown gitm-deploy:gitm-deploy /home/gitm-deploy/.ssh/authorized_keys
sudo chmod 600 /home/gitm-deploy/.ssh/authorized_keys

# Scope sudo to a FIXED root-owned wrapper with FIXED mode words (no wildcards —
# this sudo build rejects wildcards in command arguments). The wrapper reads the
# staged wheel/sha from ~gitm-deploy/stage and runs install/verify/rollback.
sudo install -m 0755 -o root -g root gitm-deploy-apply /usr/local/sbin/gitm-deploy-apply
# Validate BEFORE installing so a bad fragment can never wedge sudo:
printf '%s\n' 'gitm-deploy ALL=(root) NOPASSWD: /usr/local/sbin/gitm-deploy-apply install, /usr/local/sbin/gitm-deploy-apply verify, /usr/local/sbin/gitm-deploy-apply rollback' > /tmp/sd
sudo visudo -cf /tmp/sd && sudo install -m 0440 -o root -g root /tmp/sd /etc/sudoers.d/gitm-deploy
```

(The `setup-gitm-deploy.sh` helper does all of the above — account, key, wrapper, and the validated sudoers — on both nodes in one run.)

Keep the **private** key only in the runner's secret store (below). Do not commit
it; do not copy it to the nodes.

### 3. GitHub repo secrets + variable

Repo-level (no Environment — the deploy job runs only on the daily schedule /
`workflow_dispatch` from main, on the self-hosted runner). Set with `gh`:

- `GITM_DEPLOY_SSH_KEY` — the deploy **private** key (secret).
- `GITM_DEPLOY_KNOWN_HOSTS` — `ssh-keyscan` of both nodes (secret); the scripts
  enforce `StrictHostKeyChecking=yes`.
- `GITM_DEPLOY_NODES` — ordered ssh targets (variable), e.g.
  `gitm-deploy@gm1.internal gitm-deploy@gm2.internal`.

(For a manual approval gate later, add a `production` Environment, move the two
secrets into it, and put `environment: production` back on the deploy job — needs a
token/role with the Environments permission.)

## Manual deployment (runbook / break-glass)

From the runner (or any host with the deploy key + network access):

```bash
# dry-run first (changes nothing on the nodes):
DEPLOY_NODES="gitm-deploy@gm1.internal gitm-deploy@gm2.internal" \
DEPLOY_SSH_KEY=~/.ssh/gitm-deploy DEPLOY_KNOWN_HOSTS=~/.ssh/gitm_known_hosts \
  bash scripts/deployment/deploy.sh --wheel dist/gitm_labs-*.whl --sha <commit-sha> --dry-run

# real run (drop --dry-run):
DEPLOY_NODES=... DEPLOY_SSH_KEY=... DEPLOY_KNOWN_HOSTS=... \
  bash scripts/deployment/deploy.sh --wheel dist/gitm_labs-*.whl --sha <commit-sha>
```

Build the wheel locally with `python -m build --wheel` (hatchling backend).

## Rollback

- **Automatic:** if `install.sh` or `verify.sh` fails on a node, `deploy.sh` runs
  `rollback.sh` on that node and stops.
- **Manual:** `sudo bash scripts/deployment/rollback.sh` on the node restores the
  previous image (`$IMAGE.prev`) and the latest script backups, then re-verifies.
- **Partial-rollout policy:** deploy is sequential (gm1 then gm2). If gm2 fails
  after gm1 succeeded, gm2 is rolled back and gm1 is **left on the new version**.
  That's intentional (one good node beats two down). To restore a uniform version,
  run `rollback.sh` on gm1 too. `deploy.sh` prints this explicitly on partial
  failure.

## Verify which commit is installed on a node

```bash
# baked into the image (authoritative for the gitm the jobs run):
sudo unsquashfs -cat /var/lib/gitm/images/gitm-vllm.sqsh etc/gitm-image-version
# and the last deploy record:
sudo cat /etc/gitm-gpu/deployed-gitm
```

Both report `{"gitm_sha": "...", ...}`. The image marker is the source of truth.

## Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `deploy` job stays queued forever | no `gitm-deploy` self-hosted runner registered (see setup #1). |
| `DEPLOY_KNOWN_HOSTS unreadable` / host-key errors | populate `GITM_DEPLOY_KNOWN_HOSTS` via `ssh-keyscan`; the scripts refuse `StrictHostKeyChecking=no`. |
| `verify: [FAIL] image marker SHA != expected` | the image didn't rebuild (check `build-image.sh` output / disk). The old image is still live; investigate before retry. |
| `verify: [warn] power_cap only` | load-sensitive health signal while another job runs the GPUs — not a failure; the deploy continues. |
| wheel fetch/install fails in the image | confirm the node's source vLLM image exists (`vllm_vllm-openai_latest.sqsh`) and there's ~40 GB free. |
| need to prove no secrets leaked | scripts never echo the key; CI masks secrets; grep the run logs for the key fingerprint to confirm. |

## Guarantees

- No personal credentials on the nodes; the deploy identity is a dedicated,
  least-privilege account + key held only by the runner.
- Only tested `main` builds deploy; PR code never reaches the runner or nodes.
- Every deploy is verified; a failed deploy rolls back and cannot report success.
- The image swap is atomic and GPU-void, so running jobs are never disrupted.
