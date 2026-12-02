# Fast-JEPA DLC launcher

This launcher follows the single-node workflow used by
`/disk1/train_scr/scripts/opendm/opendm_train.sh` on Host 4080.

It targets one DLC Worker Pod with two GPUs. Training enters
`scripts/train_forklift_distributed.sh`; that script creates the processes.
The dataset is `origin/train`, the image field is `undistorted_image`,
and the two trajectory targets form 16 by 7 values per sample.

## 1. Preview without changing anything

Host: 4080. Working directory: `/home/yyh/project/Fast-JEPA`.

The default preview needs only Python 3, Git and this local clone. It does not
need cloud access, a registered PAI project or a prepared snapshot.

For preparation and submission, enter 4080 from Windows with the already
configured SSH agent forwarded:

```powershell
ssh -A 4080
```

Keep that session for the following commands. The Windows agent must already
hold the authorized cloud key. Validation found that direct 4080-to-cloud
public-key authentication failed, while the forwarded-agent session reached
`139.224.9.204:1011` successfully. No private key is copied to 4080, and no
SSH configuration change is required.

```bash
bash tools/dlc/fast_jepa_train.sh --label forklift-ddp-smoke
```

Preview prints the source commit, exact UserCommand, image, resources,
snapshot path and output path. It does not write files, create a snapshot,
publish an image, or create a DLC job. All options are listed by `--help`.
The defaults are 2 GPUs, 8 CPUs and 48 GiB memory per GPU, 96 GiB shared
memory, 10 optimization steps, batch 64 per GPU, window 256 and 8 loaders.
GPU batch 64 means global batch 128.

## 2. Register the project and prepare committed code

The existing PAI CLI is
`/home/yyh/project/aliyun/aliyun_agent/scripts/pai`.
Register `tools/dlc/fast-jepa.ini` as that tool's
`projects/fast-jepa.ini`. The launcher checks the registered repository,
runtime, image and root paths exactly. It does not modify the PAI tool
or copy credentials. Do not use the opendm project entry for Fast-JEPA.

The PAI CLI and its existing seer-group account authentication must be usable.
The account supplies its configured CPFS mount and quota. Agent forwarding
provides the SSH hop; it does not replace the PAI API authentication.

Code review, committing and synchronization must happen before preparation.
Host 4080 and the cloud repository must contain the same commit.
The local worktree must be clean. Preparation never commits, pushes,
changes permissions on the main repository, or forces an existing snapshot.

```bash
bash tools/dlc/fast_jepa_train.sh --label forklift-ddp-smoke --prepare
```

This explicit action calls `pai sync code --lock` with the cloud host
`139.224.9.204:1011` and the Fast-JEPA project. It creates a code snapshot
under `/mnt/data/usr/yuanyh/codes/runs`, then stores the exact plan and
UserCommand under `.cache/dlc/forklift-ddp-smoke/` on 4080.
It does not create a DLC job. Reusing a prepared label is an error.

Code snapshots contain code only. Their environment is explicitly
`FAST_JEPA_RUNTIME_ROOT=/mnt/data/usr/yuanyh/Fast-JEPA`;
the runtime must already provide `.venv/bin/python` and the installed
`.libs` graphics libraries. The image is the same tagged PyTorch
2.7.1/Python 3.10/CUDA 12.8 base image recorded for the development machine.
The base image alone does not contain all project dependencies.
Dataset and runtime availability are checked on the cloud host before
preparation and submission.

Training output is outside the snapshot, under
`/mnt/data/usr/yuanyh/runs/<timestamp>-<label>`.
Decoded caches are under `/mnt/data/usr/yuanyh/cache/fast-jepa`.
Snapshot runtime files and caches must not be written into read-only code.
The launcher does not reimplement any cache behavior.

## 3. Submit the exact prepared plan

Creating a DLC job allocates cloud resources. Run this only after reviewing
the preview and prepared plan:

```bash
bash tools/dlc/fast_jepa_train.sh --label forklift-ddp-smoke --submit
```

Repeat exactly the same options used with `--prepare`, including any
custom resource, data, runtime or training parameters. Submission loads
the saved timestamp and paths rather than generating another experiment.
It verifies the source commit, prepared command and remote snapshot,
then calls `pai dlc create --yes`.

A submission-attempt marker prevents accidental duplicate jobs.
After any attempted submission, check the existing DLC task rather than
rerunning this label. Do not delete the marker until you have confirmed
whether a task was created.

Current verification covers rendering, option validation and submission
guards. No DLC job has been submitted by this change, and the base image
plus external runtime have not been verified inside a DLC container.
