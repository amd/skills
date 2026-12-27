# The execution environment: `scripts/nd`

Read in step 1. Every GPU command goes through ONE entry point, `<REPO_ROOT>/scripts/nd` (below: `nd`), over two independent layers chosen by a **profile**:

| layer | values | what it owns |
|---|---|---|
| `RUNTIME` | `docker` `podman` `apptainer` `native` | the model's image on a node: pull / load / build, mounts, uid, devices, env, graceful stop |
| `SCHED` | `slurm` `local` | getting GPUs: submit, state, stop, the job's log |

Built-in profiles: `scripts/env/profiles/{local-docker,local-podman,local-venv,slurm-docker,slurm-apptainer}.env`. Site profiles go in `${ND_PROFILE_DIR:-${XDG_CONFIG_HOME:-~/.config}/numeric-doctor/profiles}/<name>.env`, searched first. A new site is one new profile file (copy the closest; knobs documented in the header of `scripts/env/runtime_<RUNTIME>.sh` and `sched_<SCHED>.sh`), never a new script.

## `<ENV>` -- the investigation's profile (step 1)

```bash
<REPO_ROOT>/scripts/nd profile <site> --art <ARTIFACT_DIR> IMAGE=<image from RUN_SCRIPT> [K=V ...]
export ND_ENV=<ARTIFACT_DIR>/env.sh        # = <ENV>; every later command uses it
nd info                                     # resolved layers, image, repo + artifact paths as the runtime sees them
```

Overlay on the site profile what the run script says: `RUNTIME` (its `docker run` / `apptainer exec` / venv), `IMAGE` (or `SIF=<file>`, or `VENV=<dir>`), `IMAGE_TAR` (an image archive the node may need to load), `APPTAINER_FLAGS` (the run script's own flags, the whole value: e.g. `APPTAINER_FLAGS="--pid --cleanenv"` -- only those two from a run script's `apptainer exec`: `nd` owns `--home`, `-B`/`--bind`, `--pwd` and the mounts, and `--no-mount tmp` breaks it), `EXTRA_ENV` (what the run script sets by hand, space-separated `VAR=VALUE` pairs: a loader path, a cache dir). `nd` already sets `USER`, `LOGNAME`, `TORCHINDUCTOR_CACHE_DIR`, `HIP_VISIBLE_DEVICES` -- don't repeat them. K=V overrides are appended to `env.sh`; a later line wins over the site profile's; **check the result in `nd info`** (it prints `APPTAINER_FLAGS` / `DOCKER_ARGS` / `PODMAN_ARGS`, `EXTRA_ENV`). Ledger the `nd profile` line. A variable set in the calling shell overrides the file for that one command.

## Commands

| what | command |
|---|---|
| one command, this GPU node | `nd run [--gpus all\|<id>\|<id,id>] [--env K=V]... -- '<cmd>'` -- `--gpus` is a device list (default `0`), not a count: every GPU is `all`; `nd submit --gpus N` (below) is a count |
| one command as a job | `nd submit --name <n> [--gpus 8] [--time T] [--exclusive] [--step TAG] [--node H \| --prefer-node H] [--exclude H] -- exec.sh [--gpus ..] -- '<cmd>'` (`--node`: only there; `--prefer-node`: there while idle, else anywhere; `--exclude`: a node whose launch failed) -- without `--gpus`: 1 GPU where the site needs a request; without `--time`: the job script's `#SBATCH --time` (exec.sh 30 min, capture_to_repro 2.5 h, replay_ladder 2 h) -- pass one sized to the work |
| model wave (capture/control arms, early stop) | `SPEC=<file> ... nd submit --name wave --gpus 8 --exclusive -- wave.sh` |
| capture -> 5a -> package -> 5b (step 4) | `SPEC=<file> NAN_SIGNAL=... nd submit --name c2r --gpus 8 --exclusive --step step4 -- capture_to_repro.sh` |
| the same on a multi-node run (node-count ladder, `step4-distributed.md`) | `SPEC=<one-line all spec> ... NODE_LADDER_TRIES=<n> nd submit --name c2r --gpus 8 --nodes <NODES> --exclusive --step step4 -- capture_to_repro.sh` (`--gpus` is per node; `--nodes` > 1 needs `SCHED=slurm`) |
| 5b ladder | `CAPSULE=<pt> OUT_DIR=<dir> nd submit --name ladder_<G> --gpus 8 --exclusive -- replay_ladder.sh` |
| 5d pressure sweep | `CAPSULE=<pt> OUT_DIR=<dir> VARIANTS=<file> nd submit --name sweep --gpus 8 --exclusive -- pressure_sweep.sh` |
| step-2 rate of a multi-node model (step3: `COPIES=k`) | `CMD='<model once>' NAN_SIGNAL=... NODES=<NODES> TRIALS=8 nd submit --name rate --gpus 8 --nodes <NODES x groups> --exclusive -- rate.sh` |
| step-2 differential wave (no signal) | `CMD='<model once, inputs pinned>' [FRAMEWORK=...] nd submit --name diff --gpus 8 --exclusive --step step2 -- diff_wave.sh` (`step2-diff.md`) |
| step-6 reproducer on other nodes | `PACKAGE=<dir> nd submit --name nodes --gpus 8 --nodes 2 --exclusive --exclude <5b host> -- verify_nodes.sh` (`step6-finish.md` item 4) |
| a server as a trial (any step) | spec command `bash $ND_REPO/scripts/serve_run.sh --server '<cmd with {port}>' --requests <jsonl>` (`step1-serve.md` *vLLM* / *SGLang*) |
| step-8 model A/B (multi-rank) | `CMD='<model once>' NAN_SIGNAL=... ARMS='V=1 ...' nd submit --name ab --gpus 8 [--nodes <CAPTURE_NODES>] --exclusive -- model_ab.sh` |
| job state / wait / stop | `nd submit ... --wait SEC` (submit + first wait, one call), `nd wait <n> [<n2> ...] [--max SEC] [--any]` (every job in flight, one call), `nd status <n>`, `nd stop <n>` -- `<n>`: a name, or the bare id a ledger `job` line records (a resume) |
| a package's `run.sh` / `validate.sh` as a vendor runs it (step 6/8 verification) | `PACKAGE=<extracted dir> [SCRIPT=validate.sh] [PACKAGE_ENV="IMAGE=..."] nd submit --name verify --gpus 8 --exclusive --step <TAG> -- package_run.sh` -- empty environment, from the package's dir; `PACKAGE_RC=` |
| a job sbatch'ed outside nd | `nd adopt <name> <id> --step <TAG>`, then `nd wait <name> --max 240` |
| a host path as the runtime sees it | `nd path <host path>` |

**Where a job lands** (docker / podman, one node, neither `--node` nor `--prefer-node`), automatic: `nd submit` pins an idle node that already holds the image (`IMAGE_NODE <host>: ... pinned`; every successful `nd run` / `nd prepare` records its node in `<ART>/jobs/image_nodes`), else any node, which pulls the image first (~2 min for 20 GB; 2026-11-19: three fresh nodes cost 4 of 18 minutes). A pinned node taken first: after `ND_PIN_WAIT` (30 s) resubmitted unpinned (`PINNED ... resubmitted unpinned`), never queued behind it. `ND_IMAGE_NODES=0` turns pinning off. Jobs submitted together get different nodes (a pick is claimed for 2 minutes). `--prefer-node <host>` right after your own job there ended waits up to `ND_PREFER_WAIT` (90 s) for the node to free (2026-11-20: without the wait every step-7/8 job went elsewhere and re-loaded the image); held by another user's job: unpinned at once.

Every `nd` call reads the profile from `ND_ENV`; where exports do not persist between commands (an agent's tool calls) prefix each call: `ND_ENV=<ARTIFACT_DIR>/env.sh nd status c2r` -- without it `nd` stops with `no artifact dir`. `nd status` prints `STATE=PENDING|RUNNING|COMPLETING|DONE|FAILED ...` (Slurm's own states pass through: `COMPLETING`, `CONFIGURING` are not terminal) and returns 0 for a known job, whatever its state.

Job scripts live in `scripts/jobs/` (each header lists its knobs). `--step TAG` also writes `ledger.py job TAG <id>`. A job's log is `<ARTIFACT_DIR>/jobs/<name>_<time>.out`; its record `<ARTIFACT_DIR>/jobs/<name>.job`. A name is free again right after `nd stop` (the record moves to `<name>.<id>.job`). `exec.sh ... -- <command>`: one quoted string as always, or words -- then a word with spaces or shell characters stays one word (`--contend-with '<cmd>'`).

**Paths: write commands with `$ND_REPO` and `$ND_ART`, single-quoted.** In every runtime they are the repo and the artifact dir as that runtime mounts them (host paths under docker/podman/native, `/mnt/...` under apptainer, whose read-only SIF cannot mount a host path). `PYTHONPATH` holds `$ND_REPO/scripts`, so tools run as `python3 -m <tool>` or `python3 $ND_REPO/scripts/<tool>.py` (`--env PYTHONPATH=<dir>` and a profile's `EXTRA_ENV` PYTHONPATH are prepended, never replace it). The jobs map back a path the model or a capsule recorded as the runtime saw it (`groups.json`). Every command also gets `NUMERIC_DOCTOR_ROOT`, `ND_JOB_ID` (the Slurm job id; `SLURM_*` is not passed), `USER`/`LOGNAME` (dynamo's `getpass.getuser()`), its own `TORCHINDUCTOR_CACHE_DIR`, `HIP_VISIBLE_DEVICES` from `--gpus`, `MASTER_PORT` per first GPU, `PYTHONUNBUFFERED=1`.

**Waiting**: `nd submit ... --wait 200`, then foreground `nd wait <a> <b> ... --max 240` over every job in flight, SKILL.md rule 9 (`LOG_IDLE=<s>` = the log has been silent 10+ min: a quiet phase, or a stalled node -- `nd stop`, resubmit `--exclude <node>`); `SINGLE_SESSION=1` refuses an unbounded wait or `--max` over 300.

## Images and runtime traps: `env-runtime.md`

Read it when the preflight says an image must be pulled, built or loaded, when `RUNTIME=apptainer`, for a new site profile, or when a command or job fails in a way that looks environmental (rc 137/139/143, a bare `PermissionError`, `device_count()` 0, an all-`ERROR` wave, a job's rc that contradicts its log). docker/podman with a published image (preflight `nothing to do now`): not needed -- `nd` pulls or loads it per node.

## Scheduler notes

* **slurm** (`sched_slurm.sh`): `SLURM_ARGS` (account, partition), `SLURM_GPUS_FLAG` (how N GPUs are requested, e.g. `--gpus-per-node={n}`; empty where nodes come whole; set: an `nd submit` without `--gpus` asks for 1 GPU); `nd submit` creates the log dir first (a missing `-o` dir loses the output silently) and adds `--signal=B:TERM@60` (an all-143 wave at the limit is a walltime kill; a running job's `TimeLimit` cannot be raised). Timing-sensitive 1-GPU jobs (sweeps, fix validation): `--exclusive`, or Slurm packs other jobs onto the node and shifts the race. **Don't plan on `sbatch --test-only` start times** (it once estimated 25 h for jobs that started in seconds): submit, read `nd status`. A job script must start with `#!` -- `nd submit` wraps one that does not. Some sites reject batch scripts that only `sleep` to hold a node: a test needs real work. **Per-user submit limit** (`QOSMaxSubmitJobPerUserLimit`): `nd submit` returns at once with `SUBMIT_LIMIT ... ND_JOB=pending` and a background copy retries every 30 s (`ND_SUBMIT_WAIT_MIN`, 30); `nd wait` / `nd status <name>` follow it to its id (`STATE=SUBMIT_PENDING` until then; it is ledgered then) -- never resubmit it, never wrap `nd submit` in `timeout`. Fewer, merged jobs hit the limit less.
* **local** (`sched_local.sh`): a detached process group per job, its pid recorded; `nd stop` stops that group and every descendant group (torchrun `setsid`s its ranks), never a pattern `pkill`.

## Sites

* **Slurm + apptainer, one SSH session per login** (`slurm-apptainer.env`, `SINGLE_SESSION=1`): no docker; no blocking `srun`/`salloc`, no background poll loop, no parallel agents issuing commands (rule 9's foreground waits). May accept no job without a GPU request (`SLURM_GPUS_FLAG`). A project dir symlinked into Lustre: the runtime maps both spellings. Login node `/tmp` may be RAM. Template capture launchers: `examples/training/*/capture.spec`.
* **Slurm + docker, login nodes without a docker socket** (`slurm-docker.env`): docker on the compute nodes, no apptainer; nodes may come whole (no GPU gres: `SLURM_GPUS_FLAG=`).
* **A single-GPU host, no scheduler** (`local-venv.env`, or `local-docker.env`; `SCHED=local`: an unbounded `nd wait` works, `nd stop` TERMs the job script, then its process groups); a host-venv workload runs native (its `HIPBLASLT_TENSILE_LIBPATH` in `EXTRA_ENV` if the venv ships its own hipBLASLt); docker for container models. Shared with other users: check the GPU is idle before a wave, stop only your own jobs. **A multi-GPU host with some cards in use by someone else**: put the cards the run may use in `GPU_IDS` (profile or `nd profile ... GPU_IDS=...`); the runtime then sees only those, and logical ids `0..n-1` mean the listed cards in order. The ids count in the runtime's (ROCR / HIP) order, which is **not** the numbering `rocm-smi` and `amd-smi` print (on one MI350X host ROCR 0 was `amd-smi` GPU 3): name a busy card by the PCI address `amd-smi list` shows (`GPU_IDS=0000:05:00.0,...`, or `05:00.0`), or read the index from the table `nd info` prints, never from a `rocm-smi` GPU number.

## Job hygiene (each cost a job once)

* Never name a helper script after a stdlib module (`inspect.py`, `json.py`, `types.py`): the script's directory comes first on `sys.path` and `import torch` dies in a circular import.
* `chmod 777` directories a container writes when its uid may differ (the jobs do it for theirs).
* Fixed container or job names break fan-out (`step3-raise.md`); `nd` names every run uniquely.
* Never wait inside a job with `pgrep -f <your script>` / `pkill -f`: the pattern matches the job's own
  `bash -c` command line, so the loop never ends (2026-12-07-3: three step-7 jobs ran to their cap, nodes
  idle). Run the work in the foreground, or `wait $!` on the pid you started.
* Never `find /` (or search `/` / `$HOME`) in a job script: the agent's permission check stops the call for
  minutes (2026-12-07-3/4: ~2 min, twice). Ask the package (`pip show -f`, `python -c 'import x; print(x.__file__)'`).
* Never bundle a seconds-long check behind a long arm under one `wait`: a 10 s fix check sat 12 min behind a
  20-min arm (2026-12-07-4). Separate jobs, or read the short arm's result as it lands.
* Never extract a step-6 tarball under `/tmp` to verify it (a daemon with `PrivateTmp` sees an empty bind-mount).
