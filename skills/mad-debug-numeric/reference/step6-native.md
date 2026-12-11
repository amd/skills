# Step 6: native and kernel-capsule reproducers (5N path: no capsule package)

## Native reproducer (from step 5N)

No capsule, no capture-to-reproducer job, no `make_repro_readme.py` README -- you build it. Tag
`step6[native]`.

```
repro-native/
  run.sh  README.md  repro.py      # the minimal candidate, renamed
  native_run.sh                    # <REPO_ROOT>/scripts/native_run.sh
  failure_signature.py             # <REPO_ROOT>/scripts/failure_signature.py (the hit's SIGNATURE line)
  scripts/nd  scripts/env/         # the runtime layer
  cotenant/<file>                  # only if the reproducing load needs one
```

1. **Ship exactly what reproduced**: the minimal candidate as `repro.py`,
   `native_run.sh`, `cotenant/<file>` if the load needs one, and the runtime layer
   (`cp -r <REPO_ROOT>/scripts/nd <REPO_ROOT>/scripts/env repro-native/scripts/`), so it
   runs on docker, podman, apptainer or a venv. A multi-rank candidate (a `torchrun` program) ships the
   same way: `RANKS=<world size>` makes `native_run.sh` run each copy as one `torchrun` per GPU group --
   no runner of your own. `run.sh`:

   ```bash
   #!/bin/bash
   #SBATCH --job-name=nan-repro-native
   #SBATCH --nodes=1
   #SBATCH --exclusive
   #SBATCH --time=00:30:00
   # bash run.sh (this GPU node) | sbatch [<site args: -A <acct> -p <part> --gpus-per-node=8>] run.sh
   #   (Slurm, from this dir).  RUNTIME=, IMAGE=, SIF=, APPTAINER_FLAGS=, NGPUS=, COPIES=, RANKS= override.
   if [ -n "${SLURM_JOB_ID:-}" ]; then HERE=$SLURM_SUBMIT_DIR; else HERE=$(dirname -- "$0"); fi
   HERE=$(cd -- "$HERE" && pwd -P) || exit 2
   export ND_REPO_HOST=$HERE ND_ART_HOST=$HERE IMAGE=${IMAGE:-<image>}
   # what reproduced (from `nd info` of <ENV>): runtime and its flags; drop lines that do not apply
   export RUNTIME=${RUNTIME:-<runtime>} APPTAINER_FLAGS=${APPTAINER_FLAGS-'<flags>'}
   [ -n "${SIF:-}" ] || { [ -f "<SIF>" ] && export SIF="<SIF>"; }   # this site's SIF; else built/pulled from IMAGE
   exec "$HERE/scripts/nd" run --gpus all --env "COPIES=${COPIES:-<c>}" --env "NGPUS=${NGPUS:-8}" \
     --env "RANKS=${RANKS:-<k: 1, or the multi-rank candidate's world size>}" \
     [--env "COTENANT=<cmd with $ND_REPO/cotenant/...>"] -- 'bash $ND_REPO/native_run.sh $ND_REPO/repro.py'
   ```
   Without a profile (`ND_ENV` unset) `run.sh` gets nothing from `<ENV>`: what is not baked in
   above falls back to `RUNTIME=auto` and, under apptainer, a ~35 min `apptainer pull` of `IMAGE`
   -- impossible for a private image. A site that rejects jobs without a GPU request needs
   the site args on the `sbatch` line; put that line in the README.
2. **README**, short: what it reproduces (op or region, shapes, dtypes, precision
   flags) and the verdict with the fp64 check -- for a finite signal (`fp64_ref=WRONG_VALUE`
   hits) the first sentence says it reproduces **wrong values, not a NaN**, and names the
   reference and the tolerance a hit exceeds; for `NATIVE_MATH` /
   `NATIVE_FP32_OVERFLOW` the first sentence says it is **not a kernel bug**: the
   arithmetic (`0 * inf`, `0 / 0`, `inf - inf` from the operands' values) or the
   overflow, and the clean control that removes it; an `* Image:` line with the image in
   backticks (the report reads it); the one command; the rate **with the load** (copies x GPUs,
   co-tenant) and every clean load and removal that killed it (N5 ledger rows -- they
   bound the trigger); why the capsule path failed and how the native script differs
   from it (`NATIVE_TRIGGER`, `native/handoff.md`'s Ruled-out rows, the N6 difference); that a single solo run alone means nothing if the load matters.
3. Pack and ledger (writes `repro-native.tar.gz` + sha256):
   `python3 <REPO_ROOT>/scripts/make_repro_readme.py --repro <ARTIFACT_DIR>/repro-native --repack --ledger <LEDGER> --step 'step6[native]'`.
4. **Verify from an extracted copy** of that tarball: extract under `<ARTIFACT_DIR>/verify-native/`
   (never `/tmp`) and run *that* `run.sh` the way a vendor will -- from its directory, in an empty
   environment, not inside `nd run` (it starts its own runtime): `PACKAGE=<ARTIFACT_DIR>/verify-native/repro-native
   nd submit --name verify --gpus 8 --exclusive --step 'step6[native]' -- package_run.sh` (`scripts/jobs/package_run.sh`:
   `env -i` but for HOME/USER/PATH, no profile, no `SLURM_*`; last line `PACKAGE_RC=`), then `nd wait verify --max 240`
   -- never a `squeue` / `sleep` loop. (A plain `sbatch run.sh` + `nd adopt` is the same test where the session
   may submit outside nd; an unattended session's permissions refused it, 2026-11-23.) Pass = `NATIVE_TOTAL`
   `n/N > 0` near the ledger rate. A fix after a failed
   verify: change `repro-native/`, repack (3), verify again. Then on 2 other nodes, as item 4 of the capsule
   reproducer (`step6-finish.md`; `verify_nodes.sh` reads `NATIVE_TOTAL`).
5. Tell the user path, size and the one command (reproducer done, NaN not yet
   root-caused -- or, for `NATIVE_MATH` / `NATIVE_FP32_OVERFLOW`, explained by the
   arithmetic, not fixed).

## Kernel capsule reproducer (from 5N's compiled track)

A kernel capsule that replays (`step5n-compiled.md` *Kernel capsule*: hits, inputs finite) is shipped
like a native reproducer -- it needs no model, and its inputs are the model's real values. Tag
`step6[kernel]`; when a hand-written candidate also hit, ship both (two packages).

```
repro-kernel/
  run.sh  README.md
  capsule/inductor_<pid>_<kernel>.pt     # the capsule
  source_graph.txt                       # Inductor's FX graph of the kernel's source nodes (C1's output code)
  scripts/replay_inductor_kernel.py      # imports torch only
  scripts/nd  scripts/env/  [image/]     # the runtime layer; a locally built image's build context
```

**The capture job builds it** on `NO_REPLAYABLE_GROUP` with a kernel capsule (`KERNEL_CAPSULE=` in its
result line): package, tar, extract, `run.sh` from the extracted copy in an empty environment (one GPU,
`ITERS=1000`), README, tarball, the `TARBALL` ledger line -- all under `step6[kernel]`. What is left:
the README's `CHECK` comment -- replace it with the reference verdict (the result line's `fp64_ref=`, the kernel's
fp64 twin; `unavailable`: eager / fp64 of the source nodes by hand, `step5n-compiled.md`: `NATIVE_MATH` or the
kernel), then repack (`make_repro_readme.py --repro
<ART>/repro-kernel --repack --ledger <LEDGER> --step 'step6[kernel]'`) and report as item 5 of *Native
reproducer*. Built by hand (a capsule saved outside the capture job): the same layout, `run.sh`'s
command `nd run --gpus 0 -- 'python3 $ND_REPO/scripts/replay_inductor_kernel.py $ND_REPO/capsule/<capsule>
--iters 1000'` (one GPU: the kernel replays alone; a contention-gated fault gets the native package's
`COPIES` and load instead); pack, verify from an extracted copy and report as items 3-5 of *Native
reproducer*. The kernel is recompiled from its Triton source by **the image's** torch / triton.

