# Step 2: run the model, measure the rate (on by default)

**Runs by default, without asking** (step-1 question 2): it is the check that the model
runs by itself in this environment before a capture is spent on it, and it measures the
rate. Skip it only when the user asked to; skipped: `$LG skip step2 "<why>"` and `$LG
skip step3 "no rate to raise"` (no `start`: a skipped step has no visit). Don't cite or
recommend from earlier runs' rates (script comments, old ledgers).

* run: `<RUN_SCRIPT>`'s own command, as the user gave it -- no capture wrapper -- to
  confirm it runs and NaNs and measure the rate (below). If step 1 had to add a NaN
  check to a working copy, run that copy; on a failure, run the original once too, so
  the failure is pinned on the right one;
* `<NODES>` > 1: by default one smoke run, not a rate (*A model that runs on more than one
  node*, below);
* skip (on request): `<NAN_RATE>` *unmeasured* -- **never** a rate carried over from a
  previous run or supplied by the user in its place. Skip step 3 too; step 4's controls
  become the first rate -- don't cut step 4 below the model's check window
  (`step4-capture.md` 4.3).

## Folded into step 4 (one node: the default)

`step2-folded.md` (read instead of this file when step 2 is folded).

## The model does not run

**Every** scored run failed -- `wave_summary.py` scores all trials `ERROR` / `DIED`, or
`RATE_RESULT` has no scored run (`0/0 err=<n>`) -- and it is not the environment
Numeric-doctor broke: not the external-kill signature (`waves.md`), not a failed `<ENV>`
check (`TORCH_GPU=NO`), not a missing image. Some runs failing and some running is not
this (an odd GPU or contention: *Partition by GPU*, below). Then **stop the ladder**:
no step 3, no capture. Ledger `MODEL_DOES_NOT_RUN <host> <the error line>` and end the
turn with this block, filled in, and nothing else:

```markdown
> **⚠️ The model does not run here -- even without Numeric-doctor's capture.**
> `<RUN_SCRIPT>` failed in every run (<n> of <n>) before producing a result:
>
>     <the 3-5 lines of the error, from the log>
>
> Command: `<the command step 2 ran>` on `<host>` (image `<image>`). This is not
> the NaN, and Numeric-doctor cannot debug a model that does not run. **Please first make
> sure `<RUN_SCRIPT>` works by itself, without Numeric-doctor**, then tell me to continue.
> If it does run for you, tell me how you ran it (host, image, environment): then the
> problem is in how I launched it, and I'll fix that.
```

The user says it works by itself: compare their way of running it with `<ENV>`
(`env.md`, `env-runtime.md`), fix the difference, and run step 2 again (a new `start`).

## Measure a rate, not "it NaN'd"

* **>= 8 trials, concurrently across the node's GPUs (one wave)**; one run
  (m = 1) is not a rate -- if the user insists, mark it provisional.
* **k <= 1: run a second wave and pool** (1/4 and 1/24 are the same single event).
* **Record the environment**: host, image digest, step count, containers per GPU,
  host threads per process (`OMP_NUM_THREADS`/`torch.get_num_threads()`; unset =
  all cores *per process*) vs cores and process count, `rocm-smi` Perf level and
  SCLK (`perf_determinism` != `auto`).
* **Host-thread oversubscription**: N processes x all cores. Tell: CPU-bound
  phases (data gen, init, optimizer setup) much slower in the full wave than alone.
  It also changes how fast each process feeds its GPU.
* **Partition by GPU before quoting a denominator**. Devices disagree: re-run
  pinned to the good ones for the denominator; probe odd ones alone (no partner) to
  separate bad GPU from bad-under-contention.
* **Drop trials that lost their co-tenant**: the tell is a late step-rate jump,
  not the verdict (`wave_summary.py` flags `ORPHAN?`); note the drop.
* Fanning out: check the fixed-container-name trap (`step3-raise.md`) first. Run
  with step 1's declared containers per GPU.

**The wave, on one node (`<NODES>` = 1): `wave.sh` with a control-only spec** -- the step-4
spec format (`step4-run.md`), every line arm `ctl` (no capture), one line per trial with its
GPU, the env the run script sets per trial and the model command (`$ND_REPO` / `$ND_ART`
paths). Its lines become step 4's control lines unchanged. Not an ad-hoc `exec.sh` loop: its
logs miss the `<gpu>_<i>.<arm>.` names `wave_summary.py` attributes trials by (2026-11-19: 8
logs, "trial/arm unknown").

```bash
# <ARTIFACT_DIR>/rate.spec:   0|ctl||python3 $ND_REPO/<model command> --seed 0   (... one per trial)
SPEC=<ARTIFACT_DIR>/rate.spec NAN_SIGNAL='<NAN_SIGNAL>' WAVE_DIR=<ARTIFACT_DIR>/wave_rate \
  nd submit --name rate --gpus 8 --exclusive --time <T> --step step2 -- wave.sh
```

`wave.sh` ends with `wave_summary.py`'s verdicts (also in `<ARTIFACT_DIR>/wave_summary.<tag>.txt`):
`<NAN_RATE>` is its `ctl rate n/m`. `wave.sh` runs trials only: the `<ENV>` check (step 1,
`gpu_check --torch`) is its own 1-minute job, submitted first. A run script that starts its own
containers: the spec runs the command *inside* them (step 1, *A run script that starts its own
containers*).

## A model that runs on more than one node (`<NODES>` > 1)

One trial is then a whole `<NODES>`-node run, so a wave of trials sharing one node does not
exist: `scripts/jobs/rate.sh` runs `TRIALS` uncaptured runs of the model, each ONE job
over `NODES=<NODES>` nodes, and scores them all with `wave_summary.py`.

**By default a smoke run: `TRIALS=1`, one group (`--nodes <NODES>`).** It answers only
"does it run": `RATE_RESULT=1/1` = it runs and NaN'd (a provisional rate, not one to size
the ladder from); `0/1` = it runs, no NaN in this run; `0/0 err=1` or `died=1` = *The model
does not run*, above. Either way `<NAN_RATE>` stays *unmeasured* and step 3 is skipped (`$LG
skip step3 "smoke run only"`). **A full rate (`TRIALS` >= 8, below) only when the user asks
for it.**

```bash
CMD='<the model once: torchrun --nnodes=$ND_NNODES --node_rank=$ND_NODE_RANK
     --master_addr=$ND_MASTER_ADDR --master_port=$MASTER_PORT ...>' NAN_SIGNAL='<NAN_SIGNAL>' \
  NODES=<NODES> TRIALS=8 nd submit --name rate --gpus 8 --nodes <NODES x G> --exclusive \
  --time <T> --step step2 -- rate.sh
```

* `CMD` is `<RUN_SCRIPT>`'s per-node command with the original entry point (no capture
  wrapper), written like a capture spec's `all` line (`step4-distributed.md`); each run gets
  its own `RUN_OUT` dir for dumps and checkpoints.
* **Size the allocation, G groups of `<NODES>`**: the groups run trials side by side, so
  `TRIALS` runs take ceil(`TRIALS` / G) rounds. G = 1 is cheapest to queue for, slowest to
  finish; `<T>` = rounds x one run's length + ~3 min start-up each. State the node-hours
  (`<NODES>` x G x `<T>`) in step 1's budget.
* Result: the job's `RATE_RESULT=<nan>/<scored> nodes_per_run=.. copies=.. runs=..` line
  (ledgered by the job; ERROR / DIED runs are excluded and counted), and
  `<OUT>/summary.txt` for per-run verdicts and NaN steps. It is `<NAN_RATE>` at `<NODES>`
  nodes -- what the node-count ladder's attempts per rung (`NODE_LADDER_TRIES`) are sized from.
* Validated 2026-11-12 on an apptainer site (`artifacts/2026-11-12-rate-test-groups/`): qwen3 MoE
  `run.sh` per-node command, `NODES=2 TRIALS=4` on 4 nodes = 2 groups side by side, 2 rounds,
  5 min; `RATE_RESULT=4/4` on the magnitude signal (`grad_norm` >= 100 at step 2 in every run --
  at 2 nodes this model explodes but did not reach NaN in 100 steps), err=0 died=0.
