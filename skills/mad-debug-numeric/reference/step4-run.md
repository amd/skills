# Step 4, run: the capture wave (always read)

`step4-capture.md` first only if this `<RUN_SCRIPT>` has no capture spec yet (or its source, arming,
filter or cap changed). A `capture.spec` beside `<RUN_SCRIPT>` (or an older capture launcher) that has
run -- header line `Validated <date>`, or a ledger naming it (step 1's earlier-investigations grep) with
`CAPTURE_TO_REPRO_RESULT=REPRODUCED` or a passing wave line -- is the validated setup: state it, don't
re-derive it. `<PRIORS>`=none (step1-ask.md Q7): the spec beside `<RUN_SCRIPT>`, knobs from its
header's submit line, not an earlier artifact dir's `capture.submit`.
**Its knobs come verbatim from a file, never from ledger notes**: an earlier artifact dir's
`capture.submit` (the job writes `SPEC`, `NAN_SIGNAL`, `CAPTURE_ENV`, `CONTROLS`, ... as run, plus
`CAPTURE_TO_REPRO_RESULT` and `SPEC_SHA256` of its spec's trial lines: the job refuses another spec,
and a `WAIT_ARMS` arm no spec line has) -- copy it with ITS spec from that dir (not the example's:
2026-11-23 they differed by the C0/C1 lines) and `set -a; ART=<ARTIFACT_DIR>; . <ARTIFACT_DIR>/capture.submit; set +a`
before the submit; else the spec header's submit line. Ledger lines abbreviate (2026-11-13:
`NAN_CAPTURE_SUSPEND=FlexAttention.compiled_flex_attn` lost its module; every rank died at its first
step). Neither file: re-derive (`step4-capture.md`), don't guess.
Capture lines running a wired COPY at `$ND_ART/model/<file>` (a torchtitan spec running
`scripts/torchtitan_capture_train.py` does not) need it made in a fresh `<ARTIFACT_DIR>` first:

```bash
mkdir -p <ARTIFACT_DIR>/model && cp <model.py> <ARTIFACT_DIR>/model/ &&
python3 <REPO_ROOT>/scripts/wire_capture.py apply <ARTIFACT_DIR>/model/<model.py basename> --backup-dir <ARTIFACT_DIR>
```

Controls run the original (`$ND_REPO`/the user's tree); step 9's `wire_capture.py restore` targets
the copy. Every command goes through `nd` with `ND_ENV=<ENV>` (`env.md`).

**The capture spec** -- one trial per line (`scripts/jobs/wave.sh` header):

```
# <gpu>|<arm>|<env VAR=VALUE ...>|<command>   arm cap = capture armed, ctl = control
0|ctl|NUM_STEPS=100 MASTER_PORT=29500|python3 $ND_REPO/examples/<x>/train.py
2|cap|NUM_STEPS=100 MASTER_PORT=29502|python3 $ND_ART/model/train_capture.py
```

**Capture the user's configuration only.** Every line runs the arm the user named (or
`<RUN_SCRIPT>`'s default), no variant (another backend, a debug switch, a control-meant arm), however
cheap: its capsules form other groups and muddy `groups_priority.txt` and the report (2026-11-19: two
`SGLANG_FORCE_FUSED_OP_BACKEND=torch` lines added a group no replay could resolve). Spare GPUs take
more capture lines, or C0/C1 (`step4-compiled.md` *Compiled NaN predicted*). Variants are step-7 experiments.

Translate `<RUN_SCRIPT>`'s trial loop: per trial its GPU, the env the script sets (step counts, a
`MASTER_PORT` per trial when trials share a GPU), the model command with `$ND_REPO` / `$ND_ART` paths;
capture lines run the wired copy, controls the original. Runtime flags, image, hand-set env are
`<ENV>`, not the spec. `wave.sh` gives capture lines `NAN_CAPTURE_DIR`,
`NAN_CAPTURE_CONTAINERS_PER_GPU` (trials on that GPU: Declare-contention is automatic),
`NAN_PROGRESS_EVERY`; `CAPTURE_ENV` adds the rest (`NAN_CAPTURE_DATA=1`, `..._ARM_AFTER_STEPS=1`,
`..._SUSPEND=...`); `LOCATE=1` gives the first capture line the loop locator. Save as
`<ARTIFACT_DIR>/capture.spec`; templates: `examples/*/*/capture.spec`.

**Read before writing the spec, when it applies:** a vLLM or SGLang run, or **Compiled NaN
predicted** (preflight `VLLM` line *default mode: torch.compile + HIP graphs*, or `LAZY` shows a
`torch.compile` over most of the step): `step4-compiled.md` (*Compiled NaN predicted*, *vLLM with
graphs*, TP > 1). **With a TRIGGER** (step 1 ledgered a load note): `step4-trigger.md`. A multi-node
run, `<NODES>` > 1: submitted with `--nodes <NODES>`, the job first runs the node-count ladder --
`step4-distributed.md` (*The node-count ladder*).

## 4.4 Run with a control arm

* Confirm `NAN_CAPTURE_CONTAINERS_PER_GPU` is set in the script to run (a step-3 file may lack it;
  a capsule cannot get it later).
* **Timing-sensitive fault: no-capture control arm in the same wave**, interleaved (e.g. 12
  capture + 4 control); the hook is not neutral on a race:
  * capture 0/12 vs control 4/4 -> hook suppresses: cut overhead (filter, cheaper check) or raise
    the rate (step 3);
  * capture ~6/12 vs control 4/4 -> hook taxes; fine.
  * **A per-process choice splits arms with no help from the hook**: TunableOp tunes each process's
    GEMMs afresh (one results file per trial); a library picks its solution per node -- capture 6/6
    vs control 0/2 (2026-12-05) was which solution each trainer tuned. Before reading a gap as
    suppression or tax, diff each trial's choice (results files' rows, `HIPBLASLT_LOG_MASK=32`'s
    solution); the rate is then per choice -- ledger both.
  * **Pair controls by GPU in the spec** (a slow capture partner de-stresses): lines sharing GPU g
    run together, so give controls whole GPUs (both trials of GPU 0 and of GPU 1). (Old launcher's
    `CONTROL_TRIALS`: with `gpu = trial % NGPU` the pairs are `0 NGPU 1 NGPU+1`.) Ledger it.
  * `<NAN_RATE>` *unmeasured*: controls that exited before the stop give "at least k of m"; ledger
    it with this wave's environment, or keep it *unmeasured*.
* **Stop every trial, controls included, at the first settled capsule** -- one is enough for step
  5. Ledger stopped trials `STOPPED`, never clean. Run on (`WAIT_CONTROLS=1`, or `EARLY_STOP=0` for
  an exact capture-arm rate) only when the user asks for a control rate or a second capsule.
* **A wave on its own** (no replay -- the 5N C0/C1 wave, step 8's single-process A/B):
  `SPEC=<file> NAN_SIGNAL='<NAN_SIGNAL>' nd submit --name wave --gpus 8 --exclusive -- wave.sh`;
  same early stop; stop early with `nd stop wave` (ends the job's process group and descendant
  groups, torchrun's `setsid` ones) -- never a pattern `pkill` (other sessions share the node; auto
  mode refuses it). A sequential-attempt launcher (`attempt-NN/run.log`, `attempts.tsv`): read by
  `wave_summary.py <wave dir>`; `capture_digest.py` on a log with no `[op-nan]` lines follows the run
  dir the log names.
* Read the wave with `wave_summary.py --capsules <CAPSULE_DIR>` (SKILL.md rule 9).

**Run 4 -> 5a -> 5b(G1) -> step-6 verification as one job** (default, every runtime):

```bash
$LG start step4
SPEC=<ARTIFACT_DIR>/capture.spec NAN_SIGNAL='<NAN_SIGNAL>' CAPTURE_ENV='<NAN_CAPTURE_* knobs>' \
  nd submit --name c2r --gpus 8 --exclusive --time <T> --step step4 -- capture_to_repro.sh
```

**A failure known to hit every run, on a site that allocates GPUs per job** (`SLURM_GPUS_FLAG` set in
`<ENV>`; the user said every run fails at the same step, or a smoke / rate run was n/n, n >= 2): 4
lines, 2 `cap` + 2 `ctl` (the folded rate's controls), on `nd submit --name c2r --gpus 4` without
`--exclusive`. Less certain, or whole-node sites (`SLURM_GPUS_FLAG=` empty): the full wave. Ledger
which (`wave: 4-line, deterministic per <evidence>`). Untested on a per-GPU site as of 2026-11-25.

**Step 2 folded** (`<NODES>` = 1, the default: `step2-folded.md`): `WAIT_CONTROLS=1` and >= 2
control lines -- the control arm is the step-2 rate. One trial over ALL the node's GPUs (torchrun
over 8): `CONTROLS=none`, no rate. A multi-GPU trial smaller than the node (vLLM TP 2: four 2-GPU
slots) keeps its >= 2 control lines in the same job (`step1-serve.md` *vLLM*; 2026-12-01: a run read
"world size > 1" as covering it). The rate: the job's `wave ...` ledger line (`ctl=<n>/<m>`),
`wave_summary.*.txt`.

**Node**: no `--node` / `--prefer-node` -- `nd submit` pins an idle node holding the image (docker /
podman: `IMAGE_NODE ... pinned`), else any if it is taken before the job starts (`PINNED ... resubmitted unpinned`); a fresh node pulls it
first (~2 min for 20 GB).

`<T>`: the wave's run length (spec steps x step time from step 1/2, or the script's walltime) +
30 min for 5a, ladder and packaging; 02:30:00 when unknown (the early stop ends it far sooner: a
reproducing qwen-tf32 job ~2 min).

**The job**: preflight, wave (early stop), 5a, package the top non-false-positive group, 5b from the
extracted copy (early stop at 10 hits), kernel id, README + tar + sha256. It ledgers notes and
timing, **including `end step4`** and its own `step5a` / `step5b[G]` / `step6[G]` visits -- don't end
them again (a second `end` counts twice) -- and writes `<ARTIFACT_DIR>/capture.submit` (knobs
verbatim), `<ARTIFACT_DIR>/capsule_info.<G>.txt` (`capsule_info.py` of the top group, replayable or
not: read it, don't run `capsule_info.py`) and `<ARTIFACT_DIR>/next_groups.sh` (one GROUP-only submit
line per further replayable group, `GROUP=G<i>`, skips wave and 5a). Wait once (SKILL.md rule 9),
read its last line `CAPTURE_TO_REPRO_RESULT=...` and the files it names, then `step5-read.md`.
Reading its result is `$LG start step5` AFTER it ended; before any further job, `$LG end step5` and
start that job's step (`step5b[G]`, ...) -- `$LG table` warns on overlapping visits. A later step-4
observation (control arm, a log read afterwards) goes under the open step
(`$LG note step5 'step4 ctl: ...'`) -- preferred: a closed-step note is written without a warning,
but sits out of order in the ledger.

Knobs (headers of `scripts/jobs/capture_to_repro.sh`, `wave.sh`): `SPEC` (or an old launcher as
`WAVE_SCRIPT` + `WAVE_LOGS`) and `NAN_SIGNAL` required; the image is `<ENV>`'s. With
`WAIT_CONTROLS=1` the stop also waits for the control logs it sees (no control arm: `CONTROLS=none`,
else it runs to the end); `EARLY_STOP=0` (else "at least k of m"; killed trials `STOPPED`);
`REPLAY=0` = wave only; an old launcher not shaped like the examples
(`<gpu>_<trial>.<cap|ctl>.<jobid>.<host>.log` with `TRIAL_RC=`, honouring `CAPSULE_DIR`): set
`WAVE_LOGS` / `CONTROL_LOGS` or `EARLY_STOP_CMD`. A rare race (per-launch rate far below 1 / the
capsule's op index): `CAPSULE_FUTILITY=0 CAPSULE_FUTILITY_MIN=0`, else the ladder ends `NOT_SET_UP`
before its first hit; the package's `run.sh` keeps it.

## 4.5 Judge the result

* **From `<CAPSULE_DIR>`, not exit codes or the log.** World size 1: the capture raises in place (a
  `__torch_dispatch__` traceback is success -- don't "fix" it); an `except Exception` loop swallows
  it, exits 0, may print the model's own `SUCCESS` (the message contains "nan"). World size > 1:
  `sync_stop()` tears all ranks down the step after.
* **Why a capsule (or none):** `capture_digest.py <run log or run dir>` (SKILL.md rule 9) -- op,
  dirty operands, chain, `settle`, census in ~40 lines; a clean run shows only MASKED sites.
* **"No NaN" does not mean the trial ran**: the handler swallows a step-0 OOM; check `Error at step`
  first. No capsule + "no NaN" = no NaN, hook suppression, or died at once -- only the log tells.
* **Capsule save errors** (`wave_summary.py` alert `capsule save error`, a `cannot pickle`
  traceback): the trial caught a NaN but `torch.save` failed. Since 2026-11-11 saved anyway -- offending leaves (a module argument, a tensor with a
  module attribute, a bad dict key; last resort the deepest objects `torch.save` refuses) become
  markers in the capsule's `unpicklable` field; the log prints `replaced N leaf(s)` / `still not
  picklable ... replaced N object(s)` with each path. A replay whose op (or chain node) argument was
  replaced can fail: say so, report the path (a capture bug). `torch.memory_format` is recorded as a
  tag. An older build lost the capsule (only `.pt.tmp`, `TRIAL_RC=1`): ledger the site (op,
  file:line from `pending:`) `not captured`, re-capture on the current build (2026-11-06 qwen: 5 of 6
  lost; 2026-11-11 qwen-tf32: 6 of 6, a `clone(memory_format=...)` in the chain).
* **Reproducer found:** tell the user where `<CAPSULE_DIR>` is and to save it.
* **No capsule:** `step5-read.md` *Empty `<CAPSULE_DIR>`* -- after its fixes, step 5N
  (`step5n-native.md`), not the end of the ladder.
