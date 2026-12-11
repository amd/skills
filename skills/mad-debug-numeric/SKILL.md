---
name: mad-debug-numeric
description: Finds why a PyTorch model on an AMD Instinct GPU (MI300X or newer) produces NaN, Inf, a loss or gradient blow-up, or wrong finite values. It captures the first operation that went bad from the live model, replays it without the model as a small reproducer, then finds the root cause and tests a fix. Also called Numeric Doctor (mad-numeric-doctor). Use for "my training run NaNs", "debug this NaN", "the loss explodes", "the model outputs garbage / wrong values", "is this a kernel or library bug", "root cause the NaN", "debug <script or example> with numeric doctor". Not for JAX or TensorFlow models (refused with a warning), non-AMD GPUs, or throughput tuning (use mad-tune).
allowed-tools: Read Grep Glob Agent Edit(**/artifacts/**) Write(**/artifacts/**) Bash
---

# Debug a numeric failure

A NaN, an Inf, a magnitude spike or a wrong finite value: "NaN" below means all of them unless a step says otherwise (magnitude / wrong-value signal: `step4-explode.md`). A ladder (*The ladder* below), each rung able to end the search; step 6 finishes the reproducer -- the failure is **not** fixed yet -- then steps 7-8 (on by default, budgeted, most expensive) root-cause and fix it. Every investigation closes with step 9.

**Few words, one question.** By default the only question is step 1's question 1 (`<RUN_SCRIPT>`); every other choice takes its default (`step1-ask.md`). **First output of every investigation, right after step 0:** one line saying what the skill will do, then question 1 -- no scope notice, no overview table:

```markdown
I'll first generate a standalone mini-reproducer for the numeric failure, then
root-cause and fix it, using defaults throughout (say *show the steps* or *ask me the
options* at any time). How do I run the model?
```

**This holds whenever the skill is loaded or invoked**, even with no failure or run script given (e.g. "load the skill", `/mad-debug-numeric` alone): run step 0 silently and **end that turn with those lines, with no tool call after them** (text before a tool call can collapse under its output). Once per investigation (not after a compaction or resume). Delegated / non-interactive (step-1 answers given up front): take them and go on without ending the turn.

**Scope notice and overview table: only on request** -- the user asks for the steps, the scope, what the skill does or supports ("show the steps", "what will you do?"): read `reference/overview.md` and print its block verbatim, notice first. A gate warning (`step0-gates.md`) is not this block: it prints whenever its gate fires.

**GPUs.** MI300X/MI325X (gfx942), MI350X/MI355X (gfx950), MI455X (gfx1250), treated alike (arch from the device, or the kernel's path / `_ISA` tag). Measured numbers here are gfx950 (MI355X: 288 GiB, 256 CUs, 8 XCDs) unless stated; on MI300X (192 GB, 304 CUs, 8 XCDs) re-derive memory caps, tile/CU arithmetic and timings on the device.

**This file is the map. On entering a step, read its file** (`reference/`); a *conditional* file only when its trigger fires; never a skipped step's file.

| step | read | conditional: only when |
|---|---|---|
| 0 | -- (the step-0 command reads `step1-ask.md`; `env.md` follows in step 1) | `step0-gates.md`: a gate did not pass (`SKIP`/`ASK`/`UNTESTED`) |
| 1 | `step1-ask.md`, then `env.md` | `step1-askme.md`: the user asks to choose the options. `step1-priors.md`: an earlier investigation of the same script, or `<PRIORS>` = none. `step1-serve.md`: preflight prints `VLLM` / `SGLANG` lines. `step1-contention.md`: the launcher is not the simple `gpu=trial%N` concurrent loop. `env-runtime.md` (any step): an image to pull/build/load, `RUNTIME=apptainer`, or an environmental failure |
| 2 | folded into step 4 (`<NODES>` = 1, the default): `step2-folded.md`; a step-2 wave of its own: `step2-rate.md` | `step2-rate.md` *The model does not run*: all controls `ERROR` / `DIED`. `step2-diff.md`: no `<NAN_SIGNAL>` at all (the user suspects silently wrong outputs), or the user asks to compare configurations |
| first model wave (2, 3, 4) | `waves.md` | |
| 3 | `step3-raise.md` | |
| 4 | `step4-run.md` | `step4-compiled.md`: a vLLM / SGLang run, the preflight's `VLLM` line says torch.compile + HIP graphs, or `LAZY` shows `torch.compile` over most of the step. `step4-trigger.md`: step 1 ledgered a load note. `step4-capture.md`: no capture launcher for this run script yet (`ls` its dir for a `capture.spec` first -- one there is the validated setup, `step4-run.md`), or its source/arming/filter/cap changed. `step4-capture-memory.md`: untested setup, an OOM, snapshot-skip lines to judge. `step4-capture-speed.md`: setup dominates time to capsule. `step4-distributed.md`: ONE job over several ranks (torchrun, FSDP/TP/EP/PP, any node count). `step4-explode.md`: a magnitude signal (grad norm / loss spike), a wrong finite value (no NaN), or finite spikes before a rare NaN |
| 5 | `step5-read.md` | `step5-empty.md`: `CAPTURE_TO_REPRO_RESULT=NO_CAPSULE`, `NO_REPLAYABLE_GROUP`, or `KERNEL_CAPSULE=`. `step5-kinds.md`: the `[C1]` walk ends at a wrong-value, twin, rerun, `triton.` or `inductor.` op. `step5-collective.md`: G1 is `COLLECTIVE`. `step5-run.md`: running 5a/5b yourself (a failed capture-to-reproducer job, or groups beyond `next_groups.sh`). `step5-replay-env.md`: an `env:` banner not `matches capture`. `step5-replay-guardrail.md`: walk non-finite with no `DIVERGED`, or reproduces at concurrency 1. `contention-replay.md`: a single-process replay outside 5b. `step5-pressure.md`: 5b `NOT_SET_UP`, or `NOT_REPRODUCED` while the model reproduces, or a step-1 `TRIGGER` hint. `step4-distributed.md` (*Reading*, *Replay ladder*): world size > 1 |
| 5N | `step5n-native.md` | only from its exits: no capsule (4), G1 (the largest group) did not reproduce (5), or a setup the capture cannot reach (1/4: `CAPTURE_UNREACHABLE`). `step5n-compiled.md`: N1 finds the NaN may be born in torch.compile'd code (capsule `PROPAGATED` at the first eager op after a compiled module, or no capsule with most of the step compiled) |
| 6 | `step6-finish.md` | `step6-native.md`: the 5N path (a 5N hit, or `KERNEL_CAPSULE=`) |
| 7 | `step7-rootcause.md` | `step7-recipe-sweep.md`: the reproducer's NaN is non-deterministic (recipe track (b)). One `step7-case-*.md` per case, named in step7-rootcause.md with its condition: `nondet` / `deterministic` (`<NAN_KIND>`), `gemm` (a GEMM op wrong on every run), `uninit` (5N poison hit), `compiled` (a Triton / Inductor `tl.*` fault), `model` (`<NAN_ORIGIN>` = model), `collective` (a COLLECTIVE reproducer) |
| 8 | `step8-fix.md` | entered only with a valid `<ROOT_CAUSE>` from step 7. `step8-binary.md`: a patched code object (CLEAN mutation row, hipBLASLt overlay, aiter / CK `.co`). `step8-compiled.md`: a torch.compile model or an Inductor override. `step8-multirank.md`: a COLLECTIVE reproducer, a multi-rank model, or `<CAPTURE_NODES>` > 1 |
| 9 | `step9-report.md` | `step9-report-sweep.md`: step 7's recipe track ran |


## Rules at every step

1. **Paths.** `<REPO_ROOT>` (step 0) is substituted everywhere; it is the `tools/numeric-doctor` directory of a ROCm/MAD checkout, not this skill folder. Tools: `<REPO_ROOT>/scripts/*.py` (flat; on `PYTHONPATH` in every runtime); the execution environment `<REPO_ROOT>/scripts/nd` (below: `nd`), its layers in `scripts/env/`, its jobs in `scripts/jobs/` (`env.md`).
2. **Every GPU command runs through `nd` with `ND_ENV=<ENV>`** (steps 4-8; export it, or prefix each call where exports do not persist): `nd run` for one command on this GPU node, `nd submit -- <job>` for a job. Blocks show the command as `nd run` takes it: single-quoted, paths as `$ND_REPO` / `$ND_ART` (repo and artifact dir as the runtime mounts them), never host paths.
3. **Every file written goes under `<ARTIFACT_DIR>`** -- the runtime mounts only the repo and the artifact dir, and a bad path fails only after the GPU work:

   ```bash
   ARTIFACT_DIR=<REPO_ROOT>/artifacts/<RUN_TAG>   # fresh per investigation, e.g. 2026-10-05-llama-pretrain
   mkdir -p "$ARTIFACT_DIR"/capsules "$ARTIFACT_DIR"/asm &&
     chmod 777 "$ARTIFACT_DIR" "$ARTIFACT_DIR"/capsules "$ARTIFACT_DIR"/asm   # not -R: a rerun hits root-owned job files
   ```

4. **The ledger** (`<LEDGER>` = `<ARTIFACT_DIR>/ledger.md`, append-only) survives compaction; memory does not. **Append the moment a rung yields a number or verdict, before reporting it; re-read it before a choice that depends on an earlier rung** and for every number in the report. One line each, **<= ~200 characters** (detail in a file, the line gives its path): `<NAN_RATE>`/`<FULL_MODEL_RATE>` with script and environment (or the step-2 skip); image (from `<RUN_SCRIPT>`); `<CAPTURE_NODES>`; saved model-source path; `<CONTENTION>`; each 5b verdict **with `n/N`, concurrency, iterations, host**; each tarball path + `sha256sum`; each step-7/8 budget, iteration and outcome; each recipe-sweep row.
5. **Rates are environment-bound** -- (script, image, host and GPU arch, step count, containers per GPU, host threads per process, node count) -- and so are decisions cached from them (step-3 skip, step-4 length and geometry). **Environment changed or a re-measurement disagrees: re-read `<LEDGER>`, re-enter the lowest dependent rung** (usually 3). A low rate is a step-3 problem before a hardware one. Never carry a rate over from a previous run: unmeasured is unmeasured. **The step a NaN or spike appears on is non-deterministic** (MoE: always) unless proven for this case -- bit-identical per-step values from >= 2 runs on different nodes, same flags; environment-bound like a rate (`step4-explode.md`).
6. **Contention travels with every rate**: a contention-gated capsule replayed alone gives a meaningless clean `0/N` (`step1-ask.md`).
7. **Time steps with `scripts/ledger.py`** (writes ledger lines, does the arithmetic):

   ```bash
   LG="python3 <REPO_ROOT>/scripts/ledger.py <LEDGER>"
   $LG start step4;  $LG note step4 "<text>";  $LG job step4 <jobid> "<what>"   # quote: ( ) break the shell
   $LG wait step4 start <question>;  $LG wait step4 end
   $LG end step4     # queue/compute (sacct; overlap once)/waiting-user/other
   $LG skip step2 "<why>"   # a step not run: no start/end; the table lists it as skipped
   $LG table         # step 9
   ```

   Record **every** batch job with `job` (`nd submit --step TAG` does it); relay the `TELL USER:` line `end` prints. Steps 5b-8 are per group: `start step6[G1]` (`[native]` for 5N's package); a bare `start step6` is refused. A re-entered step gets a new `start`.
8. **No skipping ahead, per group**: a group may go to 6-8 while others are in 5b; step 9 waits for every replayed group (`<GROUPS_TO_REPLAY>`) -- and, if G1 did not reproduce or the capture could not reach the model, for step 5N's verdict. Step 7 only from a finished step-6 reproducer, whatever its verdict: a kernel / library fault and a model / numerics bug (undefined arithmetic, an overflow, a bad config or input) both go on to 7-8; step 8 only with a valid `<ROOT_CAUSE>`.
9. **Spend tokens on decisions, not output.** Every call re-reads the whole context (late ~150-190k tokens): cost = calls x context.
   * **Fewer calls.** Batch independent work: the ledger lines a result needs, the next step's file and its first command go in the call that reads the result. Don't list the repository (`ls -R`): the step files name every path. Read each step's file once, whole, in one `cat` (no `sed -n` slices, no offset); after a compaction re-read `<LEDGER>`, then only the current step's file. Never check what a pending job's wait will report anyway. Keep one call's output under ~25k characters (more spills to a file read again): batch two small step files (5-20k) at most; read the one over it (`step7-recipe-sweep.md`: 28k) alone, whole, with the Read tool (no offset / limit). `wc -c` the set when unsure.
   * **Smaller outputs.** Never `cat` a model log (~2,600 lines), job output, capsule dump or model source (map it with `find_capture_points.py`, step 4; read the windows it names). Summarizers: a capsule -- `capsule_info.py <pt>` (op, dirty operands, dtypes/shapes/strides, small integer operands, the `rows` line -- zero / non-finite rows and the ids that fed them --, chain, model frames, the CPU fp64 0/0 check; `capsule_operands.py` loads its operands in an experiment), never an ad-hoc torch.load (no torch on the login node: a one-minute `exec.sh --gpus 0` job, or `apptainer exec <SIF>`); a model wave -- `wave_summary.py <logs> --signal '<NAN_SIGNAL>'` (per-trial verdicts, per-arm rates, `!!` alerts); what the capture did (any log or `logs.json.gz`) -- `capture_digest.py`, never zgrep/unescape JSON by hand; exploding values -- `grad_trajectory.py`; 5b -- the attempt's `summary.txt` / `LADDER_RESULT=`. Else `grep -m` / `tail -n` for the line the decision needs; widen only if ambiguous. Filter a runtime's per-kernel warnings off ad-hoc commands (`2>&1 | grep -vE '<pattern>'`). Quiet flags (`git --no-pager`, `-q`); quote the line that matters and give the path, don't echo files or JSON.
   * **Wait on a job with the prompt cache warm.** After 5 idle minutes the cache expires and the next call
   re-writes the whole context (~150-190k tokens at 1.25x, ~10 warm checks). **Submit and wait in one call**:
   `nd submit ... --wait 200 -- <job>` (no separate `nd status`: every call re-reads the whole context --
   158 wait/status calls were 22% of a batch's tokens, 2026-12-07-4; `ND_JOB=pending`: the per-user submit
   limit, the wait follows it, `env.md`); then, with nothing else to do, **wait in the foreground on every job
   in flight at once: `nd wait <a> <b> ... --max 240`** (`--any`: back at the first that ends; Bash timeout
   >= 300000 ms), repeated. Exit 0: terminal, its last
   lines printed (judge a short job -- `capsule_info.py`, a probe -- from its `LOG=` file, not the tail;
   2026-11-19 a full capsule summary read as "failed" from its last line); exit 3: still running (state, the
   log's last line; `LOG_IDLE=` = silent 10+ min: a quiet phase or a stalled node); exit 4: `HELD` (a launch
   failure never starts by itself) -- `nd stop`, resubmit at once with `--exclude <node>`. A package's
   `run.sh` / `validate.sh` as a vendor runs it: `PACKAGE=<dir> [SCRIPT=validate.sh] nd submit ... --step
   <TAG> -- package_run.sh` (empty environment, from the package's dir), same wait; a job `sbatch`ed outside
   nd: `nd adopt <name> <id> --step <TAG>` first -- never a `squeue` / `sleep` loop. After a resume, ledger
   job ids work (`nd status 144302`). **Never idle 5-40 min** (a `sleep`, a scheduled wakeup, a background
   wait: a cache miss for nothing). Only a job with > 40 min left (`PENDING` after ~15 min, a long sweep tier)
   gets ONE check near its expected end: a background `nd wait <name>` where `SINGLE_SESSION` is unset, else a
   scheduled `nd status`. **`SINGLE_SESSION=1`**: only the foreground `--max <= 300` wait, never a background
   wait loop (it holds the single SSH session; every other command fails: `flock: No locks available`). Useful
   work (step 7's track (a) while (b) sweeps) beats waiting. Typical: a reproducing capture-to-reproducer job
   2-6 min; a reproducing 5b ~40 s (deterministic: ~1 min, the solo probe), a clean 5b attempt +5-20 min; an
   enumerate/`--list-mutations` job ~1 min; a sweep tier 4-10 min; fix validation ~10 min; a values check ~15
   s. A user's status question: `tail -n 5 <LEDGER>` (the capture-to-reproducer job writes phase lines live)
   plus one `nd status <name>`, nothing more. A finished job: read only its last line
   (`CAPTURE_TO_REPRO_RESULT=`, `LADDER_RESULT=`) and the files it names.
10. **Report, then keep climbing.** A rung's result: a line or two, then continue *in the same turn* to the next rung needing no user decision (a reproducing 5b -> 6 -> 7 -> 8 -> 9; interactive: steps 7-8 run in a background fork and the turn ends on the step-6 hand-over, `step6-finish.md` *Then*; 7-8 turned off: 6 -> 9 once every replayed group has a verdict; no capsule, G1 clean, or a capture that cannot reach the model -> 5N -> 6). Never end a turn on "next I'll ...". Stop only for a user decision (compute beyond the step-1 estimate or its threshold, extending a spent step-7/8 budget, an unresolvable CHECK, a model that does not run by itself -- `step2-rate.md`) or to wait on a queued job (rule 9). Inside a step-7/8 loop, iterate until it ends. **One status line per milestone, also between rungs** (image building / ready; capture-to-reproducer job submitted / caught a capsule / replayed; a tool or setup problem and its fix; a test job's result); never > ~5 tool calls or a few minutes of setup without one (2026-11-19/20: user asked "where are we?" three times -- image build, tool fix, multi-item change). One line: what just happened, what runs now.
11. **Talk in the user's terms.** `scripts/jobs/capture_to_repro.sh` is **"the capture-to-reproducer job"**; the first time, say what it does: one 8-GPU job that runs the model until it captures the NaN, replays the capture without the model, and packages the reproducer. **Step 0 is internal: never mention it to the user** -- not by number, not as "step 0", "steps 0-6" or "the step-0 check"; report its results (repo root, GPU and PyTorch gates) only as what they found (e.g. the untested-GPU warning); user-facing step ranges start at 1.
12. **Two announcements are never skipped**: a model that does not run by itself (step 2, `step2-rate.md` *The model does not run*) and the hand-over from the finished reproducer to root-causing and fixing (step 6, `step6-finish.md` *Then*) -- each a short, clearly marked block of its own, not a clause in a status line. **The hand-over ends the turn** (interactive): text printed mid-turn folds under tool output unseen (2026-11-19; twice on 2026-11-24, once after step 7's first submit) -- so steps 7-8 go to a background fork (`step6-finish.md` *Then*) and the block is the turn's last text. Step 9 repeats it at the top of the report.
13. **`<ARTIFACT_DIR>/status.json`**: the investigation's state as data (reproducer, root cause, fix, current step and job), rewritten by `ledger.py` on every ledger line; the numeric-doctor panel and status line read it. Keep the milestone lines exact (`TARBALL`, `LADDER_RESULT=`, `HANDOVER announced`, `ROOT_CAUSE=` / `NO_ROOT_CAUSE`, `FIX=`). `python3 <REPO_ROOT>/scripts/ledger.py <LEDGER> status` rewrites it and prints its one line -- also the answer to a status question while a step-7/8 fork runs; the user can run it (`! <command>`, in the hand-over block) at no token cost, where a "where are we?" turn re-writes the idle context into the cache (2026-11-24/25: 3-5 per session, 0.1-0.2M tokens each).

## Placeholders (the step that sets each; its file defines it)

| name | what | step |
|---|---|---|
| `<REPO_ROOT>` | the checkout (in a runtime: `$ND_REPO`) | 0 |
| `<ARTIFACT_DIR>`, `<LEDGER>` | rule 3, rule 4 | 1 |
| `<RUN_SCRIPT>`, `<NAN_SIGNAL>`, `<ENV>` | runs the model; how its output shows a NaN (or a magnitude threshold regex / wrong-value line, `step4-explode.md`); `<ARTIFACT_DIR>/env.sh`, read as `ND_ENV` (`env.md`) | 1 |
| `<WORLD_SIZE>`, `<NODES>` | ranks / nodes of ONE job (1: independent trials / one node); > 1 -> `step4-distributed.md` (node-count ladder for `<NODES>`) | 1 |
| `<PRIORS>` | `use` (default: earlier investigations of the script order the work, a prior root cause re-tested first) or `none` (fresh eyes; `NUMERIC_DOCTOR_NO_PRIORS=1`) | 1 |
| `<GROUPS_TO_REPLAY>` | `largest` (default: G1 only, first line of `groups_priority.txt`; world size > 1: the origin group) or `all` (`next_groups.sh`) | 1 |
| `<NAN_RATE>` | e.g. "3 of 8 trials" **with its environment** (folded: the step-4 job's control arm), or *unmeasured* (step 2 skipped) | 2 (4) |
| `<MORE_NANS_RUN_SCRIPT>`, `<MORE_NANS_RATE>`; `<FULL_MODEL_RUN_SCRIPT>`, `<FULL_MODEL_RATE>` | step 3's rate-raising variant and rate; the step-3 versions if it ran, else the originals (5N's and step 8's baseline) | 3 |
| `<CAPTURE_NODES>` | fewest nodes still producing the same bug (`CAPTURE_NODES=` ledger line; `<NODES>` without a ladder); every later model run uses it | 4 |
| `<CAPSULE_DIR>` | `<ARTIFACT_DIR>/capsules/`, empty before capture | 4 |
| `<CONTENTION>`, `<OUT_JSON_PATH>`, `<ORIGIN_RANKS>` | processes per GPU at capture, sources, env amplifiers; `<ARTIFACT_DIR>/groups.json`; the manifest's origin rank(s) (world size > 1) | 5a |
| `<CAPSULE_FILE>`, `<CAPSULE_ITER_COUNT>`, `<CAPSULE_CONCURRENCY>` | a group's representative `.pt`; chain runs per copy (1000000); copies per GPU (capture's processes per GPU + 1; one less per OOM, down to 1) | 5b |
| `<RC_BUDGET>`, `<FIX_BUDGET>`, `<NAN_KIND>`, `<NAN_ORIGIN>` | step-7 / step-8 wall-clock budgets; `deterministic` or `non-deterministic` (step-6 reproducer); `system` (kernel / library fault) or `model` (overflow, undefined arithmetic) -- both go through 7-8 | 7, 8 |
| `<REPORT_JSON>`, `<ASM_DIR>`, `<MUTATE_ONLY>` | `<ARTIFACT_DIR>/mutations.json`; `<ARTIFACT_DIR>/asm/`; the current sweep tier's `--mutate-only` flags | 7 (recipe) |
| `<ROOT_CAUSE>`, `<FIX>` | a validated root cause, or `NO_ROOT_CAUSE`; the fix artifact's path, or `NO_FIX` | 7, 8 |

## The ladder (the step files hold the rules)

**0. Resolve `<REPO_ROOT>` and run the gates -- ONE call, silently.** With `<SKILL_DIR>` = this file's directory, and `<RUN_SCRIPT>` if the request names it:

```bash
S=<SKILL_DIR>; R=; G=$(git rev-parse --show-toplevel 2>/dev/null)
for d in "$NUMERIC_DOCTOR_ROOT" "$S/../.." "$PWD" "$PWD/tools/numeric-doctor" "$G" "$G/tools/numeric-doctor"; do
  [ -n "$d" ] && [ -f "$d/scripts/replay_nan_op.py" ] && { R=$(cd -P "$d" && pwd -P); break; }
done
echo "SKILL_DIR=$(cd -P "$S" && pwd -P) REPO_ROOT=${R:-NONE} SKILL_COMMIT=$(git -C "$S" rev-parse --short HEAD 2>/dev/null || echo none)"
for t in nd compare_nan_capsules.py op_nan_capture.py kernel_mutations.py kernel_patch.py replay_nan_op.py; do
  [ -e "$R/scripts/$t" ] || echo "MISSING scripts/$t"; done
python3 "$R/scripts/gpu_check.py"                    # GPU gate: no torch needed
python3 "$R/scripts/framework_check.py" <RUN_SCRIPT>  # PyTorch gate: only if <RUN_SCRIPT> is known
```

In the same turn, read `<SKILL_DIR>/reference/step1-ask.md` whole in one `cat` (rule 9); env.md gets its own call, in step 1.

`REPO_ROOT` is the first match, verbatim. **`NONE` or a `MISSING` line: stop and ask**
-- never guess. `NONE` usually means this skill was installed on its own (the tools are
not in the skill folder) and the session is not in a ROCm/MAD checkout: ask for the path
of a checkout, or offer `git clone https://github.com/ROCm/MAD.git`; the root is its
`tools/numeric-doctor`, which the user can also give as `NUMERIC_DOCTOR_ROOT`. No artifact dir or ledger yet: `<RUN_TAG>` names the model, so step 1
creates both once `<RUN_SCRIPT>` is known. The gates, each on its last line:

* **PyTorch gate** (`FRAMEWORK=<f> VERDICT=<v>`; static, login node) -- the first thing done with `<RUN_SCRIPT>`, before anything is created: here if the request names it, else right after step 1's question 1. Every rung hooks PyTorch's dispatcher, so a non-PyTorch model gets nothing. `RUN` (`pytorch`): continue; step 1 ledgers the line.
* **GPU gate** (`GPU=<name> ARCH=<arch> VERDICT=<v>`): `SUPPORTED` (gfx942, gfx950, gfx1250, newer Instinct MI<n>, n >= 300): nothing to say; step 1 ledgers the line. `NO_GPU` (exit 5, a login node): step 1's `<ENV>` check decides, on the model's GPUs, before any wave.
* **Anything else** -- `SKIP`, `ASK`, `UNTESTED` (here or in step 1's `<ENV>` check): read `step0-gates.md` before printing anything; it holds the warning to print and what to do.

1. **Ask** only for the run script (PyTorch gate after it); everything else takes its default unless the user asks to choose.
2. **Run and measure** (default on): the model must run by itself, else stop and tell the user. `<NODES>` = 1: folded into step 4's job (its control arm is the rate, `step2-folded.md`) -- ledger `$LG skip step2 "folded into step 4 ..."`, **no `start`** (a folded step has no visit); a separate wave only on request or for step 3. Skipped = *unmeasured*, never a prior run's rate. No signal at all (silently wrong outputs): differential mode first (`step2-diff.md`) -- its check mode is then `<NAN_SIGNAL>`.
3. **Raise** (default off; only on request): skip if high; else oversubscribe.
4. **Capture** with a control arm, as the capture-to-reproducer job (capture -> 5a -> 5b(G1) -> package); `<NODES>` > 1: the node-count ladder first.
5. **Read** the grouping and each 5b verdict (`<GROUPS_TO_REPLAY>`); clean while the model is not: `step5-pressure.md`.
5N. **Native fallback** (automatic): no capsule, G1 clean, or the capture cannot reach the model (`CAPTURE_UNREACHABLE`: skips 4-5) -> a standalone script; a hit goes to 6.
6. **Finish the reproducer** (tarball + README). Not root-caused or fixed yet. Announce the hand-over to root-causing and fixing.
7. **Root-causing** (default on, `<RC_BUDGET>` defaulted; a system bug and a model bug alike): track (a) always, (b) a recipe for `<NAN_KIND>` (system bugs).
8. **Fixing** (default on, `<FIX_BUDGET>` defaulted, needs `<ROOT_CAUSE>`): look for all three kinds -- the real fix (kernel / library / model / config), a targeted workaround (only the affected calls), a broad one -- and ship every one that exists, labelled, recommended first.
9. **Close**: restore the source, hand over `<ARTIFACT_DIR>`, `$LG table`, report (reproducer, `<ROOT_CAUSE>`, `<FIX>`).
