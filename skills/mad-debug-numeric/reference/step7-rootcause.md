# Step 7 (on by default, budgeted): root-causing -- a loop over the step-6 reproducer

Step 7 finds **why** the NaN happens from step 6's reproducer only (tarball or `repro-native/`)
-- never a model run (a model NaN also reads model source / config statically: *Model / numerics
NaN*). Ends with a valid `<ROOT_CAUSE>`, or `NO_ROOT_CAUSE` once `<RC_BUDGET>` is spent. Tag `step7[<G>]`, one loop per distinct kernel/reproducer.

## Entry

**A COLLECTIVE reproducer** (`step4-distributed.md` *Synchronous collectives*: `COLLECTIVE_FAULT`,
member ranks' capsules replayed through the framework): read `step7-case-collective.md`.

**Running as the step-7/8 fork** (`step6-finish.md` *Then*): no user. Every user decision below
(budget / node-hours beyond the step-1 threshold, a sweep plan's cost, extending a spent budget)
ends the fork, last line `NEEDS_USER: <the question, with the default>` -- the main
session asks it and spawns a new fork resuming from `<LEDGER>` and the last `iter-<k>.md`.

0. **The reproducer is finished first**: step 6's tarball verified from an extracted copy
   (`verified-from-extracted-copy` / the verify job's pass in `<LEDGER>`). Meanwhile only
   **prepare** (priors, `hypotheses.md`, plans): no experiment (wrong artifact), no `step7` visit
   (double-counted time; 2026-11-20 torchcompile: step 7 started 4 min before step 6 closed).
1. **Wanted?** Step-1 Q4, default **yes** (unattended: yes). Off (Q4 `no`, or "stop at the
   reproducer" anywhere, step-6 hand-over included) -> `$LG skip step7 "<why>"` (and
   `$LG skip step8 "no root-causing"`), step 9. "ask me after 6": the step-6 hand-over asked it.
2. **`<RC_BUDGET>`** -- **default mode: take the default, don't ask** (a budget given at the
   step-6 hand-over wins). Ask (one line) only in ask-me mode, or when the defaults' node-hours for
   steps 7+8 exceed the step-1 threshold (8 node-hours; beyond the allocation: CLAUDE.md
   confirmation). Wall clock, both tracks, after classifying `<NAN_KIND>` (item 3): **1 h when the
   reproducer hits every run** (2026-11-09: 4 iterations, 18 min), **4 h** when
   non-deterministic; plus node-hours. **Step 8 wanted too: set (or ask) `<FIX_BUDGET>` with it**
   (**1 h** env workaround or model / config fix on a deterministic reproducer, **4 h** kernel
   patch; plus node-hours) -- a later second question once waited 24 min. Ledger both.
3. **Classify `<NAN_KIND>` and `<NAN_ORIGIN>`** from `<LEDGER>` (don't re-measure); ledger both
   with evidence:

   | `<NAN_KIND>` | evidence |
   |---|---|
   | `deterministic` | `[C1]` walk non-finite with no `DIVERGED`; or the reproducer hits every run (`n/N = N/N`), solo too (5N: "hits every run, also solo") |
   | `non-deterministic` | `0 < n < N` at the reproducing concurrency; contention-gated; a `DIVERGED` walk |

   | `<NAN_ORIGIN>` | verdict (step 5 / 5N; both go through steps 7-8) |
   |---|---|
   | `system` | `KERNEL_BUG`, `KERNEL_BUG_UNVERIFIED`, `NATIVE_KERNEL_BUG`, `NATIVE_UNVERIFIED`: the op returns non-finite where the fp64 reference is finite (kernel, library, compiler, runtime, hardware) |
   | `model` | `FP32_OVERFLOW?` (overflow, or undefined arithmetic -- the walk's reason line), `NATIVE_MATH`, `NATIVE_FP32_OVERFLOW`: the op computes faithfully, the true result is not finite -- the model handed it those values |

4. **Pick the tracks** -- (a) always; (b) only if a recipe exists for `<NAN_KIND>` and
   `<NAN_ORIGIN>` is `system`:

   | `<NAN_KIND>` | (b) recipe |
   |---|---|
   | `non-deterministic` | the mutation sweep, `step7-recipe-sweep.md` (no `identity` / `nans_to_nops`) |
   | `deterministic` | none -- track (a) only |

   A new recipe is a row here plus its own `step7-recipe-*.md`.

5. **Prior work on the same kernel** (`<PRIORS>` = none: ledger `prior: skipped (PRIORS=none)`):
   `grep -lE
   '<solution index>|<kernel name prefix, ~60 chars>' <REPO_ROOT>/artifacts/*/rootcause/ROOT_CAUSE.md
   <REPO_ROOT>/artifacts/*/ledger.md` (both from `kernel.*.txt`). A hit is a **hypothesis, not a
   result**: read only its `ROOT_CAUSE.md` head (Where / Mechanism), add `open (prior: <path>)` to
   `hypotheses.md`, test its causal experiment first on *this* reproducer (rule 5: never carry its
   rates). Ledger `prior: <path>` or `prior: none`; the report says "re-confirmed from <path>" for a root cause that came from it -- a confirmation, not a discovery.
6. `mkdir -p <ARTIFACT_DIR>/rootcause`; `$LG start step7[<G>]` -- time entry questions under the
   same tag (`$LG wait step7[<G>] start <question>`), never a bare `step7` visit around it (its `other` would hold the
   whole group loop and the step-9 table would count it twice; `ledger.py` subtracts nested visits,
   but a bare visit still reads as work).

## Run (a) and (b) in parallel

The tracks race; neither waits on the other.

**Every experiment, both tracks (and step 8's validation):** `nd submit --prefer-node <host>`, the
node 5b reproduced on (attempt dir `c<C>.<tag>.<host>`) -- pinned while idle, else anywhere (never
queue: 6.8 min, 2026-11-14) -- **always with a stock arm**: hipBLASLt solutions vary per node, so
a clean stock arm means "not this node", never evidence (four off-node iterations, 2026-11-14):
re-submit with `--node <host>` (or another node that reproduced, `<LEDGER>`).
**Runs sized by `power.py`** from the reproducer's rate under the same load (`RUNS=`, 30 expected hits), not a
round 1M; a CLEAN checked with `power.py <rate> --clean 0/<runs>`.

* **Start (b) first**: tiered plan (every applicable mutator, weakest first), cost confirmed
  (`step7-recipe-sweep.md`), tier 1 as a batch job (`$LG job`), wait per SKILL.md rule 9 (a long
  tier: one check near its end).
* **Run (a) while (b)'s job queues and runs**, on separate jobs; never load a node (b) is sweeping
  (unrelated load comes off, `step7-recipe-sweep.md`).
* **Share findings at iteration boundaries**: a sweep row feeds (a) (a CLEAN
  `sbarrier_ds_write_read` = look for a RAW LDS race); an (a) finding can suggest the next recipe.

## The loop body (one iteration = `rootcause/iter-<k>.md`)

**1. Gather.** Re-read `<LEDGER>`'s `step7` lines, `rootcause/hypotheses.md`, the last
`iter-<k-1>.md` (after a compaction: these first, nothing else), and (b) rows landed since
(`<REPORT_JSON>` or its `.jsonl` journal). Open `iter-<k>.md` with **Status** (elapsed vs
`<RC_BUDGET>`, jobs in flight per track), **Learned last iteration** (a non-discriminating
experiment is a lesson, not a result), **Excluded** (each with experiment and power),
**This iteration** (open hypotheses, cheapest decisive first).

**Batch an iteration's experiments into one job.** A job starts in ~2 s, but each submit/wait/read
costs a turn (2026-11-23: 8-17 jobs per investigation, several under 10 s, 6-21 min between jobs
vs 5-31 min of GPU time). Independent probes go in one script (`exec.sh --gpus all`, each on its
own GPU, or in sequence when seconds long), each printing one `<NAME>_RESULT=` line. Split only
experiments whose design depends on another's result.

`rootcause/hypotheses.md`: `id | hypothesis | track | status
(open / excluded / supported / confirmed) | evidence path`. Never re-test an excluded row without
a stated reason.

**2. Track (a): native LLM debugging.** Per hypothesis, the cheapest experiment that tells it
from the others. Read the case files whose condition holds:

* `<NAN_KIND>` = `non-deterministic`: `step7-case-nondet.md` (first-iteration experiments).
* `<NAN_KIND>` = `deterministic`: `step7-case-deterministic.md` (first iteration).
* **Deterministic GEMM** (`mm`/`addmm`/`bmm`/`_grouped_mm` wrong or NaN on every run):
  `step7-case-gemm.md`.
* **Read of uninitialized memory** (5N's poison test hit, or a capsule's kept `uninit` operand is
  read by the op): `step7-case-uninit.md`.
* **Deterministic, value-dependent fault in a compiled (Triton / Inductor) kernel** (5N reduced it
  to one `tl.*` op, `step5n-compiled.md` C2, or an `inductor.*` / `triton.*` op capsule captured directly):
  `step7-case-compiled.md`.
* **Model / numerics NaN** (`<NAN_ORIGIN>` = `model`): `step7-case-model.md`.

Then, per hypothesis (a `system` NaN), e.g.:

* read the kernel (`--disasm`, `<ASM_DIR>`, aiter/CK source, Tensile solution) and library path;
* vary one thing (shape, stride/alignment, dtype, precision flag, `--solution-index`, workspace,
  concurrency, co-tenant): does the NaN follow?;
* a second implementation (`step5-replay-guardrail.md` items 1-3), per-op fp64 values, operand
  repair; minimal instrumentation or a patched build;
* **the failure signature** -- how the output is wrong: `scripts/failure_signature.py`
  (`signature(out, ref, prev)`; replays print `SIGNATURE`): NaN / Inf / dtype-max saturation /
  zeros / garbage / the previous run's value / small error, where (rows, aligned runs), the
  reference's range there. Its `reading:` is a hypothesis, never a verdict;
* **a twin capsule's disagreement**: `twins.check(op, func, args, kwargs, pre)` on the operands
  (`capsule_operands.load`) returns both outputs; which rows / tiles / splits differ, and how much,
  maps the fault (stale split, skipped tile, one head); a `native` twin is the fix's value reference;
* **differential replay** (*Why was it not prevented?*): same package, another arch / library
  version / build.

**An intervention must keep the code path.** Libraries dispatch on size, dtype, arch and env: a
change removing the NaN may just have moved the call. Log the implementation each arm ran (library
log / debug env, a probe print, `LoadKernel` lines, a collective's communicator); if it moved, add
an arm forcing the original path with only the suspect condition changed. Dtype / precision
switches move it silently (size thresholds are often per dtype; 2026-12-01: `collective_arms.sh`'s
`path=` showed it) -- pin the path with the library's own size knob.

Each GPU run is an `nd submit` job (`--step 'step7[<G>]'`), output under `rootcause/`.
**Power as everywhere**: "NaN gone" needs >= 3 expected hits at the reproducer's rate; below,
`UNDERPOWERED`, never an exclusion.
**A reference is computed where the bug cannot reach it**: CPU fp64, or a GPU process with the
suspect component off at start (`PYTORCH_TUNABLEOP_ENABLED=0`; under TunableOp GPU fp64 gave
absmax 448 vs CPU 0 and in-process `torch.cuda.tunable.enable(False)` did not help -- an equivalence check and a random-data reference were silently wrong until
moved to the CPU, 2026-12-01;
then GPU fp64 is fine: 0.1 s, bit-exact). **And it is computed once, at the size it needs.**
CPU fp64 of a 1.2-TFLOP GEMM: 161 s (no faster at 384 threads); per arm it cost a step 8 ~35 of
54 min (2026-12-05). `torch.save` it beside the arms, or compare a row sample (128 rows: ~1.5 s)
-- the replay's `[2]` does for `_scaled_mm` (magnitude bound + sampled rows; `--full-reference`
for all), so `env_workaround_validate.sh`'s arms already check values cheaply.

**3. Track (b): the recipe.** Fold landed rows into `hypotheses.md` (a CLEAN row with its
`expected_hits` supports a mechanism). Tier 2 next: the stronger sibling of every tier-1 row not a
powered `CLEAN` (`step7-recipe-sweep.md`); a powered `CLEAN`'s stronger sibling is predetermined
`CLEAN`, not run.

**4. Decide.** Ledger one line: `step7[<G>] iter <k>: <verdict>; <path>`.

* **Root cause found** -> write `rootcause/ROOT_CAUSE.md`, stop the loop, cancel (b)'s jobs (its
  journal resumes them) and say so. Valid only with all of:
  * **where**: kernel + instruction addresses, or a source file:line / op; **a generated kernel** (a
    Tensile / hipBLASLt solution, an Inductor / Triton kernel, a generated asm `.co`) also names the
    generator's code that emits the faulty sequence (`file:Class.function`, step9-report.md
    `location.source`), read in the generator's public source at the image's release tag (item 1's
    `curl` recipe under *Why was it not prevented?*) -- not from the binary alone; unreachable: say so
    in `ROOT_CAUSE.md`. One of three runs on the same kernel skipped the fetch and shipped the sites
    without the code that wrote them (2026-12-07);
  * **mechanism**: how a NaN comes out (e.g. a wave reads an LDS tile before its producer's
    write, a missing `s_waitcnt`, overflow in an fp16 accumulator);
  * **trigger**: why it fires at the reproducer's rate and load, and why it is `<NAN_KIND>`;
  * **causal evidence**: an intervention on the mechanism makes the reproducer clean at
    sufficient power, `NAN` again when undone (correlation or reading alone: a hypothesis);
  * consistent with every ledger fact (rates, clean loads, 5N removals);
  * **why it was not prevented** (*Why was it not prevented?*): the code's defence for this
    condition (or "none") and why it did not apply.
* **Budget left** -> next iteration.
* **Budget spent** -> `<ROOT_CAUSE>` = `NO_ROOT_CAUSE`: write `rootcause/ROOT_CAUSE.md` anyway
  with excluded and still-open hypotheses; cancel in-flight jobs or ask whether to let a nearly
  finished one land.

## Why was it not prevented? (before a root cause counts as found)

A mechanism is where the code went wrong, not why: code usually means to handle the condition it
failed on. Ask, in order; answers go in `ROOT_CAUSE.md` (*Defence*):

1. **Intent.** Does the code try to handle this condition? A guard is **inline** (bounds / range
   check, clamp, mask, barrier / wait / fence, assert, fallback) or **state set beforehand**
   (hardware mode: saturation, denormals, rounding, IEEE / clamp bits; zero-fill / sentinel init;
   a library / framework flag; input / config validation). Read the site AND everything before
   it on the same data and thread (prologue, init of objects used, launch wrapper, host config).
   **Finding one guard does not end the search** -- one that runs after the damage, or covers
   another case, is a finding, not the answer: list every guard on the path, each with whether
   it covers this condition. None -> *Defence: none* (a real finding). Read the version that RAN:
   wheels / images often lack C++/HIP sources (vLLM, aiter, hipBLASLt) -- use the public repo at
   the matching release tag (`<pkg>.__version__`, the image's package list); ledger URL and tag.
   WebFetch to github.com may be refused (a login node, 2026-11-23); `curl -sL` from the login node works: tree
   API (`https://api.github.com/repos/<org>/<repo>/git/trees/<tag>?recursive=1`; paths move, e.g.
   `csrc/<dir>/` -> `csrc/rocm/<dir>/`), then
   `https://raw.githubusercontent.com/<org>/<repo>/<tag>/<path>` into `rootcause/src_<tag>/`.
   Neither reachable: say so, rest the Defence on the binary (item 3).
2. **Applicability.** Why did it not apply here? Arch (`#if defined(__gfx9xx__)`, per-arch table),
   build flag / macro (debug-only), runtime switch (env, config, caller-set mode), version (added
   later), dispatch (another path has it), ordering (runs after the damage): find which side this
   run was on.
3. **Binary, not only source.** Is the branch in the code object THIS GPU loads?
   `scripts/gpu_objects.py <the library's .so / .co>` (no `--arch`: the per-arch difference is the evidence --
   a run that filtered to its own arch missed an arch-only guard, 2026-12-07-4)
   `--kernel <regex> --grep '<the guard's instruction or call>'` counts the pattern per kernel per arch; `ARCH_DIFF` names arches whose
   code differs for the same kernels. Grep these guard signatures whatever the source suggests
   (source can be compiled out):

   * a hardware mode set (saturation / overflow, denormals, rounding, IEEE, clamp):
     `s_setreg|s_denorm_mode|s_round_mode`
   * a clamp / saturate on an instruction: ` clamp` (the VOP modifier), `v_med3|v_min_f|v_max_f`
   * a wait / barrier / fence: `s_waitcnt|s_barrier|buffer_wbl2|buffer_inv`
   * a bounds or range check: `v_cmp_|s_cmp_` near the site, `s_cbranch`
   * a call to a checking / helper function: `s_swappc|s_getpc`, or the callee's name

   `ARCH_DIFF` -> find the source conditional (`#if`) explaining it.
4. **Differential replay** (2-3 leave it open, or to confirm): the SAME step-6 package, ONE axis
   changed -- another Instinct arch (`sinfo` partitions; `gpu_check.py` names it), the library's
   previous / next release (another image), a shipped build / config variant. Behaviour that differs localises the bug to what differs: on another
   arch = per-arch compiled code; NaN in one release only = a regression. `run.sh` takes `IMAGE=<another image>` and runs on any node of a site (`ND_ENV=` a
   profile of another site/arch: `scripts/env/profiles/`); native packages the same. Ledger which
   axes were reachable -- an axis not tried is not an exclusion; no other arch reachable: step 3's
   `ARCH_DIFF` is the cross-arch evidence.

A defence that exists but did not apply is the root cause's real *where* (the condition, the
missing branch); the mechanism stays as evidence. Budget: one or two loop iterations of reading
and `gpu_objects.py`; a differential replay is one job per axis.

## Exit

`$LG end step7[<G>]`; ledger `<ROOT_CAUSE>` (valid + one-line summary, or `NO_ROOT_CAUSE`) and
the path. Tell the user in two lines. Valid and fixing not turned off (step-1 Q4) -> step 8; else
step 9.
