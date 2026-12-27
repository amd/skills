# Step 8 (on by default, budgeted): fixing -- a loop over `<ROOT_CAUSE>`

**Entered only with a valid `<ROOT_CAUSE>`** (`rootcause/ROOT_CAUSE.md`, all validity items of
`step7-rootcause.md`); `NO_ROOT_CAUSE` / step 7 skipped: `$LG skip step8 "no root cause"`, step 9.
Ends with `<FIX>` (package of **every** fix / workaround found, labelled, *Three kinds of fix*) or
`NO_FIX` once `<FIX_BUDGET>` is spent. Tag `step8[<G>]`.

Also read: `step8-binary.md` if the fix is a patched code object (CLEAN mutation row, hipBLASLt
overlay, aiter / CK `.co`); `step8-compiled.md` if the model uses torch.compile or the fix is an
Inductor override; `step8-multirank.md` if the reproducer is COLLECTIVE, the model multi-rank, or
`<CAPTURE_NODES>` > 1.

## Three kinds of fix -- look for all three, ship all that exist

User: **least reach and least cost** today; code owner: the real fix. One workaround does not end
step 8. One id per candidate in `fix/candidates.md`:

| kind | id | what | e.g. (a tuned GEMM solution that returns wrong values for one problem key) |
|---|---|---|---|
| **real fix** | `R<n>` | the change to the faulty code `ROOT_CAUSE.md` names (its `location.source` / kernel / sites), in its own repo and language | the corrected code in the library that selects or implements the faulty kernel, as a diff against the image's library commit |
| | | **a generated code object** (a Tensile kernel in hipBLASLt, an asm `.co`): the patched object at the named sites IS the real fix (`validated` when run as a library overlay), not a T; the generator change emitting it ships as the same `R<n>`'s source form (`fix.untested` until built). 2026-12-01: two runs labelled the identical 3-site overlay R1 (`FIX`) and T1 (`WORKAROUND`) | |
| **targeted workaround** | `T<n>` | narrower in **scope** (routes **only the affected calls** around the faulty code: one problem key -- shape / dtype / layout --, call site, module or tuned entry) or in **mechanism** (forces only the value step 7 found faulty); all else keeps its stock path and speed | the tuned-results rows of the affected GEMMs (every row the bug reaches, not only the one that NaN'd) set to `Default`; or the library's own per-candidate validation at tuning time |
| **broad workaround** | `B<n>` | switches the component off for the whole process | `PYTORCH_TUNABLEOP_ENABLED=0`; the component table below |

* **Narrowest first, but the broad one early.** A B (often the step-7 causal knob) validates in one
  job: take it first, spend the rest of `<FIX_BUDGET>` on T and R. Never stop at B with budget left.
* **Narrow a broad knob by mechanism before by scope.** First T: the narrowest setting of the
  mechanism a B switches off (remap, dynamic grid, fast path) that still fixes it -- the faulty
  value forced via the library's finer knob (list them, as in step 7) or computed correctly; then
  routing. Clean shapes must stay bit-identical, per-launch time within noise -- else it is a B.
* **Scope a T by the root cause's own conditions** (`ROOT_CAUSE.md` *Conditions*): exactly the
  calls computing wrong (`rootcause/` scope experiment), not only those that NaN'd. Say what it
  leaves untouched and what it misses (a shape tuned later, a new module; a frozen tuned file needs re-editing after a re-tune,
  a tuning-time check does not).
* **Measure the cost of every workaround**: model vs stock (`AB` lines: `tps=`, else `s_per_step=`,
  incl. startup), reproducer per-launch time. **Like with like**: NaN'd stock processes stop and
  free the GPU -- compare only runs that finished in both arms, or time an identity arm
  (2026-12-01: +50% from the first A/B, +2% from NaN-free containers). Quote cost beside scope ("4 backward GEMM shapes on
  `Default`, step time +0%" vs "every GEMM untuned, +X%"). Scope you cannot state = broad.
* **The real fix ships even when it cannot be applied here** (needs a rebuild; closed kernel):
  minimal diff vs the **exact version the image runs** (`torch.version.git_version`, library
  commit / version; fetch via `WebFetch` / `git`) -- file, function, why it works, build + apply.
  Label by the strongest validation run: 1. `validated` (reproducer + model; pure-Python, patched
  `.co`, overlay); 2. `checked by equivalence` (patched logic exercised another way on the
  reproducer's operands -- fixed code's arguments, public-API branch, numerical emulation; say what
  it does and does not prove); 3. `not validated here -- please try` (with the exact command: `validate.sh`'s arm,
  build line). A workaround never replaces or is called the fix (*2. Propose*).
* **No real fix possible** only for closed code (say so in its row; give the vendor reproducer,
  kernel name, bench line). Open source (hipBLASLt / Tensile, rocBLAS, CK, aiter, PyTorch, Triton)
  always gets an R (`not validated here` at worst); a vendor hand-off goes beside it, never instead.

## Entry

In the step-7/8 fork (`step6-finish.md` *Then*) every stop for the user ends the fork with a
`NEEDS_USER:` line, as in step 7 (`step7-rootcause.md`, *Running as the step-7/8 fork*).

1. **Wanted?** Step-1 Q4, default **yes** (or its answer after step 6). Off ->
   `$LG skip step8 "<why>"`, step 9.
2. **`<FIX_BUDGET>`** -- set at step 7's entry (`step7-rootcause.md` *Entry*; default mode: the
   default, unasked); else here: wall clock (1 h for an env workaround or a model / config fix on
   a deterministic reproducer -- 2026-11-09: 14 min incl. a 9-min model A/B; 4 h for a kernel
   patch) and node-hours; ledger it. It counts loop time (`$LG` `other` + `compute`), not user waits:
   quote "remaining" so (overnight away is not spent).
3. `mkdir -p <ARTIFACT_DIR>/fix`; `$LG start step8[<G>]`.

## The loop body (one iteration = `fix/iter-<k>.md`)

**1. Gather.** Re-read `<LEDGER>`'s `step8` lines, `rootcause/ROOT_CAUSE.md`,
`fix/candidates.md`, `iter-<k-1>.md`. Open `iter-<k>.md`: **Status** (elapsed vs `<FIX_BUDGET>`,
jobs), **Learned last iteration** (NaNs / wrong / slow / no build / didn't apply), **Excluded** (why),
**This iteration** (candidate, why).

`fix/candidates.md`: `id (R/T/B<n>) | kind | change | where | scope (what it reaches) | result
(NAN / CLEAN / WRONG / ERROR / UNDERPOWERED / NOT_VALIDATED) | cost | evidence path`.

**2. Propose a fix (native LLM).** Smallest change removing the named mechanism where
named: the missing `s_barrier` / `s_waitcnt` (a CLEAN `sbarrier_only_*` row is a fix's shape), a
guard, a wider accumulator. **A setting that only routes around the faulty code is a workaround,
never the fix**, even the library's own: label by whether the faulty kernel / branch still runs. **Never** a
symptom mask (`nan_to_num`, clamping the output, skipping the step). Patch file + what applies it
(`.co` / library overlay via `kernel_patch.py`, source diff, env setting).

**A model / numerics root cause** (`<NAN_ORIGIN>` = `model`): `step7-case-model.md` *Step 8* (one change per
necessary condition, the trigger counts as one; no symptom mask).

**Targeted workaround: narrow the scope to the affected calls.** Narrowest handle first:
**per-problem** (a tuned-results row, a solution override for one GEMM key, an exclusion list),
**per-call-site** in a working copy (a `module_filter_fn` excluding one module, a context manager
around one call, a dtype at one site), **per-op-class** (one op family / dtype pair). Validate on
reproducer (stock `NAN`, workaround clean, values correct) and model; cost.

**Broad workaround: turn the component off.** Cheap, shippable today, widest: `fix/README.md`
names what else it slows or changes, its cost. When `<ROOT_CAUSE>` sits in (extend the list):

| component | off | on |
|---|---|---|
| HipBlasLt | `TORCH_BLAS_PREFER_HIPBLASLT=0` | `TORCH_BLAS_PREFER_HIPBLASLT=1` |
| hipBLASLt stream-K XCD remap | `TENSILE_FIXED_WGMXCC=1` (~1% on the affected GEMM) | unset |
| hipBLASLt stream-K dynamic grid | `TENSILE_STREAMK_DYNAMIC_GRID=0` (+22% there) | unset |
| hipBLASLt solution choice (one bad solution) | targeted: `HIPBLASLT_TUNING_OVERRIDE_FILE=<file>` routes a problem key to another solution -- 7.14 wheel (gfx950, 2026-11-27): first line must be the library's `Git Version: <hash>`, only the FIRST row took effect (120 rows: `No valid solution index`), so one shape; check the dispatched solution (`HIPBLASLT_LOG_MASK=32`) per arm | unset |
| CK / AITER flash attention (SDPA) | `TORCH_ROCM_FA_PREFER_CK=0` | `TORCH_ROCM_FA_PREFER_CK=1` |
| a Triton op Inductor emits | `PYTHONPATH=<REPO_ROOT>/scripts/inductor_override NAN_FIX_INDUCTOR_OVERRIDES='<method>:<emitted text>=<replacement>'` (e.g. `'exp:tl.exp(=libdevice.exp('`; any `TritonOverrides` method; private API) | unset |
| the compiled module as a whole | the model's compile switch for that module (`--compile-layers`), `TORCHDYNAMO_DISABLE=1` | the stock setting |
| PyTorch TunableOp (a tuned GEMM solution) | `PYTORCH_TUNABLEOP_ENABLED=0`; targeted: the affected rows of the results file -> `Default`, or `PYTORCH_TUNABLEOP_NUMERICAL_CHECK=<atol>_<rtol>` at tuning time (torch 2.10 refuses `=1`, and a 0 in either: both > 0) | `PYTORCH_TUNABLEOP_ENABLED=1` |

`TORCH_BLAS_PREFER_HIPBLASLT=0`: rocBLAS runs the same Tensile kernels for bf16/fp16 -- test it
(2026-11-09: `preferred_blas_library("cublas")` failed identically). Step-7 causal knob first: it is already the intervention that made the reproducer clean.

**An env workaround on the reproducer: never `--restore-env`.** It re-applies the capture env
(undoes it). Control first, one job: `scripts/env_workaround_validate.sh <capsule>
"VAR=VALUE ..." [iters]` via `exec.sh` (stock + each arm in its own process, env printed; `PERF_CMD`
times each) -- `[iters]` from `power.py`, `--prefer-node` the 5b node
(`step7-rootcause.md`).

**Model A/B for a multi-rank job** (`model_ab.sh`, `--nodes <CAPTURE_NODES>`): `step8-multirank.md`.
**Single-process trainers**: one `wave.sh` spec (e.g. 2 stock + 3 per fix on 8 GPUs; model fix =
patched source copy in its own line; env/`PYTHONPATH` fix in the env column, `V='a b'` / `V=a` both reach
the trial bare, every word `VAR=VALUE` or the wave stops; aiter `.co`: `step8-binary.md`). **Check the fix landed in every fix trial**: marker (`[fix] inductor sqrt: ...`), compiled: `TORCH_LOGS=output_code` --
`wave_summary.py` alerts on `[fix] ... NOT applied`, `inductor_override` stops (ERROR, not a stock verdict; 2026-11-23:
a quoted value, five "fixed" trials ran stock). `WAVE_DIR` (and `CAPSULE_DIR`) **outside `fix/`**:
`<ART>/fix_ab/wave` (no trial logs in the tarball); `wave_summary.<tag>.txt` lands in `<ART>/fix_ab/`.

Model run: `<FULL_MODEL_RUN_SCRIPT>` `N ~ 3m/k` on, `N` off, from `<FULL_MODEL_RATE>` (state `N`;
*unmeasured* = on arm as control), by `<NAN_SIGNAL>`, **both arms in one wave** if GPUs allow
(fixed-container-name trap). **Verify the toggle landed** per arm (echo the variable; `nd run`
prints nothing) -- a dropped var reads clean. Report both counts (7/10 vs 0/10 concludes; 1/10 vs
0/10: raise `N`) and the off arm's step time.

**3. Validate on the step-6 reproducer, with the fix applied** (a torch.compile model or an Inductor
override: `step8-compiled.md` *Torch.compile arms* first): an `nd submit` job (`--step
'step8[<G>]'`) at its own load (same copies, co-tenant, `--contend`, `--restore-env`). Work files
(outputs, logs, overlays) in `fix_work/`; `fix/` holds what ships.
**A candidate step 7 already ran clean on this reproducer** (a CLEAN sweep row, the causal knob's
clean arm, a factor arm -- or one whose mechanism step 7 removed by another route on it: a hand-written
kernel with the fixed op, the knob set another way; 2026-12-06-4: two runs re-ran such a candidate alone) **gets no separate job here**: package it now (*4. Decide*) and the
as-shipped `validate.sh` run is its reproducer validation -- the same arms run before and after
packaging cost two jobs for one answer (2026-12-06: `fval` + `verifyfix`, `fixrepro` + `verifyfix`
in 4 of 10 runs, 3-8 min each). A separate job here only for a candidate still being chosen.
**Never a job that runs the arms `validate.sh` will run** (an `fval` / `fixrepro` of the same capsule,
stock + fixes): write those arms as `validate.sh`'s `--cmd`, pack, and the verify job is that run
(2026-12-07: still two extra jobs in one run).

* **`operands: SYNTHETIC-INCONSISTENT` cannot validate a fix** (NaNs on a correct kernel):
  `attn_consistent_check.py --save stock.pt`, then with the fix `--compare stock.pt` -- all finite
  and `IDENTICAL-on-stock-finite`; ship it as `validate.sh`.
* **Control in the same job**: unpatched still `NAN`, else void. **A clean control off the 5b node
  is a node-bound reproducer**, not a fixed bug: a library GEMM's bad shapes can move from node to
  node (2026-11-23, stream-K: the captured M reproduced only there; three other nodes computed it
  correctly). Re-run there (`--node <5b host>`, `<LEDGER>`); held for hours: a node-independent
  check, e.g. `gemm_shape_probe.py sweep` over the band (bad sizes stock, none fixed) in
  `validate.sh` (`--tool`), and say in `fix/README.md` and the report the capsule arm is node-bound.
* **Patched: CLEAN with power** -- >= 3 expected hits; fewer is `UNDERPOWERED`: raise, never pass.
* **Correct values**: match the fp64 reference (computed once where the bug cannot reach -- CPU or
  component off at process start, `step7-rootcause.md` -- or the unpatched finite runs) within
  tolerance, else `WRONG`. Error over normal-range and subnormal references separately: a correct op
  on fp32 subnormals is up to ~1e-2 relative off (2.9e-3 elementwise, 2026-11-11) -- not `WRONG`. Hand-written checks print `n/a (none sampled)` for an empty class, never `nan`
  (2026-11-14), and never `.max()` an empty selection.
* **A tolerance-based fix** (a numerical check, an allclose gate): its absolute tolerance must sit well
  below the op's output magnitude on the real operands -- an atol of 0.1 on outputs near 1e-14 accepts
  any wrong finite value. Measure the output scale first, and test the fix on the failing operands.
* Cost: per-launch time vs unpatched; a large regression is reported, not a failure.
* Binary patch: `.diff` read back (identical = never landed).

**3b. Validate on the model, every candidate -- not only workarounds.** A clean reproducer proves the mechanism is fixed, not that the model is NaN-free. The model A/B above
(interleaved, by `<NAN_SIGNAL>`, load verified per attempt: a print marker grepped from logs).
**One A/B for all of them**: stock plus one arm per candidate that passed the reproducer (R, T and B
together) in ONE wave, GPUs split between arms -- not an A/B per candidate as each is found (a second
A/B for a T after R validated: +5 min, 2026-12-06). Every fix trial prints what it loaded (the
Inductor `[fix]` line; aiter `LoadKernel ... overlay`; a hipBLASLt overlay or an env fix: `echo "[fix]
<id> $VAR"` first in the command column), so the A/B is never re-run to prove a fix landed.
**A slow arm** (a workaround several times slower per step / request) runs fewer steps, not the same
count: size it to the time the others take (its own `N` from the same rate), or drop it from the wave
and give it its own short run -- one held a merged A/B 7:46 after the other arms ended (2026-12-06-4). `NUMERIC_DOCTOR_GRADLOG` (`scripts/grad_trajectory.py`)
on fix arms **when the trainer already calls `after_backward`**; else (stock trainer, torchtitan
wrapper) skip, say so, wire it into a working copy only to re-run a fix arm that NaN'd. NaN under the
recommended fix, reproducer passing: not a failed fix -- capture it (`NAN_CAPTURE_*` plus the fix, in its
own sub-artifact `fix_nan/`, never over G1's capture); `capsule_info.py` `overflow expected` = a separate
upstream divergence, report so. Under a fix not recommended: report its count, don't capture (2026-12-06:
6:41 and two captures on an arm the report did not ship). Read `grad_trajectory.py <logs>` (which module
grows, from when) before offering more budget.

**4. Decide.** Ledger one line: `step8[<G>] iter <k>: <id> <kind> <result>; <path>`.

* **A candidate passes all checks** (reproducer and 3b) -> keep; continue while budget is left and
  a kind is missing (*Three kinds of fix*: no R, only a B, narrower scope plausible); a `partial`
  one does not count. Stop when each kind passed (R: or a `checked by equivalence` / `not validated
  here` one written), is shown impossible, or budget is spent.
* **Then build the `<FIX>` package with every kept candidate** -- one subdir per fix, one
  `validate.sh` (stock + every validated fix as arms):

  ```
  fix/
    README.md        # the summary table first (below), then per fix: the change, how to
                     # apply, validation (control n/N, patched 0/N with expected hits, load,
                     # value check, model A/B), cost, what it does not cover;
                     # root cause in one paragraph, link ROOT_CAUSE.md
    R1-<name>/       # the real fix: patch/diff against the named version, BUILD.md (how to
                     # build and apply), its validation level
    T1-<name>/       # a targeted workaround: the edited file / env / model diff, apply.sh
    B1-<name>/       # a broad workaround: the env setting
                     # (an overlay: overlay.json, the .diff, kernel_name.txt -- not the built overlay)
    scripts/         # the tool versions validate.sh needs (fix_overlay.py,
                     # fix_values.py, replay_nan_op.py and its imports)
    validate.sh      # one command: reproducer stock + one arm per validated fix
    iter-*.md  candidates.md
  ```

  `fix/README.md` opens with one row per fix, **recommended first** (validated real fix, else the
  narrowest validated workaround) and why:

  | id | kind | change | reaches | reproducer | model | cost | status |
  |---|---|---|---|---|---|---|---|
  | T1 | targeted workaround | `<the affected entries>` routed around the faulty path | `<n>` call shapes | stock `<n>/<N>` -> 0/`<N>`, values = fp64 | `<n>/<N>` -> 0/`<N>` | +0% step | validated |
  | R1 | real fix | `<file>`: ... (diff vs `<library>` `<commit>`) | the faulty code | -- | -- | -- | not validated here: please try (`BUILD.md`) |
  | B1 | broad workaround | `<component switch>` | every call of the component | `<n>/<N>` -> 0/`<N>` | `<n>/<N>` -> 0/`<N>` | +X% step | validated |

  **`validate.sh`: generate it, don't copy an earlier run's** (2026-11-20: a hard-coded capsule
  name, a co-tenant that did not apply): `python3 <REPO_ROOT>/scripts/make_fix_validate.py --fix
  <ARTIFACT_DIR>/fix --repro <ARTIFACT_DIR>/repro-<G> --cmd '<the arms>' --expect-hits <N> --arms <R1,T1,...>
  [--gpus all]` -- uses
  the reproducer's runtime lines, ships `fix/scripts/` (nd, the reproducer's tools,
  fix_overlay.py, fix_values.py, env_workaround_validate.sh, capsule_operands.py, inductor_ref.py,
  inductor_fix_values.py; others a `values.py` imports: `--tool <file>`). In `--cmd`, `$ND_REPO`
  = `fix/`, `$ND_ART` = the reproducer (sibling `../repro-<G>`, tarballs extracted side by side, or
  `REPRO=`). Docstring: a `--cmd` per fix kind.
  **`--expect-hits <N>`**: stock hits the arms' size implies (the reproducer's rate x runs per arm; a
  deterministic one: its runs) -- **>= 3, or it refuses**: one launch per arm ("1/1 -> 0/1") and one
  capsule shipped as validations (2026-12-06-4). Every arm runs that size, stock first (a control in
  the same run). `validate.sh` ends with `fix_verdict.py` on its own output: `VALIDATE_RESULT=PASS`
  (control >= 3 hits, every fix arm 0) / `FAIL` / `VOID` (control under 3, or no control arm) /
  `UNCHECKED` (a result line it does not know). A hand-written `values.py` prints one `ARM <name>
  hits=<n>/<N>` line per arm (`stock*` = a control) so it is read; only `PASS` validates.
  **`--arms`**: every validated fix arm by the name its result line prints (an env arm: its `VAR=VALUE`); an
  arm with no counted line fails the verdict -- an arm that printed nothing passed once (2026-12-07-3). Only
  validated candidates are arms: an untested one put in failed the shipped check (2026-12-07-4).
  **Work files never under `fix/`**: A/B waves, overlays built for a test, `fix_values` outputs and
  `__pycache__` go to `fix_work/` -- `fix/` holds only what ships, so packing it twice packs the same.

  Pack it like a reproducer:
  `python3 <REPO_ROOT>/scripts/make_repro_readme.py --repro <ARTIFACT_DIR>/fix --repack --ledger <LEDGER> --step 'step8[<G>]'`.
  **Then run it as shipped -- in the same submit as the model A/B** (3b): both jobs at once, or one
  job when the GPUs allow; never package after the model A/B and then validate again. **Pack first,
  then check what was packed**: pack as soon as `validate.sh` exists -- before the model A/B's results,
  with README's result cells `pending` -- and submit the check and the A/B together; fill the results in
  afterwards with a docs-only repack (below). Waiting for the A/B to write README put the check after it
  (2026-12-07: +7 min). A repack that changes more than docs is a different tarball from the one checked (2026-12-06-4, twice); any
  repack after the check re-runs it -- except a docs-only one (README.md, candidates.md, iter-*.md: the
  results filled in after the check): same payload when `tar -xzOf <new tgz> --exclude='*.md' | sha256sum`
  equals the `PAYLOAD <sha256>` line the verify job printed (the repack overwrites the checked tarball); ledger both sha256 and that line, no second verify job (2026-12-07: +1 job for a
  README). `bash -n validate.sh`; the job extracts both tarballs itself (on
  the GPU node, not the login node: 1.5-2 min of the agent's call for a 200-400 MB reproducer) and
  runs `validate.sh` in an empty env: `TARBALLS='<ART>/fix.tar.gz <ART>/repro-<G>.tar.gz'
  EXTRACT=<ARTIFACT_DIR>/verify-fix PACKAGE=<ARTIFACT_DIR>/verify-fix/fix SCRIPT=validate.sh nd submit
  --name verifyfix --gpus 8 --exclusive [--prefer-node <host>] --step 'step8[<G>]' -- package_run.sh`,
  then `nd wait verifyfix --max 240`, never a `sleep` loop (or `sbatch validate.sh` + `nd adopt`
  outside nd). Slurm log to the jobs dir, not `fix/` (a `slurm-*.out` once got into the tarball).
  Ledger `VALIDATE_RESULT=` with the `TARBALL <sha256>` line the job printed -- it must be the shipped
  tarball's. Reused `validate.sh` too (2026-11-14: a syntax error nobody ran).
* **Budget left** -> next iteration.
* **Budget spent** -> package whatever passed (plus a written, unvalidated real fix, labelled);
  nothing passed and no real fix: `<FIX>` = `NO_FIX`, `fix/README.md` still lists every candidate
  and why it failed.

## Exit

`$LG end step8[<G>]`; ledger `<FIX>` (tarball path + sha256, or `NO_FIX`) and one
`FIX=<id> <kind> <status>` line per fix shipped. Tell the user one line per fix (recommended
first), then step 9.
