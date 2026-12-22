# Step 8: binary kernel / library-overlay fixes (from `step8-fix.md`)

Read when the fix is a patched code object: a CLEAN mutation row, a hipBLASLt library overlay, an aiter / CK kept `.co`. Item 3 of `step8-fix.md` (control, power, values, cost) still applies.

* **Library-overlay fixes: `--restore-env` silently removes the fix.** The capsule's
  env namespace covers `HIPBLAS*` and `TENSILE_*`, so `restore_env_dict()` UNSETS a
  `HIPBLASLT_TENSILE_LIBPATH` the capture did not have -- the node ladder with the
  overlay in `EXTRA_ENV`, or any `replay_nan_op.py --restore-env` under it, then
  runs the stock kernel and "the fix still NaNs". The replay now holds both overlay
  variables back (the `env:` banner lists them as `held back`, and a `libpath:` line
  names the overlay hipBLASLt was given) -- **check that line in every patched run**;
  no line or `stock` = the fix was not in the process.
* **Binary kernel fix (a CLEAN mutation row)** -- the tools, in one job:
  1. `scripts/fix_overlay.py --out <ARTIFACT_DIR>/fix-overlay-build
     --kernel-file <kernel.*.txt> --selector <sel> --payload <payload> [--addr ...]
     --expect-sites <n>`: the same selector/payload registries as the sweep (so the
     fix has the CLEAN row's bytes), built on Lustre (not node-local `/tmp`), and
     read back -- `READBACK=OK` only if exactly the selected sites changed. CPU-only:
     it runs in the image on the login node in ~1 min where the login node has the runtime
     (an apptainer site); else (docker site, no docker on login) a one-minute `exec.sh --gpus 0` job. **Build it outside `fix/`**:
     the overlay is the whole library dir (~400 MB, thousands of symlinks into the
     image) and `--repack` would tar it; ship `overlay.json`, `kernel.diff` (it writes
     it from the read-back: `DIFF=`), `kernel_name.txt` and the rebuild command in
     `fix/patch/` instead.
  2. `scripts/fix_values.py <capsule> --overlay <OVERLAY> [--synthesize] --json
     fix/values.json`: stock vs patched in fresh processes, solo -- fp64 error, bitwise
     equality with stock (a wait/barrier-only fix should be bit-identical), cost per
     launch, and the libpath the patched child saw. `VALUES=OK`. **`--synthesize` for
     a shapes-only capsule** (the capture default; without it the tool refuses one).
     The cost comparison is one solo run each, stock first -- report it as "no
     regression seen", not as a speed-up.
  **aiter / CK** (`fix_overlay.py` and `fix_values.py` are hipBLASLt-only): the fix
  is the step-7 sweep's `--mutate-keep-fix` copy, `fix_work/kept/<row>/env.sh` (no copy:
  re-run that row's sweep with `--mutate-keep-fix`). Read-back = the row's `.diff`.
  **aiter, the package**: copy the row's `patched/` into `fix/patch/<name>/` -- a short name, no
  `@` (sweep rows are `vmcnt0_each@0x..@<call>`; e.g. `F1-vmcnt18`) -- and the arms are
  `[ROUNDS=<n>] scripts/aiter_fix_validate.sh <capsule> <rel .co path> <NAME>=<patched .co> ... -- <5b load
  flags>` (stock + one GPU per fix, each fix served by `aiter_overlay.sh` from the image's own
  aiter, its load checked from aiter's log; `FIX_VALIDATE=PASS|FAIL`) -- also as
  `make_fix_validate.py --cmd` (its docstring). A race that decides per process whether it hits at all (stock
  579/1000 and 0/1000 on one node side by side): `ROUNDS=` several fresh processes per arm, hits summed --
  else a clean fix arm proves nothing. A fix not proposed by a mutator (a hand edit of
  the kept `.co`) goes the same way; `fix.changes` spells it `<instruction edit>@<addr>`.
  Values: the 5b chain command, **solo**, stock with `--chain-save-outputs
  fix_work/stock.pt`, then under the fix (`source env.sh` in the same CMD) with
  `--chain-compare-outputs fix_work/stock.pt` -- `[values] IDENTICAL` is the pass for a
  wait/barrier-only fix (a value-checked op is compared on what its consumer reads).
  **A non-deterministic fault can make the saved stock run itself a bad one** (a fault that hits a solo run often enough), and a correct fix then reads `DIFFER`: save stock with
  `--chain-iters 1` and keep it only if that run's walk and value check came back clean (no
  `WRONG VALUE`, finite) -- else save again; a `DIFFER` under the fix is a finding only against
  such a run.
  Then the same with `--contend <C-1>
  --chain-repeat-check`: under the fix every op should repeat (co-tenants inherit
  the env, so all processes are patched -- the strong case, beside item 3's
  conservative one). **Loaded** = the shim log (`NUMERIC_DOCTOR_HSA_LOG`) has a
  `PATCHED` line (same-size splice) **or `REPLACED`** (a grown kernel, e.g. any
  `sbarrier_*`); for aiter, the `[aiter] hipModuleLoad: <overlay path>` line (0.1.26+:
  `[aiter] LoadKernel: <sym> hsaco: <overlay path>`).
  Neither = the run used the stock kernel: void, not a pass.
  3. The NaN rate under load: the step-7 sweep command (same mapping), its
     `--mutate-only` the fix's mutator and a fresh `--mutate-report` under `fix_work/` --
     its baseline is the control, its row the patched rate, at the sweep's load. The
     co-tenants there run the **stock** kernel (only the measured process is
     patched): the conservative case; say so. Size `--chain-iters` for >= 3 expected
     hits (aim ~30+).

**Single-process trainers** (`step8-fix.md`): an aiter `.co` fix in a spec line sources the kept row's relocatable `env.sh` in the command
column, with the load log on so each trial proves which kernel it ran:

```
2|fix|AITER_LOG_LEVEL=INFO|source $ND_ART/fix_work/kept/<row>/env.sh && python3 $ND_REPO/<model command>
6|ctl|AITER_LOG_LEVEL=INFO|python3 $ND_REPO/<model command>
```

then `grep -l 'LoadKernel.*fix_work/kept/<row>/overlay' <WAVE_DIR>/*.fix.*.log` (0.1.26+; older
aiter: `hipModuleLoad: <overlay>`) must list every fix trial -- one without it ran stock. A hipBLASLt overlay
arm (`LIBPATH=` from `fix_overlay.py`) has no load log: put the path in the env column and echo it first,
`2|R1|HIPBLASLT_TENSILE_LIBPATH=<LIBPATH> TENSILE_LIBPATH=<LIBPATH>|echo "[fix] R1 $HIPBLASLT_TENSILE_LIBPATH" && python3 ...`,
then `grep -L '^\[fix\] R1 /' <WAVE_DIR>/*.R1.*.log` must list none (the overlay itself was proven
loaded on the reproducer: `READBACK=OK` and its CLEAN arm). Without it a run re-ran its whole model A/B
to show the overlay was used (2026-12-06).
