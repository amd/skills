# Step 5: read the grouping and the replays (always read)

Running 5a/5b by hand (extra groups, a failed capture-to-reproducer job): `step5-run.md`. Read also,
when it applies: `step5-replay-env.md` (an `env:` banner not `matches capture`),
`step5-replay-guardrail.md` (deterministic case), `contention-replay.md` (a single-process replay
outside 5b), `step5-collective.md` (G1 is **`COLLECTIVE`**: no `summary.txt`, concurrency or
5a-load), `step5-kinds.md` (the walk's terminal op is a **wrong-value**, **twin** or **rerun**
capsule, or a `triton.` / `inductor.` op).

**After the capture-to-reproducer job** 5a and G1's 5b have run: show the user the grouping
(`groups.txt`; `groups_priority.txt` = launch order, `FALSE_POSITIVE?` = allocator/view op, not
replayed; a Triton / Inductor kernel's group is keyed on source hash and operand shapes, not stack:
one group per kernel across trials), read G1's `summary.txt` as below, do 5a-load. Then by
`<GROUPS_TO_REPLAY>` (step 1):

* **`largest`** (default): only G1 (the replayable group with the most capsules). Don't run
  `next_groups.sh`; ledger the others `not replayed (GROUPS_TO_REPLAY=largest)` with op and count.
* **`all`**: **run the lines of `<ARTIFACT_DIR>/next_groups.sh`** the step-1 budget allows, one node
  each (package -> 5b -> kernel id -> README/tar per job; ledger each with `$LG job step5b[G<i>]`).

A group needing `step5-pressure.md` (G1 under `largest`, any group under `all`) escalates the same way. `step5-run.md` only for a group outside
the job or a failed job.

## Empty `<CAPSULE_DIR>` (`CAPTURE_TO_REPRO_RESULT=NO_CAPSULE`): diagnose, do not go to 5b

`step5-empty.md` -- also on `NO_REPLAYABLE_GROUP` and a `KERNEL_CAPSULE=` in the result line.

## 5a-load: `<CONTENTION>` (measures nothing; ledger only)

Processes per GPU, their sources, env amplifiers: the yardstick for 5b's `<CAPSULE_CONCURRENCY>`
(starts at capture + 1) and the step-7 recipe sweep's `--contend <C-1>`. Read both places the knob
lives:

* **in the model** (`--workers 6` -> `mp.Process`): same PID namespace, `gpu_procs` counts it;
* **in the launcher** (2 single-process containers per GPU): invisible to the capsule
  (`gpu_procs=1`) unless Declare-contention set `containers_per_gpu`; else only the launcher's
  arithmetic and `held by others:` show it.

0. Don't re-read launcher or source: step 1's ledger has the containers per GPU, and
   `find_capture_points.py` printed the `FANOUT` / `DIST` / `LAUNCH` hits (validated-spec path: run
   it now on the model source, or use the `contention:` banner if it settles it). The banner is in
   the README and every replay copy's log: `grep -m2 -A1 '^contention:' <attempt dir>/g0_k0.*.log`;
   the job's attempt dir is `verify-<G>/repro-<G>/out/` (op-only:
   `verify-<G>-op/repro-<G>-op/out/` and `verify-<G>-chain/repro-<G>/out/`).
1. Capsule first: the `contention:` banner; `captured under:` is the command line (inside
   `mp.spawn`, the **parent's**; the stub prints as `worker argv:`). `not recorded` = old capsule: 2.
2. `<FULL_MODEL_RUN_SCRIPT>` and model source, for: `mp.Process`/`Pool`/`spawn`/`--workers N`; more
   containers than GPUs; `torchrun --nproc-per-node`, `--ntasks-per-node`; `DataLoader(num_workers=)`;
   `hogger.py` or a co-scheduled job; extra `torch.cuda.Stream`s, graph capture; `HSA_DISABLE_CACHE`,
   `TORCH_ROCM_FA_PREFER_CK`, `GPU_MAX_HW_QUEUES`; `OMP_NUM_THREADS` vs cores.
3. Ledger `<CONTENTION>`.

**The banner.** `_gpu_procs()` counts `/dev/kfd` holders in `/proc` -- per PID namespace, blind to
sibling containers; `containers_per_gpu` multiplies it.

| banner | reading |
|---|---|
| `gpu_procs` > 1 | in-process fan-out (or ranks sharing a GPU); `--contend-auto` correct. torchrun, one rank per GPU, counts 1 (before 2026-11-11 every local rank: start 5b at `CAPSULE_CONCURRENCY=2`) |
| `gpu_procs` = 1, `held by others:` ~1 GB | solo (~1 GB = own HIP context) |
| `gpu_procs` = 1, `held by others:` 4-8 GB | usually solo: own GEMM library code objects/workspaces (`(...)` note, no `!!`) |
| `gpu_procs` = 1, `held by others:` > 8 GB | **uncounted co-tenant** (`!!` line); `--contend-auto` refuses -- use `--contend N` or `--contend-with` |
| `containers_per_gpu` present | declared; `--contend-auto` correct |

A `0/N` from `--contend-auto` on an under-counted capsule (older builds: a rate after
`-> 0 co-tenant(s)`) is invalid, not negative.

## Reading a 5b result

Read **`summary.txt`** per attempt dir (`capsule_replay_summary.sh`: per-copy
`NAN`/`CLEAN`/`OOM`/`ERROR` with `n/N`, one `[C1]` table, `env:` banners, totals, the loop's
`first op to go non-finite (all copies)` tally, a `proposed verdict` line), not copy logs; the kernel
is in `kernel.<job>.<host>.txt` beside the attempts. The proposed verdict applies the table below
mechanically -- **confirm it**, don't re-derive it. In order:

1. **Banners:** every copy `matches capture`, plus `captured build:` (else `step5-replay-env.md`) --
   a wrong environment gives a clean `0/N`. With `--synthesize`, an `operands:` banner reading
   `SYNTHETIC-INCONSISTENT` (derived operands, e.g. an attention backward's `out`/`softmax_lse`,
   drawn independently of q/k/v overflow in a correct kernel too) makes a NaN no verdict and no fix
   validator: re-check on consistent operands (`scripts/attn_consistent_check.py <capsule>` for a
   varlen backward), say so in the README.
2. **`[C1]` walk** -- what the op was handed:
   * capture inputs not finite (`inputs_finite=False`, a dirty **input**) -> `PROPAGATED`: bug
     upstream; report op and operand. A dirty **written** operand (`dq`/`dk`/`dv`, `out=`:
     `inputs_finite=None`) is not one (`empty_like` memory is routinely NaN); the repair test
     (`--written-operands`, `step5-replay-guardrail.md`) settles whether it matters;
   * `terminal fp64 ref on replay operands: finite` with the terminal op non-finite -> `KERNEL_BUG`,
     whatever the ancestors did: on exactly those operands no correct kernel returns non-finite;
   * a GEMM row `NO` / `WRONG VALUE` with every ancestor `match`, trailing views after it
     (`transpose`) -> it IS the terminal: `KERNEL_BUG` (deterministic on these operands); its own
     `DIVERGED` is the op failing (tools older than 2026-11-09 proposed `KERNEL_BUG_UNVERIFIED
     (ancestor DIVERGED: <the same op>)` here);
   * terminal `fp64 ref` `NON-FINITE` (column or replay operands) -> `FP32_OVERFLOW?`, not a kernel
     bug; the reason beside it: `exceeds <dtype> max` = overflow; `true result non-finite in fp64` =
     undefined arithmetic (`0*inf`, `0/0`; the capture's `math` origin) -- report it as that.
     `unavailable` / `-` is **no reference**, never an overflow;
   * an ancestor `DIVERGED` -> finite-but-wrong operands possible, a flag (allocator rows --
     `empty*`, `new_empty*` -- are never compared: uninitialised);
   * walk itself non-finite, no `DIVERGED`, no terminal line -> deterministic:
     `step5-replay-guardrail.md`.
   * an operand marked `uninit` kept its bytes (<= 1 MiB, `NAN_CAPTURE_UNINIT_KEEP_BYTES`):
     allocator memory nobody wrote before the op (declared-written but left bit for bit counts as
     unwritten), restored before the terminal op every run
     (`kept uninitialised operand(s) restored`). If the op READS it (a count, an index) it may be the trigger: `step5n-native.md`
     *Leftover memory?* tests it.
   * a capture log line `not captured: <op>'s <arg> holds the non-finite values it held before the call`:
     the op declared a write it did not do (its out-buffer kept earlier garbage) -- not its NaN; the
     op that later writes the buffer is judged.
3. **Loop:** total `n/N` at the attempt's concurrency; tally of first non-finite op.

| verdict (ledger with `n/N`, concurrency, iters) | when |
|---|---|
| `KERNEL_BUG` | loop reproduced, and the terminal fp64 ref on the replay operands is finite -- or terminal `fp64 ref` finite with no ancestor `DIVERGED` |
| `KERNEL_BUG_UNVERIFIED` | loop reproduced, but the terminal op has no reference (`unavailable` / `-`: a block-scaled `_scaled_mm`, a multi-op kernel without a math reference, an unmodelled variant) or an ancestor `DIVERGED` |
| `PROPAGATED` / `FP32_OVERFLOW?` | from `[C1]`, reproduced or not (`FP32_OVERFLOW?` includes undefined arithmetic) |
| `NOT_REPRODUCED` | the completed attempt clean -- a bound (~1 in concurrency x GPUs x iters), not proof; a neighbour's kernel mix may be the trigger; say if the model reproduced. Model reproduces reliably: `step5-pressure.md` before reporting this |
| `NOT_SET_UP` | the futility stop: 0 in `CAPSULE_FUTILITY` x the capsule's op call index runs, or in `CAPSULE_FUTILITY_MIN` minutes (the model needed far fewer). **Not a negative**: the replay lacks the model's trigger, or a rare race (~1e-6 per launch) needs more than the default budget (100 x op index): re-run the group with `CAPSULE_FUTILITY=0 CAPSULE_FUTILITY_MIN=0` first, then `step5-pressure.md` (kernel match, then co-tenants) |

`KERNEL_BUG` is about the op's **call**, not yet the kernel's code: the framework's dispatch into the
library and the kernel it runs; a caller passing wrong types, layouts or arguments to a correct
kernel reads the same (2026-12-05: a blind run read it as "the kernel's code"). Keep the verdict;
step 7 names the component (`root_cause.component`).

* **Step 4 implicated `HipBlasLt`** (`hipBLASLt problem:` in the capsule, or the trigger notes):
  optional, not required before step 6. Re-run the reproducing group with
  `CAPSULE_CONCURRENCY=<C> CAPSULE_EXTRA_ARGS=--no-hipblaslt` and `CAPSULE_KERNEL_ID=1` (default; names what the rocBLAS
  path dispatched). Zero without it confirms only if the run with it expected several hits. **Still reproduces** without it:
  not hipBLASLt-only -- read the kernel file -- the same Tensile kernel (rocBLAS shares Tensile for many
  GEMMs; `TORCH_BLAS_PREFER_HIPBLASLT=0` may not reroute an fp32 TF32 `mm`) = inconclusive; a
  different kernel also NaN-ing = the trigger is the shape/load, not one library.
* **`DIVERGED` = not reproducible, not proven wrong**: the op may be downstream, not a bystander;
  the loop's first-non-finite tally localises; separating them needs an independent implementation
  (SDPA: `TORCH_ROCM_FA_PREFER_CK=0`). `MUTATED AFTER PRODUCTION` rows: the stored value may not be
  what the consumer read. **A small `DIVERGED` can be the node, not the op**: the walk compares
  against values recorded on the CAPTURE node, and a GEMM may dispatch another solution elsewhere
  (2026-11-20: `aten.mm` DIVERGED 0.0156 on one node, `match` on the capture node, bit-identical in every run of
  `--chain-repeat-check`; `CHAIN_CULPRIT` named it, the sweep tried it first). Before an ancestor
  `DIVERGED` changes the culprit or sweep order: an op that repeats bit for bit and is not the
  repeat-check's "first op to CHANGE" is a node difference -- name the repeat-check's op instead
  (`--mutate-chain-ops` / the culprit seed).
* **Deterministic probe** (`LADDER_RESULT=REPRODUCED at concurrency 1 -- deterministic: N/N solo
  runs`, attempt dir `c1det.*`): the ladder first ran ONE copy on GPU 0
  (`CAPSULE_DETERMINISTIC_PROBE`, 100 runs), every run non-finite: deterministic, no co-tenant
  needed; the ladder stops there (~1 min vs ~5 for 32 copies of a large capsule). Read the walk as usual
  (`step5-replay-guardrail.md` for the deterministic walk). A probe hitting only some runs is not deterministic: the ladder goes
  on from capture + 1.
* **Stopped early** (`=== stopped early` in `summary.txt`, the default): rate = non-finite / runs
  done, from >= `CAPSULE_STOP_HITS` (10) hits; the stop is polled, so a fast fault overshoots (49 at
  the stop, 62 in the totals, 2026-11-11): quote the totals line, roughly +-30%, slightly high --
  enough to size step 7. Tighter (e.g. the `--no-hipblaslt` comparison): `CAPSULE_STOP_HITS` higher,
  or 0. `STOPPED` copies had no hit when the target was reached -- not clean.
* Report each group as it lands, with its node (rates compare across hosts only as
  presence/absence). A reproducing group goes to step 6 at once.
* **G1 did not reproduce** (`NOT_REPRODUCED` / `NOT_SET_UP` after `step5-pressure.md`, or
  `PROPAGATED`): **step 5N** (`step5n-native.md`), then 7 -- under `all` too, without waiting for the
  other groups (a `COLLECTIVE` G1: `step5-collective.md`). `FP32_OVERFLOW?` is a finding, not a
  trigger.
