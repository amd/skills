# Step 8: torch.compile / Inductor fixes (from `step8-fix.md`)

Read when the model runs under torch.compile or the fix is an Inductor override (`NAN_FIX_INDUCTOR_OVERRIDES`).

**Torch.compile arms: one inductor cache per arm, and read the generated code.**
Processes sharing a `TORCHINDUCTOR_CACHE_DIR` reuse each other's compiled kernels: a
stock run after a patched one in the same container read the patched kernel and
went 0/100 where the stock control is 100/100 (2026-11-11). Give every arm its
own cache dir (`nd run` gives every run its own; inside one `exec.sh` command that
runs several arms, set it per arm), and grep `TORCH_LOGS=output_code`
of one patched trial for the new call and the absence of the old -- the `[fix]`
marker alone shows the patch loaded, not that the kernel used it.

**Inductor override (a Triton op Inductor emits) on the reproducer**: `inductor_override` acts at
codegen, so it never reaches a capsule's recorded kernel. `scripts/inductor_fix_values.py <capsule>
--override '<method>:<old>=<new>'` (the `NAN_FIX_INDUCTOR_OVERRIDES` value the model A/B uses; that
variable is its default) recompiles the recorded kernel with every `<old>` in its source replaced, and runs
stock / the override / stock_again on the recorded operands, each against the kernel's fp64 twin:
`INDUCTOR_FIX_ARM arm=.. replaced=.. nonfinite_runs=..` per arm, `INDUCTOR_FIX_RESULT=OK`. An `<old>`
absent from the source is FAIL (the arm would be the stock kernel). A 5N kernel capsule:
`replay_inductor_kernel.py <pt> --override ...`, one run per arm. A model-level rewrite or a patched library on
`PYTHONPATH` is not a source edit of the kernel: check those on the model A/B, or replay the stock
source under the patched library in its own process.
