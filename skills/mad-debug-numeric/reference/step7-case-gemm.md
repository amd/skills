# Step 7 case: Deterministic GEMM

Read from `step7-rootcause.md` track (a) when `<NAN_KIND>` = `deterministic` and the culprit is `mm`/`addmm`/`bmm`/`_grouped_mm`.

**Deterministic GEMM** (`mm`/`addmm`/`bmm`/`_grouped_mm` wrong or NaN on every run) --
`scripts/gemm_shape_probe.py` (plain GEMMs; no `_scaled_mm` / FP8 mode -- for those write the
same probes on `torch._scaled_mm` with the capsule's dtypes and scales), one cheap 1-GPU job per step, in this order
(2026-11-09 qwen3 MoE: root cause in 4 iterations, 18 min):

1. `capsule <capsule>`: the culprit call on its recorded operands -- which expert
   groups are wrong (grouped GEMM: per-group row counts from `offs`), repeatable?,
   and one change at a time: contiguous copies, fresh storage, **random data at the
   recorded scale**, the bad group alone, **the bad group as a plain `torch.mm`**.
   Wrong on random data = shape-dependent, not value-dependent; wrong as plain mm =
   the library's GEMM, not the grouped path.
2. `sweep --k K --n N --dtype ...` at the bad group's K/N: every M on fresh data. Bad M
   in **bands** = kernel selection or tiling; it prints each band's tile count for
   the kernel's `MT<m>x<n>` (from `kernel.*.txt`: m tiles the output columns, n the
   rows); pass it as `--tile` (required). Look for what the
   bad counts share, against this device's `DEVICE ... CUs=` line (the XCD count, the CU
   count, the kernel's `_SK<n>_` = stream-K): bands tied to the device's geometry fall
   elsewhere on another GPU.
3. The hipBLASLt problem and solution of the plain mm: `replay_nan_op.py <capsule>
   --bench` (a grouped capsule prints one plain-mm line per group size) or
   `HIPBLASLT_LOG_MASK=32 HIPBLASLT_LOG_FILE=...` on one call.
4. **Causal knobs**, each `sweep` in its own process (`env VAR=VALUE python3 ...`):
   `TENSILE_STREAMK_DYNAMIC_GRID=0`, `TENSILE_FIXED_WGMXCC=1`,
   `TENSILE_FIXED_WGMXCCCHUNK=<0, or a multiple of the XCDs>`,
   `TENSILE_STREAMK_MAX_CUS=<CUs/2>`, `TENSILE_STREAMK_DATA_PARALLEL=1` -- not the
   whole list: list them with `strings libhipblaslt.so.1 | grep -E '^TENSILE_'` in the
   image (`TENSILE_SOLUTION_INDEX` did not change the solution of a hipBLASLt-API
   call on gfx950 2026-11-27: confirm a pin took effect in the log before reading it).
   Bands that vanish under a knob and return without it, in the same job, are the
   causal evidence; re-check the knob on the capsule call (`capsule` mode under the
   env). **Then narrow it**: a knob that turns a whole mechanism off (the XCD remap,
   the dynamic grid) is the broad answer; the kernel's runtime arguments
   (`TENSILE_DB=0x8040` prints them per launch) show which value the library computed
   for a bad M and not for a good one, and forcing just that value -- bad on a clean
   M, good on a bad one -- is both the mechanism and the targeted workaround.
   **Then confirm the kernel-side consumer** before naming the source: which code in the
   dispatched code object reads that argument, and how -- disassemble it (`--list-mutations`
   / `python3 -m gpu_objects <library dir> --kernel <regex> --out <dir>`: a Tensile `.co` is an offload
   bundle, `llvm-objdump` alone rejects it, and the `KRANGE` line it prints is the disassembly command
   for that kernel) or trace it, and match it to the generator's routine for
   that kernel's version. A rule that predicts every bad value is the trigger, not yet the
   faulty code: the host may pack a value for one algorithm into a kernel built with another
   (a host / kernel contract mismatch), and the generator's current source need not be what
   the shipped kernel was built from (2026-12-01: a run named the generator's remap the
   kernel did not contain).
5. `sentinel --m <bad M> --k K --n N --tile <MT>`: every wrong element still holding the
   sentinel = **tiles never written** (the model then reads leftover memory: NaN,
   Inf, or finite garbage = the grad-norm spikes); none = computed wrong.
   `TILE_MISMATCH` = the unwritten elements do not fill whole `--tile` tiles: the tile
   is not the dispatched kernel's -- re-read the kernel name from step 3's log.

rocBLAS is not an independent second implementation for bf16/fp16 here:
`torch.backends.cuda.preferred_blas_library("cublas")` failed identically (the same
Tensile kernels). Use an fp64/fp32 reference, not another library.

**Low-precision operand (fp8 / fp4), value-dependent** -- list which operand codes make the output
non-finite: one job sweeping every code of the format (256 for fp8) into one element of an otherwise
clean operand. Then read the failing set against the formats' tables before blaming a kernel: a set
that is exactly **another format's Inf/NaN encodings** (e4m3fn codes that are e5m2's specials, or the
reverse) means the operand was decoded in the other format -- a type or operand-order swap between the
caller and the kernel. The fault is then where the operand types are set (the framework's dispatch, a
tuning wrapper's argument order), and the causal test is that code with the types put back; every
kernel the dispatch can pick fails the same way, so pinning solutions only moves the blame.
