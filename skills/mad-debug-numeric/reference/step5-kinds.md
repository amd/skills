# Step 5: capsule kinds with their own reading (wrong-value, twin, rerun, Triton, Inductor)

Read with `step5-read.md` *Reading a 5b result*: these bullets extend its `[C1]` walk.

   * a **wrong-value capsule** (origin `wrong_value`: `NAN_CAPTURE_VERIFY_EVERY`, a finite
     signal) counts a run when the terminal op fails the capsule's value check again; for a
     fused op with a `math_refs.VALUE_CHECKS` entry that check is
     an fp32 recompute of what its consumer reads, so a reproducing loop with every ancestor
     `match` is `KERNEL_BUG` even where the walk prints no fp64 reference for the op; the
     check also owns the op's raw outputs (unused scratch slots are never scored);
   * a **twin capsule** (`verify` kind `twin`, `NAN_CAPTURE_TWIN_EVERY`): a run counts when the op disagrees
     with its second implementation (`twin_source`) beyond the capsule's threshold again; the walk's terminal
     line says `twin check`. Its strength is the twin's independence (`twin_kind`: `native` > `alt_kernel` >
     `fp64_twin`) -- say which in the report. A twin of an in-place op needs pre-call inputs the replay does not
     keep: there the replay judges finiteness only (re-check by hand with `twins.check(..., pre=...)`);
   * a **rerun capsule** (`verify` kind `rerun`, `NAN_CAPTURE_RERUN_EVERY`): each run executes the
     terminal op twice, the second time on identical copies of its operands, and counts when they
     differ; the walk's terminal line reads `rerun`, and a reproducing loop is `KERNEL_BUG` whatever
     the ancestors did -- different answers on identical operands are the kernel's own;
   * a **`triton.<kernel>.<variant>`** op is a Triton kernel launched from Python
     (`kernel[grid](...)`, never in the dispatcher; the capture watches them since
     2026-11-21, `NAN_CAPTURE_TRITON=0` turns it off): `capsule_info.py`'s `triton` line names
     the module and source file, the args line names each parameter. Every tensor of up to
     512 MiB is taken as written (Triton declares nothing), so its inputs read
     `inputs_finite=None`, and its out-buffers show on the `uninit` line beside any input read
     from garbage -- the line's `suspect:` (an integer operand) is the one to test first; no fp64 reference -- `KERNEL_BUG_UNVERIFIED` when it reproduces,
     and step 7 reads the kernel's source.
   * an **`inductor.<kernel>.s<hash>`** op is a torch.compile kernel (watched since 2026-11-21,
     `NAN_CAPTURE_INDUCTOR=0` turns it off): `capsule_info.py`'s `inductor` line names the kernel,
     its generated file and what it writes (`out_ptr*` / `in_out_ptr*`, exact); the ATen ops fused
     into it are in its name (`triton_poi_fused__softmax_mul_...`) and in the wrapper's `# Topologically
     Sorted Source Nodes` comment (`TORCH_LOGS=output_code`). Replay recompiles the recorded source (run it in the
     model's image). **Its fp64 reference is the kernel's own source promoted to fp64** (`inductor_ref.py`:
     every float type -> fp64, fp32-only `tl.*` ops -> their ocml fp64 equivalents, inputs upcast exactly, run on the GPU): the
     replay's `[2] fp64 GPU reference` (op mode) or the walk's terminal line, so the proposed verdict is
     `KERNEL_BUG` (finite) or `FP32_OVERFLOW?` (non-finite in fp64 too: a fused `x / std` of a constant row
     is 0/0) as for any op -- confirm it. Same algorithm in a wider type, not an independent
     implementation. No reference (`unavailable`: an `in_out_ptr` kernel, `tl.dot`, inline asm, another
     fp32-only `tl.*` call): `KERNEL_BUG_UNVERIFIED` -- run the source nodes eagerly and in fp64 on the
     capsule's inputs by hand (`capsule_operands.py`) before calling it a kernel bug (`step5n-compiled.md`
     *Kernel capsule*, the same reading).
