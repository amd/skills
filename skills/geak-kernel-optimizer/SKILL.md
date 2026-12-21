---
name: geak-kernel-optimizer
description: >-
  Optimize or author standalone AMD GPU kernels and fused operators with GEAK
  kernel_workflow, including latency tuning and backend bakeoffs. Use for
  runnable kernel tasks and HIP/Triton/FlyDSL/CK comparisons. For whole-model
  inference optimization, use geak-workload-optimizer.
---

# GEAK Kernel Optimizer

GEAK's `kernel_workflow` runs the multi-agent optimization loop, measures
latency, and validates the result.

For a **plan only**, use the launch and reporting instructions below. Describe
the preflight checks and mark unknown paths or GPU details as placeholders.
Skip checkout discovery, installation, and execution.

## 1. Locate GEAK

Use `$GEAK_ROOT` if set, else the current checkout if it contains
`kernel_workflow/kernel_workflow.js`, else
`git clone https://github.com/AMD-AGI/GEAK.git`. Set `GEAK_ROOT` to the
absolute checkout path. Install once with
`pip install "$GEAK_ROOT"` in the Python that runs the kernel. Record
`git -C "$GEAK_ROOT" rev-parse HEAD`.

Read `$GEAK_ROOT/kernel_workflow/README.md` — **Invocation** for the argument
list, and the mode sections (author, bake-off, multi-GPU, workload alignment)
only when relevant. The README is the source of truth; do not rely on argument
names from memory.

## 2. Preflight (stop on failure)

- Task directory exists and its correctness and benchmark commands run on the
  target GPU.
- `rocm-smi` (or `amd-smi`) shows the GPUs you will pass in `gpu_ids`.
- `python -c "import geak"` works in that environment.

For the default launcher, check Node.js and an authenticated agent CLI on
the execution host. See `interface/runtime/SETUP.md` and
`interface/runtime/engine/registry.json` for backend configuration. If
Codex uses its own `config.toml` for provider settings, export
`GEAK_CODEX_AUTOCONFIG=0` to use that configuration.
Setup-only requests stop here.

## 3. Launch

Adapt this `args` object to the request. Replace the example paths with
absolute paths on the execution host.

```json
{
  "kernel_path": "/work/tasks/rmsnorm",
  "workflow_dir": "/work/GEAK/kernel_workflow",
  "mode": "optimize",
  "budget": 6,
  "gpu_ids": "0"
}
```

- `workflow_dir` must contain `kernel_workflow.js`. Never call the internal
  worker `kernel_lane.js` directly.
- Use `mode: "author"` with `target_language` to write a new implementation.
- `budget` counts optimization directions across rounds, per lane in bakeoff.
- Add `apply_to_original: "true"` only when the user asks to modify the source.
- `mode: "bakeoff"` takes the extra languages to race in `backends` (for
  example `["triton", "flydsl"]`; empty auto-discovers). It freezes one oracle
  (the original kernel and its tests), always keeps the original as a
  competitor, and ranks every candidate against that same frozen baseline. A
  candidate wins only if it passes correctness and beats the baseline;
  otherwise the original is kept.

**Default — GEAK runtime.** Create a fresh run directory and set `RUN_DIR`
to its absolute path. Save just the object above in `$RUN_DIR/args.json`,
without a surrounding `args` key. GEAK starts a separate CLI process
for each `agent()` call. Match `--agent` to the configured backend (the
registry ships `codex` and `claude`).

```bash
node "$GEAK_ROOT/interface/runtime/engine/run_workflow.mjs" \
  "$GEAK_ROOT/kernel_workflow/kernel_workflow.js" \
  --agent codex --args-file "$RUN_DIR/args.json" \
  --result-file "$RUN_DIR/result.json"
```

**Native Workflow tool.** If the host provides `Workflow`, you can call
`Workflow({scriptPath: "/work/GEAK/kernel_workflow/kernel_workflow.js", args})`
with the actual absolute script path and the same object as `args`.
For background runs, check the host's wait limit (see `$GEAK_ROOT/README.md`).

Choose one launcher. Both supply `agent()` and `phase()`. Never run
`node kernel_workflow.js` directly. Keep the process or session alive
until the workflow returns. Check for a live run before relaunching.

## 4. Report

Read `eval_dir` from `result.json` or the native return. Report only what
`director_validation.json` confirms: correctness, per-case baseline and final
latency, speedup, and budget used. Link `tech_lead_report.md`,
`final_patch.diff`, and `optimized/`. If there is no winner, no gain, or
validation is incomplete, say so plainly. Do not quote engineer-level claims
as the result.
