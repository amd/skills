---
name: geak-kernel-optimizer
description: >-
  Optimize or author standalone AMD GPU kernels and fused operators with GEAK
  kernel_workflow, including latency tuning and backend bakeoffs. Use for
  runnable kernel tasks and HIP/Triton/FlyDSL/CK comparisons. For whole-model
  inference optimization, use geak-workload-optimizer.
---

# GEAK Kernel Optimizer

Run GEAK's `kernel_workflow` with Claude Code's `Workflow` tool. The workflow
owns the optimization loop, measurement, and validation; this skill only gets
it launched correctly. Invoking this skill is the user's opt-in to a
multi-agent Workflow run.

## 1. Locate GEAK

Use `$GEAK_ROOT` if set, else the current checkout if it contains
`kernel_workflow/kernel_workflow.js`, else
`git clone https://github.com/AMD-AGI/GEAK.git`. Install once with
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

Setup-only requests stop here.

## 3. Launch

```javascript
Workflow({
  scriptPath: "<GEAK_ROOT>/kernel_workflow/kernel_workflow.js",
  args: {
    kernel_path: "/abs/path/to/task",
    workflow_dir: "<GEAK_ROOT>/kernel_workflow",
    mode: "optimize",   // or "author" (+ target_language) / "bakeoff"
    budget: 6,
    gpu_ids: "0"
  }
})
```

- `args` must be a JSON object, not a string. Use absolute paths.
  `workflow_dir` is required and must be the folder holding `scriptPath`.
- Add `apply_to_original: "true"` only when the user asks to modify the source.
- `mode: "bakeoff"` takes the extra languages to race in `backends` (for
  example `["triton", "flydsl"]`; empty auto-discovers). It freezes one oracle
  (the original kernel and its tests), always keeps the original as a
  competitor, and ranks every candidate against
  that same frozen baseline. A candidate wins only if it passes correctness and
  beats the baseline; otherwise the original is kept.
- Keep the Claude Code session open until the workflow returns. Under
  `claude -p`, set `CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS=0` first: otherwise
  print mode kills the background workflow after 600 s and still exits 0.
- Do not run the script with `node` or call `kernel_lane.js` directly.
- Before relaunching, check whether a previous run is still alive.

## 4. Report

Read the run directory the workflow returns (`eval_dir`). Report only what
`director_validation.json` confirms: correctness, per-case baseline and final
latency, speedup, and budget used. Link `tech_lead_report.md`,
`final_patch.diff`, and `optimized/`. If there is no winner, no gain, or
validation is incomplete, say so plainly. Do not quote engineer-level claims
as the result.
