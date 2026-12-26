---
name: geak-kernel-optimizer
description: >-
  Optimize a standalone AMD GPU kernel or fused operator with GEAK V5 against
  its own correctness and timing tests, and verify the speedup. Use for runnable
  kernel tasks in HIP, Triton, FlyDSL or CK, including frozen GEAK kernel tasks.
  For whole-model inference optimization, use geak-workload-optimizer.
---

# GEAK Kernel Optimizer

GEAK V5 optimizes a kernel against its native tests: the task's own gates own
correctness and timing, and a candidate counts only after they pass.

For a **plan only**, use the instructions below. Mark unknown paths, GPU details
and test commands as placeholders. Skip checkout discovery, installation and
execution.

## 1. Locate GEAK

Use `$GEAK_ROOT` if set, else the current checkout if it contains
`geakx/SKILL.md`, else `git clone https://github.com/AMD-AGI/GEAK.git` (branch
`main`). Set `GEAK_ROOT` to the absolute checkout path and record
`git -C "$GEAK_ROOT" rev-parse HEAD`. There is no package to install; run in
the Python and ROCm environment the kernel already uses.

## 2. Choose the route

Read the file named for the route; it is the source of truth.

- **Runnable kernel with its own tests.** The kernel has a correctness test and
  a benchmark or timing command on the target GPU. Call Dynamic Kernel Loop
  directly: follow `$GEAK_ROOT/geakx/stages/optimize/kernel-dynamic-loop/SKILL.md`
  in this session. Supply the editable source, the native test and timing
  commands, the metric, GPUs, budget, stopping rule and a handoff directory.
- **Frozen GEAK task.** A task directory with `unittest.py`, `meta.json`,
  `cases.py` and editable `kernel_src/`. Read
  `$GEAK_ROOT/geakx/stages/optimize/README.md` (Kernel calls) and dispatch it
  through `geakx/engine/campaign/scheduler.py` with the default `oob` method,
  or `kernel-dynamic-loop` when requested. Edit only the declared sources in
  `kernel_src/`; never the harness, cases or oracle.
- **Kernel inside a serving deployment, with no task yet.** Qualify a task first
  with the UT module (`$GEAK_ROOT/geakx/stages/ut/README.md`), then optimize it
  as above. To judge the serving effect, use geak-workload-optimizer.

Work on a separate copy; modify the user's original source only when asked.
Run a frozen task with `python3 "$GEAK_ROOT/geakx/engine/campaign/run_task_entry.py" <task>`,
not `python3 unittest.py`, whose name shadows the standard library.

## 3. Verify and report

Measure the original and the candidate on the same cases with the native
timing command. For a frozen task, run the selected source twice, each in a
fresh process; the lower speedup of the two is the verified value. Report the
source identity and diff, the native test result, baseline and candidate times
per case, the verified speedup and the evidence paths. A kernel speedup is not
a serving gain. If correctness fails, there is no gain, or verification is
incomplete, say so plainly and keep the original.
