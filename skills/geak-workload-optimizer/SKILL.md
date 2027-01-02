---
name: geak-workload-optimizer
description: >-
  Optimize LLM serving on AMD Instinct GPUs with GEAK V5: reproduce the
  baseline, profile the service, tune serving policy and kernels together, and
  validate the gain on the original workload. Use for vLLM, SGLang, ATOM,
  InferenceX AgentX trace replay, throughput or P90 interactivity targets, or
  resuming a campaign. For a standalone kernel, use geak-kernel-optimizer.
  Excludes ordinary serving and benchmarks without optimization.
---

# GEAK Workload Optimizer

GEAK V5 runs a workload campaign as a dynamic loop. The agent stays the main
controller (Brain), sends each experiment to a module (Setup, Baseline, Profile,
UT, Roofline, Optimize, Apply back, Evaluate, Report) and replans from each report.

For a **plan only**, use the instructions below to write the brief and the
first plan. Mark unknown paths, GPU details and CI links as placeholders.
Skip checkout discovery, installation and execution.

## 1. Locate GEAK

Use `$GEAK_ROOT` if set, else the current checkout if it contains
`geakx/SKILL.md`, else `git clone https://github.com/AMD-AGI/GEAK.git` (branch
`main`). Set `GEAK_ROOT` to the absolute checkout path and record
`git -C "$GEAK_ROOT" rev-parse HEAD`.

GEAK V5 is Markdown skills plus Python helpers; there is no package to install.
GPU experiments use the ROCm and serving environment the workload already needs.
For unattended worker sessions, configure the agent CLI as described in
`$GEAK_ROOT/geakx/runners/CONTRACT.md` and keep credentials outside the checkout.

## 2. Run the campaign

Read `$GEAK_ROOT/geakx/SKILL.md` and follow `geakx/brain/SKILL.md` as the same
main agent for the whole campaign, in a run directory separate from the checkout.
These files are the source of truth; do not rely on module names or arguments
from memory.

Resolve from the request and record in `BRIEF.md`:

- the reference deployment to preserve (model, backend, image, launch flags and
  env, TP/EP) and the benchmark or CI job that measures it;
- the workload (AgentX trace replay, or ISL/OSL/concurrency) and the metrics to
  improve, such as P90 interactivity and output token throughput;
- permitted changes, GPUs and nodes, quality checks and the time budget.

Write a `PLAN.md` for each module call as `geakx/stages/CONTRACT.md` describes:
the question, the module and implementation path, inputs, output directory,
budget and the evidence that decides it. Keep `STATE.md` as the index of open
work, running handles and next inspection. To resume, read `STATE.md` and the
native receipts; do not rerun completed calls over an existing run.

For a configured sequential run instead of the dynamic loop:

```bash
python3 "$GEAK_ROOT/geakx/run.py" --config "$CFG" --dry-run
python3 "$GEAK_ROOT/geakx/run.py" --config "$CFG" all
```

## 3. Report

Only a matched serving comparison admits a replacement: Evaluate runs the
deployed baseline and the candidate on the same workload, metric definitions and
quality criteria. A kernel speedup or a completed call alone does not establish
a serving gain; if the comparison does not confirm the gain, the baseline stays.
Report the workload, GPUs and backend, baseline and final metrics with units,
the accepted changes and the evidence paths, and link the campaign's `REPORT.md`
and timeline. If there is no gain or validation is incomplete, say so plainly.
