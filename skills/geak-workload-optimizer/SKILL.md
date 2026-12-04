---
name: geak-workload-optimizer
description: >-
  Optimize whole-model inference on AMD GPUs with GEAK e2e_workflow: profiling,
  configuration tuning, kernel optimization, and measured end-to-end validation.
  Use for vLLM, SGLang, ATOM, AgentX trace replay, or resuming an optimization run.
  For standalone kernels, use geak-kernel-optimizer. Excludes ordinary serving
  and benchmarks without optimization.
---

# GEAK Workload Optimizer

Run GEAK's `e2e_workflow` with Claude Code's `Workflow` tool. The workflow
handles baseline, profiling, ConfigSweep, tuning, kernel optimization (it calls
`kernel_workflow` internally), and final A/B validation. This skill only gets it
launched correctly. Invoking this skill is the user's opt-in to a multi-agent
Workflow run.

## 1. Locate GEAK

Use `$GEAK_ROOT` if set, else the current checkout if it contains
`e2e_workflow/e2e_workflow.js`, else
`git clone https://github.com/AMD-AGI/GEAK.git`. Install once with
`pip install "$GEAK_ROOT"` in the serving environment. Record
`git -C "$GEAK_ROOT" rev-parse HEAD`.

Read `$GEAK_ROOT/e2e_workflow/README.md` — **Invocation** for the argument
list, plus **Standalone AgentX** for trace-replay workloads and **Modes** for
fast or deep runs. The README is the source of truth; do not rely on argument
names from memory.

## 2. Preflight (stop on failure)

- `rocm-smi` (or `amd-smi`) shows the GPUs you will pass in `gpu_ids`, and no
  other server is holding them.
- Model weights and the serving stack (`sglang`/`vllm`/`atom`) are available in
  the environment the run will use.
- Output storage has room for profiles and server logs.

Resolve the model, backend, GPU IDs, TP/EP, workload (ISL/OSL/concurrency, or
AgentX replay), and time budget. Keep the user's precision and launch
flags/env as the baseline. Setup-only requests stop here.

## 3. Launch

```javascript
Workflow({
  scriptPath: "<GEAK_ROOT>/e2e_workflow/e2e_workflow.js",
  args: {
    model_path: "/abs/path/to/model",
    workflow_dir: "<GEAK_ROOT>/e2e_workflow",
    expected_gfx: "gfx950",       // from rocminfo
    expected_target: "unknown",   // see README
    backend: "sglang",            // sglang | vllm | atom
    gpu_ids: "0",
    isl: 1024, osl: 1024, conc: 64
  }
})
```

- `args` must be a JSON object, not a string. Use absolute paths.
  `workflow_dir`, `expected_gfx`, and `expected_target` are required; without
  them, the direct entry exits immediately.
- For AgentX, replace `isl`/`osl` with `workload_kind: "agentx_trace_replay"`
  as the README shows. Do not swap in a synthetic benchmark.
- Keep the Claude Code session open until the workflow returns. Under
  `claude -p`, set `CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS=0` first: otherwise
  print mode kills the background workflow after 600 s and still exits 0.
  For a scripted run driven from Python, use
  `python "$GEAK_ROOT/interface/run_e2e.py" handoff.json result.json` (see
  `interface/run_e2e.md`). Note that `run_e2e.py` turns off ConfigSweep.
- To continue a run, relaunch with the same required args plus
  `state` set to the `state` field of the previous return value and `phases`
  set to the phases still to run (for example `"final"`). See the
  `args.phases` comment in `e2e_workflow.js`. Do not rerun `setup` over an existing run, and check
  whether the previous run is still alive first.

## 4. Report

Exit code 0 also covers `no_gain` and `timeout`, so read the status. Report
only gains from matched baseline and final end-to-end measurements (same
workload, benchmark, and server lifecycle) that `director_e2e_validation.json`
confirms, and that pass the output correctness gate (greedy output parity by
default; `accuracy_gate:"gsm8k"` for quantized kernels). A kernel speedup alone
is not an end-to-end gain. Report
workload/GPU/backend, baseline and final metric with units, and accepted
changes. Link `architect_report.md` and the `final/` bundle (overlay,
`final_patch.diff`, `final_launch.sh`). GEAK never edits installed packages. If
there is no gain or validation is incomplete, say so plainly.
