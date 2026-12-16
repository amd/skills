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

GEAK's multi-agent `e2e_workflow` runs the baseline, profiling, ConfigSweep,
tuning, kernel optimization, and final A/B validation.

For a **plan only**, use the launch and reporting instructions below. Describe
the preflight checks and mark unknown paths or GPU details as placeholders.
Skip checkout discovery, installation, and execution.

## 1. Locate GEAK

Use `$GEAK_ROOT` if set, else the current checkout if it contains
`e2e_workflow/e2e_workflow.js`, else
`git clone https://github.com/AMD-AGI/GEAK.git`. Set `GEAK_ROOT` to the
absolute checkout path. Install once with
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
flags/env as the baseline.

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
  "model_path": "/work/models/my-model",
  "workflow_dir": "/work/GEAK/e2e_workflow",
  "expected_gfx": "gfx950",
  "expected_target": "unknown",
  "backend": "sglang",
  "gpu_ids": "0",
  "isl": 1024,
  "osl": 1024,
  "conc": 64,
  "config_tune": "true"
}
```

- `workflow_dir` must contain `e2e_workflow.js`. Both `expected_gfx` and
  `expected_target` are required. Use the actual GPU identity from `rocminfo`
  and the README's product mapping.
- For AgentX, replace `isl`/`osl` with `workload_kind: "agentx_trace_replay"`
  as the README shows. Do not swap in a synthetic benchmark.
- Keep `config_tune: "true"` for ConfigSweep. The separate Python handoff
  (`interface/run_e2e.py`, documented in `interface/run_e2e.md`) disables it.
- To resume, keep the original required args and set `args.state` to the
  previous return's `state` field. Set `args.phases` to the remaining phases
  (e.g. `"final"` for final validation only). Never rerun setup over an
  existing run. See the `args.phases` comment in `e2e_workflow.js`.

**Default — GEAK runtime.** Create a fresh run directory and set `RUN_DIR`
to its absolute path. Save just the object above in `$RUN_DIR/args.json`,
without a surrounding `args` key. GEAK starts a separate CLI process
for each `agent()` call. Match `--agent` to the configured backend (the
registry ships `codex` and `claude`).

```bash
node "$GEAK_ROOT/interface/runtime/engine/run_workflow.mjs" \
  "$GEAK_ROOT/e2e_workflow/e2e_workflow.js" \
  --agent codex --args-file "$RUN_DIR/args.json" \
  --result-file "$RUN_DIR/result.json"
```

**Native Workflow tool.** If the host provides `Workflow`, you can call
`Workflow({scriptPath: "/work/GEAK/e2e_workflow/e2e_workflow.js", args})`
with the actual absolute script path and the same object as `args`.
For background runs, check the host's wait limit (see `$GEAK_ROOT/README.md`).

Choose one launcher. Both supply `agent()` and `phase()`. Never run
`node e2e_workflow.js` directly. Keep the process or session alive
until the workflow returns. Check for a live run before relaunching.

## 4. Report

Read the status in `result.json` or the native return. Exit code 0 also covers
`no_gain` and `timeout`. Report a gain only when `director_e2e_validation.json`
confirms matched baseline and final end-to-end measurements (same workload,
benchmark, and server lifecycle) and the output correctness gate passes
(greedy output parity by default, `accuracy_gate:"gsm8k"` for quantized
kernels). A kernel speedup alone cannot establish an end-to-end gain.
Report workload/GPU/backend, baseline and final metric with units, and accepted
changes. Link `architect_report.md` and the `final/` bundle (overlay,
`final_patch.diff`, `final_launch.sh`). GEAK never edits installed packages. If
there is no gain or validation is incomplete, say so plainly.
