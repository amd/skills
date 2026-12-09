<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

See LICENSE for license information.
-->

# Analysis orchestrator — reference

This document is the detailed specification for the TraceLens **analysis-orchestrator** skill ([SKILL.md](SKILL.md)). Read it when executing the workflow: step-by-step user prompts, CLI commands, subagent contracts, validation, and report assembly.

## Workflow overview

The orchestrator runs a staged pipeline (Steps 0–12): collect inputs and environment prefix, generate perf reports, prepare category data via `orchestrator_prepare.py`, run system-level and compute-kernel subagents in parallel, aggregate and validate findings, identify the model, optionally augment unmodeled kernels with a config-derived roofline, render plots when no extension is present, and write `analysis.md` via remote `tee` heredocs. Only Steps 7, 8, 10, and 10.2 delegate to Task subagents; all other steps run in the main agent.

---

## Language Guidelines

Use vendor-agnostic terminology throughout such as GPU kernels, collective communication, vendor GEMM library, DNN primitives, GPU graph, etc. Focus on operation semantics, not vendor implementation details

**Exception:** When quoting kernel names from traces, it's acceptable to include the actual name for identification.
 
---

## Workflow Steps

```
0. Query User Inputs (interactive answers or a run YAML, Environment Setup) → cache/run_config.yaml
1. Generate Performance Report (one wrapper call on cache/run_config.yaml; semantic pre-processing first)
2. Trace-Quality Gate (deterministic fallback branch for graph-under-recorded traces)
3-6. Prepare Category Data (GPU Util, Top Ops, Multi-Kernel Data, Category Filtering)
7. System-Level Analysis (PARALLEL, CPU/Idle + Kernel Fusion + Multi-Kernel) → system_findings/
8. Invoke Compute Kernel Subagents (PARALLEL, read category_findings[] from _metrics.json) → category_findings/
   8.5. Aggregate per-category category_findings[] → priority_data.json::findings[] (globally sorted) and the system metrics' system_findings[] → priority_data.json::system_findings (globally ranked)
9. Validate Subagent Outputs (system_findings/ + category_findings/)
10. Prepare Report Data (load_findings) + Model Identification (subagent) → cache/model_info.json
    10.2. Analytical Roofline Augmentation (optional; only when <augment_analytical_roofline> is set)
11. Render performance PNG IF agent_extension.py is absent
12. Generate Final Report (composable System + Compute sections), validate it,
    optionally invoke agent_extension.py (when present), then embed the PNG into the report.
```

**Subagent usage:** Only invoke Task subagents in steps that explicitly say "subagent" (Step 1 pre-processing semantic diff, Steps 7, 8, 10, and 10.2). All other steps (including Step 8.5) must be performed directly by the orchestrator using the command prefix.

---

## Step 0: Query User Inputs

The prompt selects the input mode:

- **YAML mode**: the prompt says "from config `<config_path>`", optionally with a scope (`standalone`, `comparative`, `semantic` or `multi_trace`). Resolve `<config_path>` to an absolute path. Read `output_dir` from the file and ask only the environment questions (item 5), unless the prompt answers them. Skip the other items. Item 8 is not asked; apply its YAML-mode rule.
- **Interactive mode**: the prompt names no config.

**In Interactive mode, when this skill is invoked, immediately ask the user for:**

### Required Information:

1. **Scope** → `<scope>`

   | `<scope>` | `<comparison_scope>` |
   |---|---|
   | `standalone` | standalone |
   | `multi_trace` | standalone |
   | `comparative` | comparative |
   | `semantic` | comparative |

   - Set from the user’s intent before asking for paths:
     - **`comparative`** if the user asks for a comparative analysis, to compare two traces, or supplies two trace paths.
     - **`multi_trace`** (multi-trace standalone) if the user supplies several jobs of one workload on one platform (for example prefill and decode captures).
     - **`standalone`** otherwise, including a request for standalone analysis or a single trace.

2. **Trace File Path(s)** (PyTorch trace, `.json` or `.json.gz`)
   - **`standalone`:** **Trace File Path** → `<trace_path>`
     - Ask: "Please provide the full path to your trace file"
   - **`comparative`:** ask for both:
     - **Primary trace (trace1)** → `<trace_path>`
     - **Comparison trace (trace2)** → `<trace2_path>`
     - Ask: "Please provide the full path to your primary trace file and your comparison trace file"
   - **`multi_trace`:** ask for each job (2 or more) a phase, a node index within that phase, and **Trace File Path**; each job is one node
     - Ask: "Please provide a phase, a node index within the phase and the full path to the trace file for each job, starting with the job that kernel fusion and system analysis should focus on"

3. **Platform** → `<platform>`
   **`standalone`, `multi_trace`**: Ask: "Which platform are you analyzing?" (`multi_trace`: one platform for all jobs)
   **`comparative`**: Ask: "Which platform is baseline trace (trace1)?"
   - Options:
     1. **MI300X**
     2. **MI325X**
     3. **MI350X**
     4. **MI355X**
     5. **MI455X**
   **`comparative`:** Ask: "Which platform is target trace (trace2)?" Assign `<platform2>` (`<platform2>` does not need to be one of the platform options)

4. **Analysis Mode** → `<analysis_mode>`
   - If the user's prompt explicitly specifies an analysis mode or mentions inference/vLLM/SGLang/ATOM, use that. Otherwise, default to `default` without asking.
   - Options:
     1. **Default (training and non-vLLM/SGLang/ATOM eager inference)** (`<analysis_mode>` = `default`)
     2. **Inference analysis (vLLM/SGLang/ATOM)** (`<analysis_mode>` = `inference`)
   - If **Inference (vLLM/SGLang/ATOM)** is selected, ask **Execution Mode** → `<inference_exec_mode>`:
     1. **Eager mode** (`<inference_exec_mode>` = `eager`) — only the trace file is needed
     2. **Graph replay + capture** (`<inference_exec_mode>` = `graph_capture`) — also requires a capture folder path
     
      Ask for the **Capture Folder Path(s)**:
      - `standalone`: one folder → `<capture_folder_path_1>`. Ask: "Please provide the full path to the graph capture traces folder"
      - `comparative`: one folder per trace → `<capture_folder_path_1>` (primary/trace1) and `<capture_folder_path_2>` (comparison/trace2). Ask: "Please provide the graph capture traces folder for the primary trace and for the comparison trace."
      - `multi_trace`: one folder per job, optional. Ask: "Please provide the graph capture traces folder for each job that has one."

     3. **Graph replay only** (`<inference_exec_mode>` = `graph_replay_only`) — graph replay with no capture folder available:
     - `standalone`, `multi_trace`: continue without a capture folder; the Step 2 gate routes to the deterministic fallback.
     - `comparative`: use scope `semantic`.

5. **Environment Setup**
   - Ask: "Are you running locally or on a cluster?"
     - If **local**: Ask "Are you working in a containerized environment (e.g. Docker)?" → if yes, ask for container name → `<container>`. No other environment questions.
     - If **cluster**:
       - Ask "Which node should we use?" → `<node>`
       - Ask "Are you working in a containerized environment (e.g. Docker)?" → if yes, ask for container name → `<container>`
       - Ask "Are you using a virtual environment?" → if yes, ask for venv path → `<venv_path>`

6. **Output Directory** (Optional)
   - Ask: "Where should we save analysis results? (Press Enter for default: <trace_directory>/analysis_output)"
   - Default: Same directory as trace file, in `analysis_output/` subdirectory

7. **Extension File** (Optional) → `<extension_file>`
   - Ask: "Do you have a TraceLens extension file to apply? Press Enter to skip."
   - If provided, resolve to an absolute path and assign to `<extension_file>`.
   - If skipped, set `<extension_file>` to empty (no `extension_file` is set in the config).

8. **Analytical Roofline Augmentation** (Optional) → `<augment_analytical_roofline>`
   - Ask: "Would you like to augment the roofline with one derived from the model config? Note this will involve additional runtime. Press Enter to skip."
   - If the user agrees, set `<augment_analytical_roofline>`.
   - If skipped, leave `<augment_analytical_roofline>` empty. Step 10.2 does not run.
   - In YAML mode, do not ask. Set `<augment_analytical_roofline>` only when the invoking prompt requests this augmentation; otherwise leave it empty. Do not put this flag in the run YAML.

### Build and Cache Command Prefix

After collecting inputs, build a command template. Create the directory with `mkdir -p <output_dir>/cache`.

The template uses `{CMD}` as a placeholder for the actual command.

**Local:** When `<container>` is set, use `docker exec -i <container> bash -c 'cd <tracelens_dir> && {CMD}'`; if `<tracelens_dir>` is not known, find it with the container command under **Cluster** without the `ssh <node> "..."` wrapper. Otherwise, when `<venv_path>` is set, use `source <venv_path>/bin/activate && cd <tracelens_dir> && {CMD}`. When neither is set, use `cd <tracelens_dir> && {CMD}` if `<tracelens_dir>` is known; otherwise run `{CMD}` directly.

**Cluster:** Before building the prefix, locate the TraceLens project root on the remote environment.

Run the following command (adjust for container if applicable):

```bash
# Without container:
ssh <node> "find / -maxdepth 5 -type d -name 'TraceLens' 2>/dev/null | head -5"

# With container:
ssh <node> "docker exec <container> bash -c 'find / -maxdepth 5 -type d -name TraceLens 2>/dev/null | head -5'"
```

Pick the result containing `Agent/` and strip the trailing `/TraceLens` to get `<tracelens_dir>`.

Build the cluster prefix using this lookup:

| Container | Venv | Template |
|-----------|------|----------|
| No | No | `ssh <node> "cd <tracelens_dir> && {CMD}"` |
| Yes | No | `ssh <node> "docker exec -i <container> bash -c 'cd <tracelens_dir> && {CMD}'"` |
| No | Yes | `ssh <node> "bash -c 'source <venv_path>/bin/activate && cd <tracelens_dir> && {CMD}'"` |

**Local and Cluster:** Write the resolved template to `<output_dir>/cache/cmd_prefix.txt`. Then validate that TraceLens is importable in the target environment through the prefix:

```bash
<prefix> python3 -c "import TraceLens; print('PREFIX_OK')"
```

If this fails, the cause is either a bad prefix or a missing package:
- Verify `<tracelens_dir>` is the parent of TraceLens (not the repo root itself) and that the container/venv is accessible; if wrong, rebuild prefix and retry once. If it still fails, inform the user with `[DIAG:pipeline:PREFIX_FAIL]`.
- If the environment is reachable but TraceLens is not installed, ask the user where to install it and if they require a new venv <venv_path>.
  ```bash
  # Install into the container / bare metal directly (no prefix rebuild needed):
  <prefix> pip install git+https://github.com/AMD-AGI/TraceLens

  # Create a new Python venv (if requested)
  <prefix> python3 -m venv <venv_path>

  # Install into the python venv:
  <prefix> <venv_path>/bin/pip install git+https://github.com/AMD-AGI/TraceLens
  ```
Rebuild the prefix and re-validate after installing.

Do NOT proceed to Step 1 until validation passes.

### Command Execution Pattern

**Before executing any command**, read `<output_dir>/cache/cmd_prefix.txt`. It contains a template with a `{CMD}` placeholder. Substitute `{CMD}` with the actual command. All commands below use `<prefix>` to represent this resolved template.

### Resolve the Run Config

Run one `config_utils` command. It completes the config, writes `<output_dir>/cache/run_config.yaml` (the input to Step 1), and prints the change lines, then the variables for Steps 1-12 as `key=value` lines.

**YAML mode:**

```bash
<prefix> python3 -m TraceLens.Agent.Analysis.utils.config_utils check \
  --config <config_path> \
  [--scope <scope>]
```

**Interactive mode:**

```bash
<prefix> python3 -m TraceLens.Agent.Analysis.utils.config_utils build \
  --scope <scope> \
  --analysis_mode <analysis_mode> \
  --output_dir <output_dir> \
  --job trace_path=<trace_path>,platform=<platform>[,capture_folder=<capture_folder_path_1>] \
  [--job trace_path=<trace2_path>,platform=<platform2>[,capture_folder=<capture_folder_path_2>]] \
  [--set extension_file=<extension_file>]
```

Pass the second `--job` for `comparative` and `semantic`, a `capture_folder` only for graph replay + capture, and `--set extension_file` only when an extension file was provided. For `multi_trace`, pass one `--job phase=<phase>,node=<index>,...` per job (2 or more, same platform), the focus job first; the variables then describe the focus job and include `focus_job`.

If it exits non-zero, the errors are on stderr. In YAML mode, show them and stop. In Interactive mode, re-ask the field an error names once and rebuild.

Otherwise, show the change lines to the user and assign each `key=value` line to the variable `<key>`. Assign the variables once, from this run. Never run `check` on `<output_dir>/cache/run_config.yaml`: it is the wrapper's input only, and it no longer holds the original `platform2`.

---

## Step 1: Generate Performance Report

### Pre-processing

Only when `<scope>` = semantic; otherwise skip to Generate Report.

1. **Semantic diff (subagent)** — launch a Task subagent that reads and follows the FULL instructions in `TraceLens/Agent/Analysis/skills/analysis-orchestrator/agents/semantic-comparison-agent.md`. Prompt context:

```
Read and follow the FULL instructions in:
  TraceLens/Agent/Analysis/skills/analysis-orchestrator/agents/semantic-comparison-agent.md

**Execution Context:**
- Trace A (primary/trace1): <trace_path>   (platform <platform>)
- Trace B (comparison/trace2): <trace2_path>   (platform <platform2>)
- Labels: name-a trace1, name-b trace2
- Output directory: <output_dir>/semantic/
- Command prefix: read <output_dir>/cache/cmd_prefix.txt — substitute {CMD}

Run the full semantic comparison through "Generate TraceDiff Output" so that
<output_dir>/semantic/tracediff_output/diff_stats.csv is produced. Return "DONE".
```

   Verify `<output_dir>/semantic/tracediff_output/diff_stats.csv` exists before continuing. If it is missing, retry the subagent once; if it still fails, stop and report.

2. **Record the diff stats**: point trace1's job at that file:

   ```bash
   <prefix> python3 -m TraceLens.Agent.Analysis.utils.config_utils set-diff-stats \
     --config <output_dir>/cache/run_config.yaml \
     --path <output_dir>/semantic/tracediff_output/diff_stats.csv
   ```

   It rewrites `<output_dir>/cache/run_config.yaml` and prints one `added` line; show it. If it fails, stop and report.

### Generate Report

One wrapper call runs every report the config describes, in order:

```bash
<prefix> TraceLens_generate_perf_report_from_config --config <output_dir>/cache/run_config.yaml
```

This call can run for several minutes, longer for comparative graph-capture runs. Run it with the longest command timeout your runner allows.

If it exits non-zero or times out, show the tail of its output, emit `[DIAG:pipeline:STEP1_FAIL]`, and stop.

---

## Step 2: Trace-Quality Gate


`<unified_perf_csv>` is under `<output_dir>/perf_report_csvs/` (`standalone`), `<output_dir>/perf_report_aggregated_csvs/` (`multi_trace`), or `<output_dir>/perf_report_trace1_csvs/` (`comparative`, primary trace), as `unified_perf_summary.csv`.

```bash
<prefix> python3 -c \"
from TraceLens.Agent.Analysis.utils import check_graph_replay_coverage
coverage = check_graph_replay_coverage(<unified_perf_csv>)
status = 'GRAPH_UNDER_RECORDED' if coverage.graph_under_recorded else 'OK'
print(f'STATUS={status}')
print(f'GRAPH_REPLAY_FRACTION={coverage.graph_replay_fraction}')
" 
```
<graph_replay_fraction> refers to the returned GRAPH_REPLAY_FRACTION value.

**`STATUS=OK`:** Proceed
**`STATUS=GRAPH_UNDER_RECORDED`:**
If <scope> = semantic, skip the rest of this step and proceed with Steps 3-6.

Otherwise,

1. Emit `[DIAG:trace_quality:GRAPH_UNDER_RECORDED]`: Deterministic fallback report
2. Run the deterministic fallback writer on `<unified_perf_csv>`:
   ```bash
   <prefix> python3 -m TraceLens.Agent.Analysis.utils.deterministic_fallback \
     --unified-perf-csv '<unified_perf_csv>' \
     --output-dir '<output_dir>' \ 
     --graph-replay-fraction <graph_replay_fraction>
   ```
3. **Skip Steps 3-12.** The writer already produced `<output_dir>/analysis.md`

---

## Steps 3-6: Prepare Category Data

Execute the TraceLens Agentic Mode orchestrator preparation script:

```bash
<prefix> python3 \
  TraceLens/Agent/Analysis/utils/orchestrator_prepare.py \
  --trace-path <trace_path> \
  --platform <platform> \
  --output-dir <output_dir> \
  --comparison-scope <comparison_scope> \
  [--platform2 <platform2>] \
  [--capture-folder <capture_folder>]
```

Pass `--platform2` only for comparative and `--capture-folder` only if `config_utils` printed one. Use your longest command timeout.

This script performs:
- **Step 3:** Assess GPU utilization (computation, idle, communication times)
- **Step 4:** Identify top 10 operations by GPU time
- **Step 5:** Load the trace tree once (shared by Steps 5.5 and 5b)
- **Step 5.5:** Pre-compute multi-kernel issue data (memcpy by direction, NCCL events, overlap metrics)
- **Step 6:** Filter and export category-specific data

**Outputs:**
- `category_data/<category>_ops.csv` - Filtered operations per category
- `category_data/multi_kernel_data.json` - Memcpy/NCCL/overlap pre-computed data
- `category_data/category_manifest.json` - Workflow metadata with categories (includes `tier` field: `system` or `compute_kernel`)
- `system_findings/` - Directory for system-level analysis outputs
- `category_findings/` - Directory for compute kernel analysis outputs

---

## Step 7: System-Level Analysis (PARALLEL)

System-level analysis examines issues that affect the GPU pipeline as a whole -- idle time, memory transfer patterns, and communication/compute overlap. These are **not** about individual kernel efficiency.

**Output directory:** `system_findings/`

### 7.1 Read Manifest and Identify System-Level Subagents

```bash
<prefix> python3 -c \"
import sys
from TraceLens.Agent.Analysis.utils.report_utils import load_manifest_categories
load_manifest_categories(sys.argv[1])
\" '<output_dir>'"
```

This prints `system_categories` and `compute_categories` lists. Use `system_categories` for Step 7 and `compute_categories` for Step 8.

### 7.2 Launch System-Level Subagents in PARALLEL

Launch system-level sub-agents simultaneously using the Task tool. Do NOT wait between invocations.

**System-Level Agent File Map:**

**Base path:** `TraceLens/Agent/Analysis/skills/analysis-orchestrator/agents/`

| Category | Agent file |
|----------|-----------|
| `cpu_idle` | `cpu-idle-analyzer.md` |
| `multi_kernel` | `multi-kernel-analyzer.md` |
| `kernel_fusion` | `kernel-fusion-analyzer.md` |

**Invocation conditions:**
- **CPU/Idle**: Read `category_data/category_manifest.json` and check `gpu_utilization.idle_time_percent`. On multi-trace standalone runs system analysis is scoped to the focus job, so apply this and the Multi-Kernel condition to `gpu_utilization.nodes[<focus_job>]` (what Step 7.1 prints). Only invoke the subagent if `idle_time_percent > 15`.
- **Multi-Kernel**: `multi_kernel` category exists in manifest OR `gpu_util['exposed_comm_time_percent'] > 0` OR `gpu_util['exposed_memcpy_time_percent'] > 0`
- **Kernel Fusion**: `kernel_fusion` category exists in manifest

**Task prompt structure for each system-level subagent:**

The subagent reads its own agent file — the orchestrator does NOT read or paste agent file contents.

```
Read and follow the FULL instructions in:
  TraceLens/Agent/Analysis/skills/analysis-orchestrator/agents/<agent-file>.md

**Execution Context:**
- Comparison scope: `<comparison_scope>`
- Output directory: <output_dir>
- Command prefix: read `<output_dir>/cache/cmd_prefix.txt` — contains a template
  with `{CMD}` placeholder; substitute `{CMD}` with the actual command
- Input files: <list from agent file's "Input files" section>
- Output file: <from agent file's "Output file" section>

Execute every step in the agent file. Return "DONE" when complete.
```

**CRITICAL:** The orchestrator does NOT read agent files or run analysis scripts. Each sub-agent is responsible for:
1. Reading its own agent `.md` file
2. Running its Python script using the command prefix
3. Reading the metrics JSON output
4. Identifying issues and generating findings

### 7.3 Wait for System-Level Subagents to Complete

The three subagents must complete before proceeding to Step 7.4.
Each writes findings to `system_findings/<name>_findings.md`.

### 7.4 Verify System Outputs and Retry Failures (up to 1 retry per subagent)

After all system-level subagents complete:

1. For each expected system category from the manifest, check:
   - Does `system_findings/<category>_findings.md` exist?
   - If it exists, does it contain "Status: ERROR"?
2. Collect a list of **failed** categories (missing file OR Status: ERROR).
3. **Retry each failed category exactly once** by re-launching its subagent with the same prompt from Step 7.2. Wait for all retries to complete before proceeding.
4. After retries, re-check outputs. Any category that still fails is excluded from aggregation.
5. **CRITICAL: Do NOT attempt manual analysis of failed system checks — only automated subagent retry is allowed.**

---

## Step 8: Invoke Compute Kernel Subagents (PARALLEL)

Compute kernel analysis examines individual operation category efficiency.

**Output directory:** `category_findings/`

### 8.1 Read Manifest and Identify Compute Kernel Categories

Use `compute_categories` from the `load_manifest_categories()` call in Step 7.1.

### 8.2 Launch Compute Kernel Subagents in PARALLEL

For each entry in `compute_categories` (loaded in Step 7.1), resolve `{agent_file}` as `{entry.skill}.md` and launch a subagent with agent file `TraceLens/Agent/Analysis/skills/analysis-orchestrator/agents/{agent_file}`. Fall back to `generic-op-analyzer.md` if the file is absent.

Launch all subagents simultaneously in a single parallel batch.

---

#### Shared Compute Kernel Preamble

Include this block in every compute kernel subagent prompt:

<Shared Compute Kernel Preamble>:
```
comparison_scope: {comparison_scope}

**CRITICAL - READ FIRST:**
- Use GPU kernel time (not CPU duration) for all bottleneck analysis
- `efficiency_percent` semantics differ by mode:
  - **Standalone:** % of roofline. Flag > 100% as "[ANOMALY] - verify measurement".
  - **Comparative:** `100 × (Trace 2 kernel time) / (Trace 1 kernel time)`.
    - **< 100%** → Trace 1 is slower than Trace 2. **This is an optimization opportunity — flag it.**
    - **> 100%** → Trace 2 is slower than Trace 1. **NOT an anomaly; no Trace-1 optimization needed.**

**CRITICAL CONSTRAINTS:**
1. **Standalone:** Any efficiency > 100% → `[ANOMALY] - verify measurement`. **Comparative:** efficiency > 100% means Trace 2 is slower — NOT an anomaly; efficiency < 100% means Trace 1 is slower — flag as optimization opportunity.
2. Status must be SUCCESS or ERROR; times in ms; efficiencies as percentages
3. Operations with `fusion_flagged: true` in the metrics JSON are already covered by
   a high-confidence kernel fusion candidate — do NOT flag them as bottlenecks or write
   kernel_tuning recommendations. The analysis scripts already exclude them from `impact_estimates`.

**Execution Context:**
- Output directory: <output_dir>
- Command prefix: read `<output_dir>/cache/cmd_prefix.txt` — contains a template
  with `{CMD}` placeholder; substitute `{CMD}` with the actual command
```

---

#### Compute Kernel Subagent Prompt

For each category, launch a Task (subagent_type: generalPurpose):

```
You are analyzing {category} operations for a PyTorch trace on {platform}.

<Shared Compute Kernel Preamble>

Read and follow the FULL instructions in:
  TraceLens/Agent/Analysis/skills/analysis-orchestrator/agents/{agent_file}

- Category: {category}
- Input files: category_data/{category}_ops.csv, category_data/{category}_metrics.json (P-items come from `category_findings[]`; `operations[i].module_chain` provides model layer context)
- Output file: category_findings/{category}_findings.md

Execute every step in the agent file. Return "DONE" when complete.
```

### 8.3 Wait for All Compute Kernel Subagents to Complete

All subagents must complete before proceeding to Step 8.4.
Each subagent writes its findings to `category_findings/<category>_findings.md`.

### 8.4 Verify Outputs and Retry Failures (up to 1 retry per subagent)

After all compute kernel subagents complete:

1. For each category in the manifest with `tier: compute_kernel`, check:
   - Does `category_findings/<category>_findings.md` exist?
   - If it exists, does it contain "Status: ERROR"?
2. Collect a list of **failed** categories (missing file OR Status: ERROR).
3. **Retry each failed category exactly once** by re-launching its subagent with the same prompt structure from Step 8.2. Launch all retries in parallel and wait for completion.
4. After retries, re-check outputs. Any category that still fails is excluded from aggregation and recommendations.
5. **CRITICAL: Do NOT attempt to manually analyze failed categories — only automated subagent retry is allowed.**

### 8.5 Aggregate findings → priority_data.json

Once all compute sub-agent `_metrics.json` files exist, this call writes the globally sorted `priority_data.json::findings[]` from their `category_findings[]` and `priority_data.json::system_findings`, the system metrics' `system_findings[]` ranked globally by share.

```bash
<prefix> python3 -c \"
import sys
from TraceLens.Agent.Analysis.utils.report_utils import generate_priority_data
generate_priority_data(sys.argv[1])
\" '<output_dir>'
```

---

## Step 9: Validate Subagent Outputs

Before aggregating results, validate outputs from **both** tiers (system_findings/ and category_findings/).

```bash
<prefix> python3 -c \"
import sys
from TraceLens.Agent.Analysis.utils.validation_utils import validate_subagent_outputs
validate_subagent_outputs(sys.argv[1])
\" '<output_dir>'"
```

This runs four checks:
1. **Time Sanity** -- category GPU kernel time sum vs computation time (WARN if >15% discrepancy)
2. **Efficiency Anomalies** -- findings with efficiency >100% (measurement issues) when `<comparison_scope>` = `standalone`
3. **Coverage** -- all expected system and compute findings present
4. **Priority Consistency** -- `priority_data.json` invariants: `findings[]` sorted desc by `impact_score`, contiguous `global_rank` / `priorities[].rank`, and per-category `priorities[].impact_score` ≈ `sum(findings[].impact_score)`

---

## Step 10: Prepare Report Data + Model Identification

```bash
<prefix> python3 -c \"
import sys
from TraceLens.Agent.Analysis.utils.report_utils import load_findings
load_findings(sys.argv[1])
\" '<output_dir>'"
```

### 10.1 Model Identification (Subagent, retry once on failure)

Launch a Task subagent (generalPurpose) that reads and follows `TraceLens/Agent/Analysis/skills/analysis-orchestrator/agents/model-identification-agent.md` with context: <output_dir>. Wait for completion.

**On failure (subagent error or timeout), retry exactly once** by re-launching the same subagent with the same prompt.

Assign <Model> to model value in `<output_dir>/cache/model_info.json` or "Workload" if model is "Cannot be inferred from trace".

---

## Step 10.2: Analytical Roofline Augmentation (optional) → `<augment_analytical_roofline>`

Skip this step unless `<augment_analytical_roofline>` is set.

### 10.2.1 Derive projection arguments (subagent)

Launch a Task subagent (generalPurpose) that reads and follows `TraceLens/Agent/Analysis/skills/analysis-orchestrator/agents/roofline-augment-agent.md` with context: `<output_dir>`, `<platform>`, `<prefix>`. Wait for completion.

On failure (subagent error, timeout, or `cache/roofline_augment_args.json` not written), retry once. If the file is still missing, skip the rest of this step.

### 10.2.2 Project and merge

```bash
<prefix> python3 -m TraceLens.Visualizer.model_explorer_export.roofline_augment \
  --output-dir <output_dir> \
  --args-json <output_dir>/cache/roofline_augment_args.json
```

---

## Step 11: Render Plot (conditional)

**Important:** Plot data is sourced from `priority_data.json` (written in Step 8.5). This step only renders the PNG when `agent_extension.py` is absent.
Look at the environment variable TL_EXTENSION to find python packages and directories to recursively search for `agent_extension.py`.
If this environment variable is not present or the it is not found look in TraceLens/Agent/Analysis/utils/.
If the file is present, **skip this step** — Step 12.2 will produce `perf_improvement.png` and Step 12.3 will embed it.
Use <agent_extension_file> to represent the location of this file.

```bash
EXT='<agent_extension_file>'
if [ ! -f "$EXT" ]; then
  <prefix> python3 -c \"
import sys
from TraceLens.Agent.Analysis.utils.plot_utils import generate_perf_plot
generate_perf_plot(sys.argv[1], sys.argv[2])
\" '<output_dir>' '<Model> on <Platform> — Performance Breakdown'
fi
```

If the plot fails (extension-absent branch), retry once. If still failing, proceed to Step 12 without the plot.

---

## Step 12: Generate Final Report (<output_dir>/analysis.md)

**CRITICAL: Do NOT delegate Step 12 to a Task subagent.** The orchestrator must write the report directly.

1. **Read** the report template: `TraceLens/Agent/Analysis/skills/analysis-orchestrator/templates/analysis_template.md`
2. **Write the report in sections** to `<output_dir>/analysis.md` using **only** `<prefix> tee` / `<prefix> tee -a` with single-quoted heredoc delimiters (see write order below). You MUST NOT use the IDE Write tool, Edit tool, StrReplace tool, `cat >`, `echo >`, `>>` redirect, or any other write method for `analysis.md` unless tee fails.
3. **Fill in** each section by substituting placeholders with actual data. Never retain template placeholders (`<Brief Title>`, `X ms`, `Y%`, `<platform>`, `<model>`) — every field must contain actual data.

**Write order (one heredoc per step):**

   a. **Initialize** — truncate and write the title line, the `report_mode` + any `kind=warning` markers (see the template title block and the Warnings rule below), then `## Executive Summary` (metrics table, `{{PERF_PLOT}}` placeholder). Use `<prefix> tee <output_dir>/analysis.md << 'SECTION_EOF'` (truncating `tee`, not append) for this first write only.
      - Data sources: `category_data/category_manifest.json` (`gpu_utilization` keys), `priority_data.json` (top bottleneck).
      - `multi_trace`: use the template's MULTI_TRACE Executive Summary.

   b. **Compute Kernel Optimizations** — append `## Compute Kernel Optimizations` with `### Top Operations` table and P-item cards. Use `<prefix> tee -a <output_dir>/analysis.md << 'SECTION_EOF'`.
      - Data sources: `priority_data.json` — P1 = `findings[0]`, P2 = `findings[1]`, ... ; each card joins its sub-agent's Detailed Analysis block by `(findings[i].category, findings[i].category_rank)`. The Top Operations table materializes `priorities[]` verbatim (one row per entry, array order, no re-sorting).
      - `category_findings/*.md` — for each findings file, copy its `## Recommendations` P-items into the report card slots. **Copy table cells verbatim** from the source `category_findings/<cat>_findings.md`.
      - Heuristic findings (`findings[i].estimate_method == "heuristic"`) carry a numeric estimated impact and sort by `impact_score` like any other compute finding — render them (do NOT skip them) per `sub_agent_spec.md § Heuristic findings`.

   c. **Kernel Fusion** — append `## Kernel Fusion Opportunities (Experimental)`. Use `<prefix> tee -a <output_dir>/analysis.md << 'SECTION_EOF'`.
      - Data source: `system_findings/kernel_fusion_findings.md`.
      - `multi_trace`: add the template's scope line.

   d. **System-Level** — append `## System-Level Optimizations`. Use `<prefix> tee -a <output_dir>/analysis.md << 'SECTION_EOF'`.
      - Data source: `priority_data.json::system_findings`, one card per entry in array order. Copy each card and its Detailed Analysis block from `system_findings/cpu_idle_findings.md` or `multi_kernel_findings.md`, matched by title.
      - `multi_trace`: add the template's scope line.

   e. **Detailed Analysis** — append `## Detailed Analysis` with `### Compute Kernel Insights`, `### Kernel Fusion Insights`, `### System-Level Insights` subsections. Use `<prefix> tee -a <output_dir>/analysis.md << 'SECTION_EOF'`.
      - Data sources: copy the `## Detailed Analysis` blocks verbatim from each `*_findings.md` file. Follow the template for formatting.
      - `category_data/*_metrics.json` (per-op tables, impact estimates).
      - When a finding has `roofline.note`, emit it as a blockquote under that finding's `**Identification:**` line, and rephrase any "no performance model" or "cannot compute a roofline" wording for that finding (including its Executive Summary line and card Insight) to "no trace-based perf model".

   f. **Appendix** — append `## Appendix` with `### Model Architecture` and `### Hardware Reference`. Use `<prefix> tee -a <output_dir>/analysis.md << 'SECTION_EOF'`.
      - `cache/model_info.json` — substitute `<model>`, `<architecture>`, `<scale>`, `<precision>` with the four field values.
      - Hardware peaks — read `platform` and `platform_specs` from `category_manifest.json`. For `### Hardware Reference`: substitute `<platform>`, Peak Memory BW = `platform_specs.peak_mem_bw_tbs` TB/s, Peak MAF (BF16) = `platform_specs.max_achievable_tflops.matrix_bf16` TFLOPS, Peak MAF (FP8) = `platform_specs.max_achievable_tflops.matrix_fp8` TFLOPS if present.

**Failure exclusion:** Skip any category listed in `load_findings()` output as `failed_system` or `failed_compute`; emit one top `kind=warning` marker per failure and per `high_variance` operation (CoV > 1.0 in `*_metrics.json`) instead. No mid-document `## Warnings` section — validation rejects it.

The report at `<output_dir>/analysis.md` must use these exact `##` headers — do NOT rename them:
1. `## Executive Summary`
2. `## Compute Kernel Optimizations`
3. `## Kernel Fusion Opportunities (Experimental)`
4. `## System-Level Optimizations`
5. `## Detailed Analysis`
6. `## Appendix`

### 12.1 Validate Report Structure (Retry up to 2x)

After writing `analysis.md`, validate that the report contains all required `##` section headers. If validation fails, modify the report with the missing sections.

**Validation procedure:**

```bash
<prefix> python3 -c \"
import sys
from TraceLens.Agent.Analysis.utils.validation_utils import validate_report
passed, missing = validate_report(sys.argv[1], comparison_scope=sys.argv[2])
if not passed:
    print('FAIL:')
    for m in missing:
        print('  - ' + m)
    sys.exit(1)
print('PASS: All required sections present')
\" '<output_dir>' '<comparison_scope>'
```

**If validation fails (exit code 1):**

1. Read the FAIL output to identify the issue. Fix in-place, do NOT rewrite the report from scratch. Edit sections in place and not regenerate the entire output.
a. Check if the report contains similar but incorrectly named headers and rename them to match the exact required names. 
b. If sections are entirely absent, add them with the correct `##` headers, keeping existing content.
c. For "Missing metrics row" errors: add the row to the Executive Summary table using values from `category_data/category_manifest.json` (`gpu_utilization` keys) and `priority_data.json` (top bottleneck).
d. For placeholder values (`X ms`, `Y%`, `Z%`, `W%`) in the Executive Summary metrics table: replace each with the actual value from `category_manifest.json` -> `gpu_utilization`.
e. For unfilled `<Brief Title>` / `<Library>` / `<platform>` placeholders: substitute the real title/backend/platform from the corresponding findings file or `category_manifest.json`.
f. For Args cell mismatches: copy the matching `operations[].args` value verbatim (preserving `<br>`) from the corresponding `category_data/<cat>_metrics.json` and string-replace the bad cell.
g. For marker errors: restore or add the missing/broken marker in place — never delete a card or block to silence an error. Source numeric values from `priority_data.json` (P-items) or `<cat>_metrics.json::impact_estimates[]` (detail estimates); use `null` or the sentinel `not quantifiable from trace data` for non-quantifiable items.
h. For priority-consistency errors (R1 P-item count mismatch, R2 P-item category-order mismatch, R3 marker numeric mismatch, R4 Top Ops row-count mismatch, R6 node mismatch, R7 System-Level card mismatch): re-render the affected card(s) by re-reading `priority_data.json::findings[N-1]` for `category`, `node` (fusion and system markers: the `node` of that analyzer's `<cat>_metrics.json`), `low` (impact_score_low), `mid` (impact_score), `high` (impact_score_high), and `priorities[]` for the Top Operations table rows (one row per entry, in array order; under `multi_trace`, each node's table takes the entries with that `node`). For R7, re-render the System-Level cards from `priority_data.json::system_findings` in array order.
2. Run validation again.
3. Maximum 2 retry attempts. If still failing after retry, proceed with a warning.

---

### 12.2 Optional extension (auto-detected)

If `<agent_extension_file>` exists, run it as shown below. Its behavior is documented in the extension itself; the orchestrator does not need to inspect or reason about it.

If the file is absent, skip this step silently. The analysis is complete; the simple plot from Step 11 stays in place.

```bash
EXT='<agent_extension_file>'
if [ -f "$EXT" ]; then
  <prefix> python3 "$EXT" --output-dir '<output_dir>' --title '<Model> on <Platform> — Kernel Tuning Potential' --comparison-scope <comparison_scope>
fi
```

This step is a hook for an optional extension; if `agent_extension.py` is not present, skip it.

**Do NOT re-run `validate_report` after this step.**

---

### 12.3 Embed Performance Improvement Plot

The PNG (`perf_improvement.png`) is already on disk from either Step 11 or Step 12.2 (whichever ran). This step only embeds its base64 sidecar into the report at the `{{PERF_PLOT}}` placeholder.

```bash
<prefix> python3 -c \"
import sys
from TraceLens.Agent.Analysis.utils.plot_utils import embed_plot_in_report
embed_plot_in_report(sys.argv[1])
\" '<output_dir>'
```

If the plot is skipped, the `{{PERF_PLOT}}` placeholder is removed so the report remains clean.