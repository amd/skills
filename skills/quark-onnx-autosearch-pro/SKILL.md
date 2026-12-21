---
name: quark-onnx-autosearch-pro
description: >
  Run an end-to-end AMD Quark AutoSearchPro hyperparameter search for ONNX
  models: inspect a float `.onnx` graph, choose a search space and trial budget,
  create reproducible artifacts, request execution approval, and report the best
  quantization configuration found. Use when the user wants to auto-search, tune,
  or sweep quantization settings — activation and weight specs, calibration
  method, cross-layer equalization, AdaRound or AdaQuant hyperparameters — rather
  than fix one configuration up front. Not for a single fixed-configuration PTQ
  run, and not for PyTorch / Hugging Face safetensors checkpoints.
---

# Quark ONNX AutoSearchPro

## Purpose

Take a float `.onnx` model from graph inspection through a confirmed, bounded
Optuna search to a reported best quantization configuration. Perform intake,
search planning, script and manifest generation, execution, and result
verification as one self-contained workflow.

This skill stops at the best configuration and the trial artifacts that produced
it. It does not accept PyTorch / Hugging Face checkpoints, does not re-quantize
an already-quantized graph, does not run end-task accuracy benchmarks, and does
not modify Quark package or source files.

A search is expensive. It quantizes the model once per trial and writes one
`.onnx` per trial to disk. Budget, disk cost, and device placement are explicit
decisions in this workflow, not defaults that happen silently.

## Inputs

- Input model: an absolute or relative path to a **float, unquantized** `.onnx`
  file, plus its sibling external-weights file when one exists.
- Calibration data, and optionally a separate evaluation slice.
- Search intent: a built-in preset or a custom search space, a trial budget, a
  quality metric or custom evaluator, and a deployment target.
- Output directory for trial models, logs, and the study database.
- Optional environment facts: Python, `optuna`, the installed `onnxruntime`
  variant and its available execution providers, accelerator, free disk, and
  whether the ONNX custom-ops library compiled.

Do not require pre-existing workflow artifacts. Create all artifacts in the
user's working directory by following this skill's local references:

- [`references/model-intake.md`](references/model-intake.md)
- [`references/search-space.md`](references/search-space.md)
- [`references/execution.md`](references/execution.md)
- [`references/environment.md`](references/environment.md)
- [`references/troubleshooting.md`](references/troubleshooting.md)

Worked example:
[`references/example-xint8-yolov8n.md`](references/example-xint8-yolov8n.md).

## Outputs

Produce these three artifacts before or during execution:

1. `model_analysis.json`, validated against
   [`references/contracts/model_analysis.schema.json`](references/contracts/model_analysis.schema.json).
2. `search_plan.json`, validated against
   [`references/contracts/search_plan.schema.json`](references/contracts/search_plan.schema.json).
3. `run_manifest.yaml`, validated against
   [`references/contracts/run_manifest.schema.json`](references/contracts/run_manifest.schema.json).

The generated search script is a fourth artifact. AutoSearchPro itself writes
into the confirmed output directory: a log, one quantized `.onnx` per trial,
and — on the sampler path — `best_params.json`, the Optuna study database, and
the optional plot pages. Which of those appear depends on the search mode; see
`references/execution.md`. Record the files that actually appeared, and the
final status, in the manifest.

## Interaction Flow

Always complete the following four steps in order. Show concrete facts,
artifacts, the full script body, and the exact command. Stop at every checkpoint
and wait for the user.

### Step 1 — Model intake

1. Confirm the input path ends in `.onnx` and resolve it to an absolute path.
   Verify the file exists. If external data is referenced, verify the sibling
   file exists next to the `.onnx`.
2. Follow `references/model-intake.md`. Read graph metadata only; never load
   external weight tensors during intake.
3. Determine IR/opset versions, input and output names with dtypes and shapes,
   dynamic-dimension state, op-type histogram, quantizable-op counts, an
   architecture guess, external-data state, measured model size, and
   deployment-target compatibility.
4. Write schema-valid `model_analysis.json` and show its summary.

AutoSearchPro requires a **float** input model. If the graph already contains
`QuantizeLinear`/`DequantizeLinear` or Quark custom-op nodes, record a
high-severity risk and stop — there is nothing to search over.

#### Checkpoint 1 — Confirm the model analysis

Ask the user to confirm or correct the model analysis.

Do not plan a search until the user confirms.

### Step 2 — Search plan

1. Follow `references/search-space.md` and use the confirmed analysis plus the
   user's priorities.
2. Select and explain the search space, the sampler, the trial budget, the
   quality metric or custom evaluator, the search direction, two-stage search,
   device placement for fast-finetune, the output and temp directories, and the
   study database and resume behaviour.
3. Treat preset names, sampler names, metric names, and search-space keys as
   version-dependent. Resolve them against the installed package rather than
   against any list written here.
4. **Compute the effective trial count before showing it.** The requested budget
   is not necessarily the budget that runs: AutoSearchPro silently clamps it
   against the discrete size of the search space. Report the clamped number, and
   the separate grid stage that two-stage search adds. The reference explains
   how to compute both.
5. Choose the calibration reader strategy, and a separate evaluation slice or an
   explicit decision to reuse calibration data for scoring.
6. Show a decision table with the estimated trial count, disk cost, and device
   placement. Write schema-valid `search_plan.json` and set
   `requires_confirmation: true` until approved.

#### Checkpoint 2 — Confirm the search plan

Ask the user to confirm or adjust the complete plan, including the budget and
the disk estimate.

After confirmation, update `requires_confirmation` to `false`. If the user
changes a decision, rewrite and revalidate the plan before continuing.

### Step 3 — Script, manifest, and execution confirmation

This workflow executes through a generated standalone Python script that imports
from `quark.onnx`. Follow `references/execution.md` for the script structure,
the configuration keys, the data reader requirements, and device gating.

A `quark-cli onnx-autosearch` subcommand exists, but it drives the older
`AutoSearch` API with a hard-coded four-point grid and cannot express any of
this skill's decisions. `references/execution.md` records why it is not used.
Do not emit it, and do not import either implementation module directly.

1. Write the script at a path inside the user's working directory, named after
   the model. Never write into an installed package, a Quark source checkout, or
   anything under `examples/` or `tutorials/`.
2. Print the **full** script body back to the user. Never say "generated a
   script" without showing it.
3. Resolve the input model, calibration data, output directory, and temp
   directory to absolute paths, then quote all user-controlled values.
4. Build the command as `python3 "<ABSOLUTE_SCRIPT_PATH>"`, optionally teeing to
   a log file inside the output directory.

Confirm the environment before showing the command, using
`references/environment.md`. A missing `optuna`, a second conflicting
`onnxruntime` variant, an absent execution provider, a failed custom-ops
compile, or insufficient free disk should surface here, not after the execution
gate.

Write `run_manifest.yaml` with:

- `workflow: quark-onnx-autosearch-pro`
- input, calibration, output, and temp paths;
- the generated script path;
- the search space source, sampler, effective trial count, and metric;
- all four checkpoint reasons;
- an analyze step producing `model_analysis.json`;
- a plan step producing `search_plan.json`;
- a generate step producing `run_manifest.yaml` and the script;
- a run step containing the exact command and expected output files.

Show the full command, the destination, the estimated wall-clock and disk cost,
the device placement, and the expected outputs.

#### Checkpoint 3 — Approve execution

Ask: "Shall I run this exact command?"

This is the execution gate. Do not create directories, run any trial, change the
environment, or start the search without explicit approval such as "yes", "run
it", or "execute". A prior plan confirmation is not execution approval. State
the expected duration and disk usage in the same message as the question — a
search that runs for hours must be an informed choice.

### Step 4 — Execute and verify

Only after Checkpoint 3 approval:

1. Create the output and temp directories if needed.
2. Run the exact confirmed command and stream the log.
3. Monitor per-trial output. On failure, stop; collect the command, exit status,
   full error, the trial index it failed on, versions, execution providers, and
   resource state, then use `references/troubleshooting.md`. Never retry
   blindly, and never silently fall back to a different device or provider.
4. On success, inspect the output directory and report the files that actually
   exist: the number of trial models written, the best configuration, the best
   metric value, the study database when one was produced, and the plot pages
   when requested. Read the best configuration from the artifact rather than
   from the log when the artifact exists.
5. Update `run_manifest.yaml` with the observed status and outputs without
   changing the recorded command.

#### Checkpoint 4 — Accept the verified result

Present the verified result and ask the user to accept it or request a bounded
follow-up. Offer the natural next steps: quantize once with the winning
configuration, narrow the space around the winning region and resume the study,
or delete the losing trial models to reclaim disk.

Do not claim success from exit status alone. If the expected artifacts are
absent, report a partial result and preserve diagnostics.

## Recovery

- Missing or invalid artifact: regenerate it from the corresponding local
  reference and validate it against the local schema; do not invent fields
  around a validation error.
- Intake uncertainty: mark `analysis_status` as `partial`, record a risk, and
  ask for the missing fact. Do not load external weight data merely to fill
  metadata.
- Already-quantized input: stop. A search needs a float model; offer to remove
  existing quantization nodes on a copy, or to search over a different file.
- `optuna` missing: stop before writing the script and ask to install it. There
  is no fallback search backend, and the failure it produces mid-run is
  misleading.
- Unknown preset or sampler name: report the installed evidence and ask which to
  use. Do not patch the installed package.
- Budget clamped below what the user asked for: surface it at Checkpoint 2 and
  offer either a wider space or the smaller honest number. Do not let the clamp
  happen silently at run time.
- Disk exhaustion mid-search: the study database makes the run resumable. Stop,
  report how many trials completed, free space or lower the budget, and return
  to Checkpoint 3 with the resume behaviour stated explicitly.
- OOM or device failure during fast finetune: retain the failed manifest and
  propose the smallest plan change — a narrower iteration range, a smaller data
  size or batch, or moving optimization to CPU. Return to Checkpoint 2.
- Execution-provider gap: surface it with evidence from
  `references/environment.md` and get confirmation before any package change.
  Never quietly degrade a requested GPU run to CPU.
- User changes intent: return to the earliest affected checkpoint and preserve
  still-valid artifacts. Never bypass the execution confirmation.
