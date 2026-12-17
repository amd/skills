---
name: quark-onnx-ptq
description: >
  Run an end-to-end AMD Quark post-training quantization workflow for ONNX
  models: inspect a `.onnx` graph, choose a quantization plan, create
  reproducible artifacts, request execution approval, and produce a quantized
  `.onnx`. Use for CNN, transformer, and detection models targeting CPU, CUDA,
  ROCm, or AMD NPU with XINT8, A8W8, A16W8, BF16, BFP16, MX/MXFP, or another
  Quark ONNX preset. Also use for read-only questions before quantizing, such
  as "can Quark quantize this .onnx", "what opset is this", "is my model
  NPU-compatible", or "does it already have QDQ nodes": it reads the graph
  without loading external weights and stops after the model analysis. Not for
  PyTorch / Hugging Face safetensors checkpoints.
---

# Quark ONNX PTQ

## Purpose

Take a `.onnx` model from graph inspection through confirmed AMD Quark PTQ to a
quantized `.onnx`. Perform intake, planning, manifest generation, execution, and
output verification as one self-contained workflow.

This skill stops at the quantized model, or at the model analysis for a
read-only check. It does not accept PyTorch / Hugging
Face checkpoints, train or fine-tune a model, run end-task accuracy benchmarks,
or modify Quark package/source files.

## Inputs

- Input model: an absolute or relative path to a `.onnx` file, plus its sibling
  external-weights file (usually `<name>.onnx_data`) when one exists.
- Output `.onnx` path.
- Calibration data: a folder of representative samples, a named dataset, or an
  explicit statement that the chosen preset needs no calibration.
- Quantization intent: requested preset/scheme, deployment target, accuracy
  priority, and optional calibration settings.
- Optional environment facts: Python, installed `onnxruntime` variant and
  available execution providers, `onnx` version, accelerator, available memory,
  installed `amd-quark`, and whether the ONNX custom-ops library compiled.

Do not require pre-existing workflow artifacts. Create all artifacts in the
user's working directory by following this skill's local references:

- [`references/model-intake.md`](references/model-intake.md)
- [`references/quant-plan.md`](references/quant-plan.md)
- [`references/execution-modes.md`](references/execution-modes.md)
- [`references/environment.md`](references/environment.md)
- [`references/troubleshooting.md`](references/troubleshooting.md)

Worked examples:
[`references/example-xint8-resnet50.md`](references/example-xint8-resnet50.md)
(CLI mode) and
[`references/example-xint8-yolov8n.md`](references/example-xint8-yolov8n.md)
(generated-script mode).

## Outputs

Produce these three artifacts before or during execution:

1. `model_analysis.json`, validated against
   [`references/contracts/model_analysis.schema.json`](references/contracts/model_analysis.schema.json).
2. `quant_plan.json`, validated against
   [`references/contracts/quant_plan.schema.json`](references/contracts/quant_plan.schema.json).
3. `run_manifest.yaml`, validated against
   [`references/contracts/run_manifest.schema.json`](references/contracts/run_manifest.schema.json).

The quantized model is written to the confirmed output path, alongside an
`.onnx_data` file when external data is enabled. In generated-script mode the
script itself is a fourth artifact. Record actual files and the final status in
the manifest.

## Interaction Flow

For a quantization request, always complete the following four steps in order.
Show concrete facts, artifacts, scripts, and commands. Stop at every checkpoint
and wait for the user.

A request only to check whether Quark can quantize a model, or to inspect it
before deciding, runs Step 1 alone and ends at Checkpoint 1. Intake needs only
`onnx`. Do not ask for an output path, calibration data, or a preset; continue
to Step 2 only if the user then asks to quantize.

### Step 1 — Model intake

1. Confirm the input path ends in `.onnx` and resolve it to an absolute path.
   Verify the file exists. If external data is referenced, verify the sibling
   file exists next to the `.onnx` and record that both must move together.
2. Follow `references/model-intake.md`. Read graph metadata only; never load
   external weight tensors during intake.
3. Determine IR/opset versions, producer, input and output names with dtypes and
   shapes, dynamic-dimension state, op-type histogram, quantizable-op counts, an
   architecture guess, external-data state, whether QDQ or Quark custom-op nodes
   are already present, and deployment-target compatibility.
4. Write schema-valid `model_analysis.json` and show its summary.

A model that already contains `QuantizeLinear`/`DequantizeLinear` or Quark
custom-op nodes must not be silently re-quantized. Record a high-severity risk
and stop for the user's decision.

#### Checkpoint 1 — Confirm the model analysis

Ask the user to confirm or correct the model analysis.

Do not plan quantization until the user confirms.

### Step 2 — Quantization plan

1. Follow `references/quant-plan.md` and use the confirmed analysis plus the
   user's priorities.
2. Select and explain the preset, calibration method, calibration data source
   and sample count, algorithms, node/subgraph exclusions, external-data
   setting, and deployment-target flags.
3. Treat preset, calibration-method, and algorithm support as version-dependent.
   Resolve names against the installed package or
   `quark-cli onnx-ptq --help` when a choice needs verification; do not rely on
   historical preset-list sizes.
4. Honour the hard deployment-target gates in the reference. An AMD NPU CNN
   target requires an `XINT8`-family preset with a power-of-two calibration
   method; do not silently substitute a preset the user did not ask for.
5. Show a decision table, write schema-valid `quant_plan.json`, and set
   `requires_confirmation: true` until approved.

#### Checkpoint 2 — Confirm the quantization plan

Ask the user to confirm or adjust the complete plan.

After confirmation, update `requires_confirmation` to `false`. If the user
changes a decision, rewrite and revalidate the plan before continuing.

### Step 3 — Execution mode, manifest, and execution confirmation

Choose the execution mode first, using `references/execution-modes.md`. Record
the chosen mode and the reason in the plan and the manifest.

- **CLI mode** — use the public `quark-cli onnx-ptq` command installed by
  `amd-quark[cli]` when the model and calibration data fit its built-in data
  readers. Do not import its implementation module directly, and do not copy,
  patch, or vendor another ONNX PTQ runner.
- **Generated-script mode** — write a standalone Python script in the user's
  working directory that imports from `quark.onnx`, when the calibration
  preprocessing, input arity, or execution-provider requirement is outside what
  the CLI expresses. Never edit anything inside an installed Quark package or a
  Quark source checkout to achieve this.

#### CLI mode

Build an argument-array-safe command equivalent to:

```bash
quark-cli onnx-ptq \
  --input_model_path "<ABSOLUTE_INPUT_ONNX>" \
  --output_model_path "<ABSOLUTE_OUTPUT_ONNX>" \
  --config "<PRESET>" \
  --calib_data_path "<ABSOLUTE_CALIB_DIR>" \
  --calib_image_dim "<PIXELS>" \
  --num_calib_data "<N>"
```

Add only confirmed options:

- `--calib_dataset_name <NAME>` instead of `--calib_data_path` for an ONNX LLM
  calibrated from a text dataset; it also requires `--hidden_size` and
  `--num_head` to match the model.
- `--model_name <TIMM_NAME>` when the model's preprocessing matches a named timm
  model rather than the default resize/center-crop/ImageNet normalization.
- `--calib_method <METHOD>` only when overriding the preset's own calibration
  method. Leave it unset for `XINT8`, whose default is already the required
  power-of-two method.
- `--cle`, `--adaround`, or `--adaquant` for confirmed algorithms, with
  `--learning_rate` and `--num_iters` when the defaults were changed.
- `--exclude_nodes "<A;B>"` and `--exclude_subgraphs "<...>"` for confirmed
  exclusions.
- `--save_as_external_data` when the output is expected to exceed 2 GB.
- `--include_sq` with `--sq_alpha`, `--use_gptq`, or `--include_rotation` with
  its rotation options, when the plan selected them.
- `--use_crypto` only when the user asked for in-memory encrypted quantization.

Omit every option the plan did not decide; each one changes the emitted
configuration.

#### Generated-script mode

Write the script at a path inside the user's working directory, print its
**full** body back to the user, and build the command as
`python3 "<ABSOLUTE_SCRIPT_PATH>"`. Never say "generated a script" without
showing it.

#### Both modes

Resolve the input model, calibration data, output model, and any script path to
absolute paths, then quote all user-controlled paths and values. Resolve
`quark-cli` or `python3` from the same Python environment that provides
`amd-quark` and `onnxruntime`.

Write `run_manifest.yaml` with:

- `workflow: quark-onnx-ptq`
- input and output paths, including the calibration data source;
- `execution_mode` and why it was chosen;
- all four checkpoint reasons;
- an analyze step producing `model_analysis.json`;
- a plan step producing `quant_plan.json`;
- a generate step producing `run_manifest.yaml`, plus the script in
  generated-script mode;
- a run step containing the exact command and expected output paths.

Confirm the environment before showing the command, using
`references/environment.md`. A missing package, a second conflicting
`onnxruntime` variant, an absent execution provider, or a failed custom-ops
compile should surface here, not after the execution gate.

Show the full command, the script body when one exists, the destination,
estimated resource needs, and expected outputs.

#### Checkpoint 3 — Approve execution

Ask: "Shall I run this exact command?"

This is the execution gate. Do not create the output directory, run
calibration, change the environment, or run PTQ without explicit approval such
as "yes", "run it", or "execute". A prior plan confirmation is not execution
approval.

### Step 4 — Execute and verify

Only after Checkpoint 3 approval:

1. Create the output directory if needed.
2. Run the exact confirmed command.
3. Monitor output. On failure, stop; collect the command, exit status, full
   error, versions, execution providers, and resource state, then use
   `references/troubleshooting.md`. Never retry blindly, and never silently
   fall back to a different execution provider or preset.
4. On success, inspect the output path and report the actual file names, sizes,
   whether an `.onnx_data` file was written, and the node/op changes that prove
   quantization happened.
5. Update `run_manifest.yaml` with the observed status and outputs without
   changing the recorded command.

#### Checkpoint 4 — Accept the verified result

Present the verified result and ask the user to accept it or request a bounded
follow-up.

Do not claim success from exit status alone. If the expected output file is
absent, or contains no quantization nodes, report a partial/failed result and
preserve diagnostics.

## Recovery

- Missing or invalid artifact: regenerate it from the corresponding local
  reference and validate it against the local schema; do not invent fields
  around a validation error.
- Intake uncertainty: mark `analysis_status` as `partial`, record a risk, and
  ask for the missing fact. Do not load external weight data merely to fill
  metadata.
- Already-quantized input: stop and offer to remove existing QDQ nodes on a
  copy, or to quantize a different file. Do not re-quantize in place.
- Unsupported preset, calibration method, or op for the chosen target: report
  the installed Quark evidence and ask whether to change the plan. Do not patch
  the installed CLI or package.
- Calibration cannot be expressed by the CLI's built-in readers: switch to
  generated-script mode, return to Checkpoint 3, and show the script.
- OOM or device failure: retain the failed manifest and propose the smallest
  plan change, such as fewer calibration samples, a smaller batch, or moving
  fast-finetune to CPU. Return to Checkpoint 2.
- Execution-provider gap: surface it with evidence from
  `references/environment.md` and get confirmation before any package change.
  Never quietly degrade a requested GPU run to CPU.
- Dependency or compatibility failure: show exact installed and required
  versions. Get confirmation before package changes, then return to
  Checkpoint 3 with a newly recorded command.
- User changes intent: return to the earliest affected checkpoint and preserve
  still-valid artifacts. Never bypass the execution confirmation.
