---
name: quark-torch-llm-ptq
description: >
  Runs an end-to-end AMD Quark post-training quantization workflow for PyTorch
  / Hugging Face LLMs: inspect a Hub or local model, choose a quantization
  plan, create reproducible artifacts, request execution approval, produce a
  quantized model, and validate the output. Applies to Llama, Qwen, Mistral,
  and similar transformer LLM requests involving FP8, INT4, or another Quark
  scheme. Quantizes file2file, shard by shard without loading the model, when
  the plan allows it; use for "run file2file quantization" or a file2file run
  that fails. Also use to write or fix an AMD Quark algorithm config such as
  AWQConfig or GPTQConfig, to register an LLMTemplate for an unsupported
  architecture, to validate a Quark-quantized checkpoint ("are the excluded
  layers byte-identical", "did quantization change my config.json"), and for
  read-only questions such as "can Quark quantize this model" or "analyze this
  checkpoint first". Does not evaluate accuracy or throughput, and does not
  handle .onnx models or ONNX PTQ.
---

# Quark Torch PTQ

## Purpose

Take a PyTorch / Hugging Face LLM from model identification through a confirmed
AMD Quark quantization run and a validated output. Perform intake, planning,
manifest generation, execution, and output validation as one self-contained
workflow.

The workflow has two execution flows and chooses one while planning:

- **file2file** quantizes the safetensors shards one at a time and never loads
  the model. It is the first choice whenever the plan needs no calibration and
  file2file is confirmed to write a loadable export for the plan's schemes.
- **Standard PTQ** loads the model, calibrates on a dataset, and exports,
  through `quark-cli torch-llm-ptq`. Use it when file2file cannot deliver the
  plan.

Algorithm configs and templates for architectures Quark does not support yet
are written while planning, or on their own when that is all the user asks for.
The output validation also runs on its own, against a quantized checkpoint that
already exists.

This skill stops at the validated quantized model. It does not accept `.onnx`
model input, train or fine-tune a model, or modify Quark package/source files.

## Prerequisites

- Python 3.11 to 3.14, accelerator-matched PyTorch 2.2 or newer, and
  `amd-quark`. Standard PTQ also needs `amd-quark[cli]` and `datasets`;
  file2file also needs `safetensors`. Validating a checkpoint needs only
  Python.
- The required ROCm version and GPU architecture depend on the PyTorch build
  and the selected scheme; verify support for the confirmed plan. No container
  image is required. When running in one, record its image name or digest when
  available and verify GPU device access.
- [`scripts/check_environment.py`](scripts/check_environment.py) reports the
  environment in one read-only run: package versions, the accelerator runtime,
  each visible device with its free memory and its architecture (`gfx...` on
  AMD), and the variables that change device visibility, architecture, memory
  allocation, or what Quark accepts, such as `HIP_VISIBLE_DEVICES` and
  `QUARK_UNFUSED_MOE_ALGO`, with the host kernel and driver. Record what it
  prints in the manifest, preserve those variables, and put any required
  change to them into the confirmed plan.

## Inputs

- Model source: a Hugging Face repository ID or local model directory.
- Output directory.
- Quantization intent: requested precision/scheme, target hardware, accuracy
  priority, and optional calibration settings.
- Optional flow preference: a request for file2file, or for the
  `quark-cli torch-llm-ptq` command, decides the execution flow.
- Optional environment facts: Python, PyTorch, accelerator, available memory,
  installed `amd-quark`, and Transformers versions.

Do not require pre-existing workflow artifacts. Create all artifacts in the
user's working directory by following this skill's local references. Their
commands run the scripts in this skill's `scripts/` directory; `SKILL_DIR` in
those commands is the directory that holds this file together with
`references/` and `scripts/`.

| Reference | Read it for | Scripts |
|---|---|---|
| [`references/model-intake.md`](references/model-intake.md) | Step 1 | [`inspect_checkpoint.py`](scripts/inspect_checkpoint.py), [`quark_support.py`](scripts/quark_support.py) |
| [`references/quant-plan.md`](references/quant-plan.md) | Step 2 | [`quark_support.py`](scripts/quark_support.py), [`check_file2file_scheme.py`](scripts/check_file2file_scheme.py) |
| [`references/algo-config.md`](references/algo-config.md) | A custom algorithm config or a model template | |
| [`references/file2file.md`](references/file2file.md) | The file2file flow in Steps 3 and 4 | [`build_linked_input.py`](scripts/build_linked_input.py), [`check_file2file_output.py`](scripts/check_file2file_output.py) |
| [`references/recipe-command.md`](references/recipe-command.md) | The `quark-cli torch-llm-ptq <recipe>` recipe of the model type (`llama`, ...), in the standard flow of Steps 2 to 4 | |
| [`references/result-validation.md`](references/result-validation.md) | Validation, in Step 4 or on its own | [`run_validation.py`](scripts/run_validation.py), [`quant_validation.py`](scripts/quant_validation.py) |
| [`references/environment.md`](references/environment.md) | The environment, at intake and before Checkpoint 3 | [`check_environment.py`](scripts/check_environment.py) |
| [`references/troubleshooting.md`](references/troubleshooting.md) | A failed command | |

## Outputs

Produce these four artifacts before, during, or after execution:

1. `model_analysis.json`, validated against
   [`references/contracts/model_analysis.schema.json`](references/contracts/model_analysis.schema.json).
2. `quant_plan.json`, validated against
   [`references/contracts/quant_plan.schema.json`](references/contracts/quant_plan.schema.json).
3. `run_manifest.yaml`, validated against
   [`references/contracts/run_manifest.schema.json`](references/contracts/run_manifest.schema.json).
4. `validation_report.json`, validated against
   [`references/contracts/validation_report.schema.json`](references/contracts/validation_report.schema.json),
   with its readable form `validation_report.md`.

Validate each artifact when it is written and after every change to it, with
[`scripts/validate_artifact.py`](scripts/validate_artifact.py), which picks the
contract by the file name:

```bash
python3 "$SKILL_DIR/scripts/validate_artifact.py" model_analysis.json
```

Never install a package to validate an artifact.

A file2file plan also produces the script `run_file2file.py`, and a plan with a
custom template or algorithm config for the CLI produces
`custom_template.json`, a CLI input that the CLI itself validates. Both go in
the user's working directory, beside the artifacts.

The quantized model and its configuration/tokenizer files are written under the
confirmed output directory. Record actual files and the final status in the
manifest.

## Interaction Flow

For a quantization request, always complete the following four steps in order.
Show concrete facts, artifacts, and commands. Stop at every checkpoint and wait
for the user.

Four kinds of request do not run all four steps:

- A request only to check whether Quark supports a model, or to analyze it
  before deciding, runs Step 1 alone and ends at Checkpoint 1. Intake needs only
  `transformers`, plus `amd-quark` to verify template support. Do not ask for an
  output directory or a scheme; continue to Step 2 only if the user then asks to
  quantize.
- A request only for an algorithm config or a model template follows
  `references/algo-config.md`: hand over the config with how it plugs in, and
  stop. It runs no quantization and writes no workflow artifact.
- A request only to validate a quantized checkpoint that already exists follows
  `references/result-validation.md`: it is read-only, needs no plan or
  manifest, and writes the validation report.
- A question about file2file itself, or a file2file run that already failed, is
  answered from `references/file2file.md` and `references/troubleshooting.md`
  with read-only inspection. Resume the workflow at the checkpoint the answer
  affects.

For all four steps on one model, see the worked FP8 run for Qwen3-8B in
[`references/example-fp8-qwen3-8b.md`](references/example-fp8-qwen3-8b.md).

### Step 1 — Model intake

1. Confirm whether the model source is local or remote. For a local source,
   resolve it to an absolute path and verify that the directory and
   `config.json` exist. For a remote source, preserve the repository ID.
2. Follow `references/model-intake.md`. Read configuration and, for a local
   checkpoint, safetensors headers only; do not load model weights during
   intake.
3. Determine `model_type`, architecture/loading hints, hidden-layer facts,
   multimodal or MoE signals, default exclusions, compatibility risks, a
   defensible estimate of quantizable linear layers, and the checkpoint facts
   the plan needs to choose the execution flow.
4. Write schema-valid `model_analysis.json` and show its summary.

#### Checkpoint 1 — Confirm the model analysis

Ask the user to confirm or correct the model analysis.

Do not plan quantization until the user confirms.

### Step 2 — Quantization plan

1. Follow `references/quant-plan.md` and use the confirmed analysis plus the
   user's priorities.
2. Decide the execution flow first and record it as `quant_flow`: `file2file`
   when the plan needs no calibration and the scheme check confirms that
   file2file writes a loadable export for every scheme of the plan, `standard`
   otherwise. A request that names a flow decides it, unless that flow cannot
   deliver the plan; then say why and offer the alternatives. State the
   evidence for the choice.
3. Select and explain the global scheme, optional KV-cache scheme, per-pattern
   overrides, exclusions, algorithms, and, for standard PTQ, calibration data.
4. For the standard flow, choose the command form. When the installed Quark has
   a recipe for the model type (`quark-cli torch-llm-ptq <recipe>`, named after
   `model_type`: `llama` for Llama models), use it as
   `references/recipe-command.md` describes, and plan within what the recipe
   reports it supports: the flat command may refuse that model type. Otherwise
   use the flat command below.
5. When the plan needs a custom algorithm config, or the `model_type` has no
   template, write it with `references/algo-config.md` and show it with the
   plan. For file2file it enters the script, which is written in Step 3.
6. Treat scheme, algorithm, and model-template support as version-dependent.
   Use the current installed Quark API or the flat command's help when a choice
   needs verification: `quark-cli torch-llm-ptq --help`, or
   `quark-cli torch-llm-ptq --model_dir <MODEL> --help` when that help lists
   recipes. Do not rely on historical list sizes.
7. Show a decision table, including the flow and, for the standard flow, the
   command form, write schema-valid `quant_plan.json`, and set
   `requires_confirmation: true` until approved.

#### Checkpoint 2 — Confirm the quantization plan

Ask the user to confirm or adjust the complete plan. Ask here for the output
directory, and for the runtime that will load the model, when the request gave
neither.

Do not write `run_manifest.yaml`, `run_file2file.py`, or build the quantization
command until the user confirms. For a file2file plan, say that Step 3 writes
`run_file2file.py`: confirming the plan approves writing the script, not
running it.

After confirmation, update `requires_confirmation` to `false`. If the user
changes a decision, rewrite and revalidate the plan before continuing.

### Step 3 — Manifest and execution confirmation

Build the command for the confirmed `quant_flow`. Do not change the flow here;
a different flow is a plan change and returns to Checkpoint 2.

#### Standard PTQ command

Use the public `quark-cli torch-llm-ptq` command, whose dependencies
`amd-quark[cli]` installs. Do not import its implementation module directly or
locate, copy, generate, or patch another PTQ runner.

For the recipe form, build and preview the command as
`references/recipe-command.md` describes. For the flat form, build an
argument-array-safe command equivalent to:

```bash
quark-cli torch-llm-ptq \
  --model_dir "<MODEL_OR_ABSOLUTE_LOCAL_PATH>" \
  --output_dir "<ABSOLUTE_OUTPUT_PATH>" \
  --quant_scheme "<SCHEME>" \
  --num_calib_data "<N>" \
  --seq_len "<LENGTH>" \
  --device cuda \
  --no_trust_remote_code
```

Add only confirmed options:

- `--dataset <NAME>` and `--batch_size <N>` when the plan changed them from the
  CLI defaults.
- `--kv_cache_dtype <SCHEME>` for confirmed KV-cache quantization.
- One `--layer_quant_scheme <PATTERN> <SCHEME>` per override.
- `--quant_algo <comma-separated-list>` when required.
- `--template_file <ABSOLUTE_PATH>` for a confirmed `custom_template.json`.
- `--exclude_layers <patterns...>` only when overriding template defaults.
- `--multi_device` when its constraints are understood.
- `--no_trust_remote_code` unless the user explicitly accepts executing remote
  model code. The CLI trusts remote code when this flag is omitted.
- `--skip_evaluation` when the requested scope ends strictly at model output.
- `--evaluation_dataset <NAME>` when evaluation is requested with a
  non-default CLI-supported dataset.

Resolve local model and output directories to absolute paths, then quote all
user-controlled paths and values. On ROCm, `--device cuda` is still the PyTorch
device spelling; use `HIP_VISIBLE_DEVICES` to pin a GPU when needed. Resolve
`quark-cli` from the same Python environment that provides `amd-quark`.

#### file2file commands

Follow `references/file2file.md`. Write `run_file2file.py` from its template,
with every plan decision fixed in the script body, and show the whole script.
It calls only the public `quark.torch` API; never copy or patch a Quark example
script. Build the commands that reference gives, on absolute paths: the
minimum input, the minimum-scale experiment and its checks, then the full run
and its checks. A Hub source and a source directory with subdirectories each
add a step, described there.

Three rules hold for every file2file run:

- The minimum-scale experiment is a gate: the full run starts only after the
  experiment's output validates.
- file2file deletes an existing output directory before it writes. Require a
  new directory and say this with the command.
- file2file can end normally without writing anything. Never take its exit
  status or its last log line as proof of output.

#### Manifest

Write `run_manifest.yaml` with:

- `workflow: quark-torch-ptq` and the confirmed `quant_flow`;
- input and output paths;
- all four checkpoints, each with its `id` and the `reason` it exists, that
  is, what the user confirms there;
- an analyze step producing `model_analysis.json`;
- a plan step producing `quant_plan.json`;
- a generate step producing `run_manifest.yaml` and, for file2file,
  `run_file2file.py`;
- for standard PTQ, a run step containing the exact command and expected output
  directory, and for the recipe form the dry-run answer
  (`references/recipe-command.md`), then a validate step for the output;
- for file2file, a generate step that builds the minimum input, a run step for
  the minimum-scale experiment, a validate step for its output, then a run step
  for the full checkpoint and a validate step for the final output, each with
  its exact command. A Hub source adds a generate step for the download, first,
  and a source with subdirectories adds one for the linked full input. For a
  Hub source, write the steps that depend on the download once it is done.

A step carries one command, so a validation of several commands takes one
validate step for each. The dry run of the recipe form is not a step: the one
run step holds the command to approve, and the dry-run answer goes into it.
Quote every string that contains a colon followed by a space, or a space
followed by `#`; otherwise YAML reads it as a mapping or cuts it at the comment.

Confirm the environment before showing the command, using
`references/environment.md`. A missing package or an accelerator-mismatched
PyTorch build should surface here, not after the execution gate.

Show the full command or commands, the generated files, destination, estimated
resource needs, remote-code choice, and expected outputs. For the recipe form, also show the environment
it runs in and whether its first run builds it (`references/recipe-command.md`).

#### Checkpoint 3 — Approve execution

Ask: “Shall I run this exact command?” For file2file, ask about the commands as
one sequence: the minimum input, the experiment and its validation, then the
full run and its validation. A Hub source needs its download approved first,
on its own, because the other commands depend on what the download holds.

This is the execution gate. Do not create the output directory or the minimum
input, download model weights, change the environment, run a generated script,
or run PTQ without explicit approval such as “yes”, “run it”, or “execute”. A
prior plan confirmation is not execution approval.

### Step 4 — Execute and verify

Only after Checkpoint 3 approval:

1. For standard PTQ, create the output directory if needed. file2file creates
   its own.
2. Run the exact confirmed command. For the recipe form, follow its progress
   events and read its JSON result and exit code as
   `references/recipe-command.md` describes. For file2file, build the minimum
   input, run the experiment, and validate its output with the checks in
   `references/file2file.md`; start the full run only when they pass. After
   each run, confirm that the output directory exists and holds the shards.
3. Monitor progress: the recipe's events, or the command's output. On failure,
   stop; collect the command, exit status, full error, versions, and resource
   state, then use `references/troubleshooting.md`. Never retry blindly.
4. On success, inspect the output directory and report actual model shards,
   configuration/tokenizer files, size, format, and any requested metrics.
5. Validate the output with `references/result-validation.md`: the self-test,
   then the four checks, cheapest first. For file2file, run the structural
   checks before them. Write `validation_report.md` and
   `validation_report.json`, and report each check as passed, failed, or
   skipped.
6. Update `run_manifest.yaml` with the observed status and outputs without
   changing the recorded command. For the recipe form, also record the CLI's
   JSON answer and run directory in the run step.

#### Checkpoint 4 — Accept the verified result

Present the verified result with its validation report and ask the user to
accept it or request a bounded follow-up.

Do not claim success from exit status alone. If expected files are absent or a
check failed for a reason the plan does not explain, report a partial/failed
result and preserve diagnostics. A skipped check is not a passed one.

## Recovery

On any failure, stop and follow `references/troubleshooting.md`: collect the
evidence, name the cause, and propose the smallest bounded change. Never retry
blindly, and keep the failed manifest and logs.

- An artifact is missing or invalid: regenerate it from its reference and
  validate it against the local schema; do not invent fields around a
  validation error.
- The fix changes a plan decision, such as the scheme, the flow, the
  algorithm, the exclusions, the calibration settings, or the devices: return
  to Checkpoint 2, even when the earlier checkpoints were approved in advance.
  A failure that suggests the other flow, such as running out of memory while
  the model loads, is such a change.
- The fix changes a package, the environment, or the command: get
  confirmation, then return to Checkpoint 3 with the newly recorded command.
- The user changes intent: return to the earliest affected checkpoint and
  preserve still-valid artifacts.

Never bypass the execution confirmation, patch the installed Quark or its CLI,
edit a Quark source checkout, or rename tensors in the source checkpoint.
