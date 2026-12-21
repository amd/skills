---
name: quark-onnx-accuracy-tuning
description: >
  Recover or tune the task accuracy of an AMD Quark ONNX quantization with the
  user's own evaluation: the user brings a float .onnx, a labelled dataset, and
  their own evaluator or metric script (top-1, mAP, mIoU, F1, ...). Reproduces the
  float accuracy first, builds a search space (data types, calibration,
  graph-preparation and decode-tail exclusion suggestions), quantizes and scores
  each valid, unique config cheapest-first with early stop at an accuracy target,
  optionally fine-tunes the winner with AutoSearchPro, and delivers the tuned
  .onnx, a reproduce script, and a log of every config and its accuracy. Use when
  a Quark-quantized .onnx lost accuracy on the user's metric, or the user wants a
  config that meets an accuracy target measured by their own evaluator. Not for
  letting Quark sweep or auto-search settings without the user's evaluator (use
  quark-onnx-autosearch-pro), not for a single fixed-config PTQ run, and not for
  PyTorch / Hugging Face safetensors checkpoints.
---

# Quark ONNX Accuracy Tuning

## Purpose

Take a float `.onnx`, a dataset, and the user's own reader and evaluator to a
quantized model whose task accuracy is as close to the float model as the search
space allows, or that meets the user's target. Every config tried and its
accuracy are logged.

The workflow is ordered by cost-adjusted yield. The measurement is made
trustworthy first, then cheap configs run before expensive ones, and fine-tuning
comes last, if at all.

This skill does not accept PyTorch / Hugging Face checkpoints, does not
re-quantize an already-quantized graph, and never modifies Quark package or
source files.

## Inputs

Required:

- a **float** `.onnx` (absolute path, plus its external-data file if any);
- a dataset, with a calibration split and a **disjoint** evaluation split;
- a reader file defining `make_calib_reader()`, built on the user's own
  preprocessing;
- an evaluator file defining `evaluate(model_path) -> float`, plus the metric
  name, its direction, and its scale;
- the deployment target: `cpu`, `cuda`, `rocm`, `npu_cnn` or `npu_transformer`.

Asked for, optional:

- the reference float accuracy and its source (strongly advised);
- an accuracy target: an absolute value, a maximum drop (absolute or %), or
  none, meaning as close to float as possible;
- an existing quantized model, the script that produced it, and its reported
  accuracy.

The contract and templates are in
[`references/user-contract.md`](references/user-contract.md). If the user has no
evaluator, draft one with them from their inference code. Step 2 is its
acceptance test.

## Outputs

Everything lives in one work directory, `<workdir>`, in the user's workspace:

| Artifact | Schema |
|---|---|
| `model_facts.json` | [`model_facts`](references/contracts/model_facts.schema.json) |
| `tuning_plan.json` | [`tuning_plan`](references/contracts/tuning_plan.schema.json) |
| `baseline.json` | [`baseline`](references/contracts/baseline.schema.json) |
| `configs.json` | [`configs`](references/contracts/configs.schema.json) |
| `results.jsonl` (one line per config or trial) | [`result_record`](references/contracts/result_record.schema.json) |
| `tuning_log.md`: every config, its params, accuracy, Δ vs float, status | — |
| `best/<model>_quantized.onnx`: the tuned model | — |
| `best/reproduce_<model>.py`: standalone end-to-end script | — |
| `best/best_config.json`: selected config, accuracy, stop reasons | [`best_config`](references/contracts/best_config.schema.json) |

## Bundled scripts

Five scripts ship in this skill's `scripts/` directory. Set `SKILL_DIR` to the
directory containing this `SKILL.md`, and run them with the interpreter that has
`amd-quark` and the user's dependencies:

```bash
SKILL_DIR=<absolute path to this skill directory>
python3 "$SKILL_DIR/scripts/inspect_model.py" <model.onnx> --out <workdir>/model_facts.json
python3 "$SKILL_DIR/scripts/check_baseline.py" --plan <workdir>/tuning_plan.json
python3 "$SKILL_DIR/scripts/plan_configs.py"   --plan <workdir>/tuning_plan.json
python3 "$SKILL_DIR/scripts/run_tuning.py"     --plan <workdir>/tuning_plan.json [--resume] [--skip-stage2]
python3 "$SKILL_DIR/scripts/render_repro.py"   --plan <workdir>/tuning_plan.json
```

**Why scripts.** The loop needs things AutoSearchPro does not provide:

- a task-accuracy target with early stop;
- per-config failure isolation;
- de-duplication;
- resume of stage 1;
- a per-config accuracy log.

`quark-cli onnx-autosearch` drives the older v1 API. So the logic ships as
tested scripts, and every user-specific decision lives in `tuning_plan.json`,
which is shown in full before execution. The one generated file is the reproduce
script, written into the user's workspace.

Never write into an installed package, a Quark source checkout, `examples/`, or
`tutorials/`.

## Interaction Flow

Always complete the four steps in order. Show concrete facts, artifact contents
and exact commands. Stop at every checkpoint and wait for the user.

### Step 1 — Inputs and intake

When inputs are missing, reply with a short checklist of them and wait. Put
these two asks first when they apply:

- calibration samples that do not occur in the evaluation set, when the user
  names only one dataset or split;
- a reader that imports the evaluator's preprocessing, when there is no reader.

Then say that the float metric is re-measured with the user's evaluator before
any config is tried. Keep the search and execution outline for after intake.

1. Collect the inputs above. Resolve every path to an absolute path and confirm
   each file exists. Ask for anything missing; do not guess the metric, its
   direction, or the target.
2. Confirm the environment with
   [`references/environment.md`](references/environment.md). Two `onnxruntime`
   variants is a blocker.
3. Run `inspect_model.py`. It reads graph metadata only. If it reports the model
   as already quantized, stop: tuning needs the float model.
4. Read the user's reader and evaluator. Check them against
   `references/user-contract.md`:
   - Is the preprocessing imported, not re-implemented?
   - Is there one evaluation harness for every model?
   - Is the evaluation deterministic?
   - Are the post-processing thresholds frozen?

   Ask about anything that looks off.
5. If an existing quantized model was supplied, read its script and translate its
   config into params form (`user_baseline.params`).
6. Write `tuning_plan.json` with the inputs (`requires_confirmation: true`), and
   show the model facts and the exact baseline command.

#### Checkpoint 1 — Confirm the inputs and approve the baseline run

Ask the user to confirm the facts. Then ask: "Shall I run this exact baseline
command?" It executes the user's evaluator on the float model (twice) and, if
supplied, on their quantized model. State the expected time. Run nothing before
approval.

### Step 2 — Reproduce the float accuracy

Follow [`references/float-baseline.md`](references/float-baseline.md).

1. Run `check_baseline.py`. It checks:
   - the reader contract;
   - calibration/evaluation overlap;
   - determinism;
   - the reference within max(2·SE, tolerance);
   - the user's quantized model against its reported number.

   It also normalizes the target to an absolute threshold.
2. Show `baseline.json` in full: the float metric, the runs, the reference
   comparison, SE, any warnings, and the threshold.
3. If it is NOT TRUSTED, diagnose with `float-baseline.md` and fix with the user.
   Do not tune on an unverified number. Ask the user about what the script cannot
   check: export parity with the source framework, whether the reference is
   comparable, and the execution provider.

#### Checkpoint 2 — Accept the float baseline

Ask the user to accept the float baseline. This is a hard gate: no search plan
until the float number is trusted. If the user knowingly accepts an unverified
baseline, set `baseline_accepted: true` and record why. If the user's existing
model already meets the target, say so and ask whether to continue.

### Step 3 — Search space and run plan

Follow [`references/search-space.md`](references/search-space.md).

1. **Data types (3.2.1).** Propose candidate activation/weight pairs for the
   deployment target, checked against the installed spec classes. Confirm which
   pairs the user's compiler or runtime accepts.
2. **Suggestions (3.2.2).** Map every `model_facts.json` trigger to a suggestion
   with its reason and reference section:
   - [`references/graph-preparation.md`](references/graph-preparation.md) for
     fusion, alignment, QDQ removal and layout;
   - [`references/subgraph-exclusion.md`](references/subgraph-exclusion.md) for
     the decode tail.

   Add the calibration, symmetry and granularity dimensions. An accepted
   suggestion becomes a dimension with the current behaviour first. Record every
   suggestion, accepted or not.
3. **Fine-tuning (optional).** If the user wants AdaRound/AdaQuant, add the
   fine-tune block and `finetune.n_trials`. Gate the devices on the environment,
   and confirm `optuna` and `torch` are present
   ([`references/stage2-finetune.md`](references/stage2-finetune.md)).
4. **Enumerate, validate, de-duplicate (3.2.3, 3.2.4).** Run `plan_configs.py`.
   No quantization runs. Show:
   - "N enumerated → I invalid → D duplicates → M to run";
   - every invalid config with its reason;
   - every duplicate with "differs only in" (rules:
     [`references/dedupe-rules.md`](references/dedupe-rules.md));
   - the axis multipliers;
   - the run order, which is cheapest deployment first;
   - the time and disk estimates.

   If `dedupe_mode` is `exact`, say so.
5. Let the user trim axes, reorder (`order.manual` / `order.dtype_rank`), or
   change the target. Then re-run `plan_configs.py`.
6. Set `requires_confirmation: false` only after Checkpoint 3 approval.

#### Checkpoint 3 — Approve execution

Show the complete `tuning_plan.json`, the run order, the exact command, the work
directory, the provisional duration and the disk estimate in one message. Ask:
"Shall I run this exact command?"

This is the execution gate. Do not create directories, quantize, run trials, or
change the environment without explicit approval such as "yes" or "run it". A
prior plan confirmation is not execution approval.

### Step 4 — Execute, fine-tune, deliver

Only after Checkpoint 3 approval:

1. Run `run_tuning.py`, teeing output into `<workdir>/run.log`:
   - **Stage 1 (3.3)** quantizes and scores each config in run order. It records
     each one in `results.jsonl` and re-renders `tuning_log.md`. A failing config
     is recorded and the run continues. When `max_identical_failures` configs fail
     with the same error, the remaining configs sharing their settings are skipped;
     if they share no setting, the failure is systemic and the run stops. The run
     also stops at the first config that meets the target.
   - **Stage 2 (3.4)** runs only when the space has a fine-tune block and stage 1
     did not meet the target. It pins the stage-1 winner and runs AutoSearchPro's
     fine-tune search on the same evaluator, with the same early stop.
   - **Delivery (3.5, 2.1, 4)** picks the record with the smallest drop across
     both stages. It copies the model to `best/`, writes `best_config.json`, and
     renders `best/reproduce_<model>.py`.
2. Report progress from `results.jsonl` (i/N, latest metric, ETA). On a systemic
   stop or a crash, collect the failing records and use
   [`references/troubleshooting.md`](references/troubleshooting.md). Resume with
   `--resume`; never re-run blindly.
3. Verify the outputs exist, then report:
   - the selected config and its accuracy;
   - the drop and whether the target was met;
   - why each stage stopped;
   - how the result compares with the user's existing model, if one was given;
   - the paths of the model, the reproduce script and `tuning_log.md`.
4. Offer to run the reproduce script once, which re-quantizes and re-scores. A
   stage-1 winner must reproduce exactly. A stage-2 winner may differ slightly.

#### Checkpoint 4 — Accept the result

Present the verified result and ask the user to accept it or request a bounded
follow-up:

- narrow the space around the winner;
- add a dimension (for example A16W8, an exclusion, or fine-tuning);
- tighten the target;
- delete the trial models.

A follow-up returns to Step 3 with a new work directory, or with `--resume` if
the plan is unchanged.

Do not claim success from exit status alone. If the expected artifacts are
absent, report a partial result and keep the diagnostics.

## Ranking and stopping rules

- drop = float − quantized for higher-is-better metrics, and the reverse
  otherwise. The best config has the smallest drop; ties go to the earlier, cheaper
  config.
- A target is met when the quantized metric reaches the threshold derived from
  the plan's target and the Step 2 float metric. It is recomputed at run time, so a
  target changed at Checkpoint 3 applies. Differences smaller than about 2·SE
  (shown in the log) are within noise; say so when ranking near-ties.
- Fine-tuning can make accuracy worse. When it does, the stage-1 winner is
  delivered.

## Recovery

- Missing or invalid artifact: regenerate it with its script and validate it
  against its schema. Do not invent fields around a validation error.
- Already-quantized input: stop and ask for the float model.
- Float accuracy not reproduced: stay in Step 2. Every later number would
  inherit the error.
- User's quantized model not reproduced: reconcile the two harnesses before
  tuning.
- Invalid or unknown options: show the script's reason and suggested name, then
  fix the space. Never patch Quark to accept a config.
- Every config failed, or the run stopped as systemic: fix the shared cause (the
  reader, the model or the environment), then `--resume`.
- Stage-2 device unavailable: re-plan with `cpu` devices only with the user's
  agreement, and re-estimate the time.
- The installed AutoSearchPro changed the hook stage 2 overrides: run with
  `--skip-stage2`, report the version, and do not patch Quark.
- User changes intent: return to the earliest affected checkpoint and keep the
  still-valid artifacts. Never bypass the execution gate.

Worked example:
[`references/example-a8w8-resnet50.md`](references/example-a8w8-resnet50.md).

## Provenance

Maintainer record of the upstream code this skill relies on; the scripts
re-verify it at run time and degrade loudly when it moves:

- `quark/onnx/quantization/auto_search/` — search-space format,
  `generate_all_configs`, string maps, `AutoSearchPro` (stage 2)
- `quark/onnx/quantization/config/maps.py` — `_check_q_config`,
  `_map_q_config`, `QCONFIG_ALL_PARAMS`
- `quark/onnx/quantization/api.py` — `ModelQuantizer.quantize_model`
- `quark/onnx/calibration/` — `_CALIB_METHOD_DEFAULTS`, `CachedDataReader`
- `quark/onnx/utils/print_utils.py` — `_resolve_active_quantizer`, option consumers
- `quark/onnx/quantization/quant_utils.py` — `match_subgraphs`
- Tests: `test/test_for_onnx/test_skill_onnx_accuracy_tuning.py`
