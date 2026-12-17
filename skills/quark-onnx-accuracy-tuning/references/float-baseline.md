# Making the float number trustworthy

Use this reference in Step 2. Every accuracy drop the search reports is measured
against the float number. If that number is wrong, or is measured differently
from the quantized models, the search optimizes noise and the "best config" is
arbitrary.

The float number is trustworthy when it is:

- **correct**, meaning it matches a known reference;
- **measured the same way** the quantized models will be;
- **precise enough** to resolve the differences the user cares about.

## What `check_baseline.py` verifies

| Check | How | Blocks the run when |
|---|---|---|
| Reader contract | One full pass over a fresh reader against the graph inputs | names, dtype or shape mismatch; no data |
| Calibration/evaluation overlap | `calib_sample_ids()` ∩ `eval_sample_ids()`, when both hooks exist | any overlap |
| Determinism | The float model scored `--runs` times (default 2) | the runs differ |
| Reference | \|float − reference\| ≤ max(2·SE, `reference_tolerance`) | outside the tolerance |
| User's quantized model | Re-scored here and compared with the reported number | it does not reproduce |
| Noise floor | `SE = √(p(1−p)/n)` for `percent`/`fraction` metrics | never; a warning when the target is below 2·SE |

`baseline.json` records the result, `trusted` is true only when nothing blocked,
and `run_tuning.py` refuses to start unless the baseline is trusted or the user
accepted it explicitly at Checkpoint 2 (`baseline_accepted: true` in the plan).
Record the reason for the acceptance in the conversation and in the plan.

## What the script cannot verify: ask

These need the user's knowledge. Raise each one at Checkpoint 1 or 2, briefly.

1. **Is the `.onnx` faithful to its source model?** If it was exported from
   PyTorch or TensorFlow, the same real inputs through both should agree to about
   1e-4 (max abs difference, cosine ≈ 1). The usual export bugs are training-mode
   BatchNorm/Dropout, opset-specific op behaviour, and dynamic-axis handling. If
   the user has never compared, suggest they do; a broken export reproduces no
   published number.
2. **Is the reference number comparable?** Same dataset split, same preprocessing,
   same metric definition (top-1 versus top-5, mAP@0.5 versus mAP@0.5:0.95). A
   published number on 50k images and a measurement on a 1k subset differ by
   sampling noise; the tolerance accounts for that only for proportion metrics.
3. **Is preprocessing shared, not re-implemented?** See `user-contract.md`. The
   reader and the evaluator should import the same function the deployed
   pipeline uses.
4. **Are the post-processing thresholds fixed?** A detection confidence or NMS
   threshold tuned on the float model's score distribution can need retuning
   after quantization. Freeze it for the search, and record its value.
5. **Which execution provider is the reference?** CPU is the safest. CUDA/ROCm
   providers shift numbers slightly. Use one provider for every model.

## When the float number does not reproduce

Do not start tuning. In order of likelihood:

1. Preprocessing differs from what the model was trained with: colour order
   (`cv2.imread` returns BGR), normalization constants and order, resize and
   crop, layout, letterbox versus stretch.
2. The label mapping is wrong: class-index order, background class offset,
   1-based versus 0-based indices.
3. Post-processing differs: thresholds, NMS settings, box format.
4. The evaluation subset is unrepresentative, or too small for the claimed
   tolerance.
5. The export is broken (item 1 above).

Fix, re-run Step 2, and only then continue. If the user decides to proceed with
an unverified number, say plainly that every reported drop inherits that
uncertainty, and set `baseline_accepted: true`.

## The user's existing quantized model

If the user supplied one, Step 2 also re-scores it. It is the bar the tuned
result has to beat, and a cheap end-to-end test of the harness: if it does not
reproduce the user's reported accuracy, the two harnesses differ, and that
difference has to be resolved before any tuning result means anything. If it
already meets the target, say so before searching.
