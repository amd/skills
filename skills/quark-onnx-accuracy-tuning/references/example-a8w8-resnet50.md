# Worked example: A8W8 ResNet50 on CPU, with fine-tuning and a follow-up

A real run of this workflow: the ONNX Model Zoo `resnet50-v1-12.onnx`, ImageNet
top-1, amd-quark 0.14, ONNX Runtime CPU, PyTorch on ROCm for fine-tuning. The
numbers are what the scripts printed. Two runs are shown, because the first one
surfaced a problem that the plan step now catches.

## Step 1 — Inputs and intake

- Reader (`reader.py`): 100 calibration images, the first 100 classes of a
  calibration split, preprocessed by a shared `imagenet_common.preprocess`
  (resize 256, centre crop 224, RGB, ImageNet mean/std, NCHW).
- Evaluator (`evaluate.py`): top-1 on 1,000 validation images, one per class,
  **choosing per class the first image that is not in the calibration split**.
  The calibration split had been drawn from the validation set; without this,
  the two would overlap. Both files define the id hooks, so Step 2 checks it.
- Metric `top1`, higher is better, scale `percent`, `eval_samples: 1000`.
- Reference: 74.93 (Model Zoo, 50k images). Target: drop ≤ 0.5. Deployment: `cpu`.

```text
$ python3 "$SKILL_DIR/scripts/inspect_model.py" resnet50-v1-12.onnx --out work/model_facts.json
  opsets {'ai.onnx': 12}, 175 nodes, 102.6 MB
  inputs  [('data', 'float32', ['N', 3, 224, 224])]
  compute ops {'Conv': 53, 'ConvTranspose': 0, 'Gemm': 1, 'MatMul': 0}, layout NCHW
  trigger batchnorm              x53   -> OptimizeModel
  trigger nchw_input             x1    -> ConvertNCHWToNHWC
  trigger dynamic_shapes         x1    -> FixShapes
```

No decode tail (a classifier ends in `Gemm`). The NCHW trigger was declined: the
target is CPU, not an NPU.

## Step 2 — Float baseline

```text
[1/5] reader contract against inputs [('data', 'float32', [None, 3, 224, 224])]
      100 samples; problems none
[2/5] calibration/evaluation overlap
      0 overlapping samples []
[3/5] float model x2
      run 1: 76.3 (21.37 s)
      run 2: 76.3 (18.0 s)
[4/5] reference accuracy
      76.3 vs reference 74.93: diff +1.37, tolerance 2.689468348949286
TRUSTED
```

The 1,000-image subset reads 1.37 points above the 50k-image reference, inside
2·SE (SE = 1.34 at n = 1,000). Reproduced. The same SE means a 0.5-point target
cannot really be resolved on this subset. Say so at Checkpoint 2; the user kept
the subset for speed, knowing that.

## Step 3 — Plan (first run)

Space: A8W8; activation MinMax/Percentile × symmetric/asymmetric; weight
per-tensor/per-channel; `OptimizeModel: [true]`; AdaRound block
(`num_iterations: [200, 500]`, `learning_rate: [0.01, 0.05]`, `cuda:0`,
`data_size: [100]`), `finetune.n_trials: 2`. Eight configs, run order per-tensor
first.

## Step 4 — Execute (first run)

```text
| # | ID   | Config                                  | top1 | Δ   | Status |
| 1 | c000 | act MinMax sym     | w Tensor          | 73.5 | 2.8 | ok |
| 2 | c002 | act Percentile sym | w Tensor          | 74.2 | 2.1 | ok |
| 3 | c004 | act MinMax asym    | w Tensor          | 73.0 | 3.3 | ok |
| 4 | c006 | act Percentile asym| w Tensor          | 73.1 | 3.2 | ok |
| 5 | c001 | act MinMax sym     | w Channel         |  —   |  —  | failed: Per-Channel support with QDQ format requires onnx opset version 13 or above. |
| 6 | c003 | ...                | w Channel         |  —   |  —  | failed: (same) |
| 7 | c005 | ...                | w Channel         |  —   |  —  | failed: (same) |
```

Each config took about 2.5 minutes, mostly evaluation: the QDQ model scored in
75-130 s on CPU, against about 20 s for the float model.

Stage 2 pinned `c002` and ran two AdaRound trials on the GPU, about 15 minutes
each: 74.5 (Δ 1.8) both times. TPE had sampled the same point twice. The
delivered model was the stage-2 trial, 74.5; the target was not met.

What this run taught, and what the skill does now:

- **The model is opset 12, and per-channel QDQ weights need opset 13.** The
  quantizer raises only mid-run. `plan_configs.py` now flags such configs as
  invalid before anything runs, with the fix: "per-channel weights need opset >=
  13, the model is opset 12: add ConvertOpsetVersion: [13]". `inspect_model.py`
  now emits an `opset_below_13` trigger.
- **Identical failures that share a setting are not systemic.** The run now
  skips the remaining configs that share the failing settings (here, per-channel
  weights) and carries on. It stops only when identical failures share nothing.
- **A re-sampled fine-tune point is no longer re-run.** It is recorded as
  `duplicate` and scored from the earlier trial.

## Follow-up run

Same plan, plus `ConvertOpsetVersion: [13]` (accepted suggestion) and a target
the user re-stated as drop ≤ 1.5. `plan_configs.py`:
`8 enumerated -> 0 invalid -> 0 duplicates -> 8 to run`.

```text
| # | ID   | Config                          | top1 | Δ   | Target met |
| 1 | c000 | act MinMax sym      | w Tensor  | 73.5 | 2.8 | no  |
| 2 | c002 | act Percentile sym  | w Tensor  | 74.2 | 2.1 | no  |
| 3 | c004 | act MinMax asym     | w Tensor  | 73.0 | 3.3 | no  |
| 4 | c006 | act Percentile asym | w Tensor  | 73.1 | 3.2 | no  |
| 5 | c001 | act MinMax sym      | w Channel | 75.2 | 1.1 | yes |
stage 1 stopped: target_met
stage 2 stopped: skipped_target_met
best: c001 (stage 1) 75.2 vs float 76.3, drop +1.1
```

Three configs were never run (early stop), and stage 2 was skipped because the
target was met. Per-tensor results were unchanged by the opset conversion.

```text
$ python3 work2/best/reproduce_resnet50-v1-12.py
quantized model: .../best/resnet50-v1-12_reproduced.onnx (46.7 s)
float     76.3   (logged 76.3)
quantized 75.2   (logged 75.2)
difference from the logged result: +0
```

## Reading the result

- Per-channel weights were the decisive dimension for this model: +1.0 point over
  the best per-tensor config. Activation symmetry cost more than the calibration
  method did.
- AdaRound on the best per-tensor config recovered 0.3 points for about
  15 minutes per trial. Per-channel weights recovered 1.0 point for one
  2.5-minute config. Cheap dimensions first.
- With SE ≈ 1.3 points, the gaps between the four per-tensor configs are within
  noise; the per-channel gain is not. Re-score the delivered model on the full
  50k set before quoting its accuracy outside this tuning run.
