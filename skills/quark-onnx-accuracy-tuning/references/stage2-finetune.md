# Stage 2: fine-tuning the stage-1 winner with AutoSearchPro

Use this reference in Step 3 when the space has a fine-tune block, and in Step 4
when stage 2 runs or fails.

## Provenance

Maintainer source paths (provenance, not runtime paths):

- `quark/onnx/quantization/auto_search/auto_search_pro.py`
  (`AutoSearchPro.__init__`, `run`, `_onnx_quantize_model`, `_cal_diff`)
- `optuna/study/_optimize.py` (how pruned and failed trials are handled)

## What runs

Stage 2 is AutoSearchPro's fine-tune search: an Optuna study over the
`algorithms` / `adaround_params` / `adaquant_params` block. The skill does not
call AutoSearchPro's own two-stage mode. Instead `scripts/tuning_lib/stage2.py`
drives it with:

| AutoSearchPro key | Value |
|---|---|
| `search_space` | the fine-tune block only |
| `two_stage_search` | `false` (stage 1 already ran, in this skill) |
| `search_algo` | `TPE` |
| `search_evaluator` | a wrapper around the user's `evaluate` |
| `direction` | `minimize` |
| `n_trials` | `finetune.n_trials` minus trials already recorded |
| `study_storage_db` / `load_study_if_exists` | `stage2.db` / `true` (resumable) |
| `output_dir` | `<workdir>/models/stage2` |

It runs only when the space has a fine-tune block, `finetune.n_trials > 0`,
stage 1 produced at least one score, and stage 1 did **not** already meet the
target.

## Why a subclass: four AutoSearchPro behaviours it fixes

`PinnedStage2` subclasses `AutoSearchPro` and overrides one method,
`_onnx_quantize_model(params, model_output)`. No library file is changed.

1. **The stage-1 winner is pinned whole.** AutoSearchPro's own hand-off between
   stages keeps only `str` and `dict` winner values. Booleans, lists and `None`
   (`FoldRelu`, `PercentileCandidates`, `exclude`, `OptimizeModel`…) silently
   revert to defaults. The override merges the complete winner into every trial
   and builds the config with the same builder as stage 1.
2. **A failing trial does not end the study.** A quantization or evaluation error
   is recorded, then raised as `optuna.TrialPruned`. Optuna marks the trial
   PRUNED and continues.
3. **The requested budget is honoured.** AutoSearchPro's budget clamp never
   detects continuous ranges nested inside a block, so a block of ranges is cut to
   a handful of trials. The subclass restores `n_trials` after construction when
   ranges are present. A purely discrete block keeps the clamp, which is then
   correct.
4. **The run stops on target.** AutoSearchPro has no target-based stop. The
   evaluator wrapper records the trial, then raises `TargetReached`. Optuna marks
   that trial FAIL and re-raises, and the caller treats it as success. The trial's
   model and parameters are already recorded. Expect a "Trial N failed …
   TargetReached" line in the AutoSearchPro log; it is the stop signal.

The override depends on the private method's name and signature. The script
checks both before starting and stops with a clear error if they changed.

## The score sign

AutoSearchPro scores a trial as `base − value` and minimizes it, where `base`
is the evaluator's value on the float model. The wrapper returns the user's
metric as-is when higher is better and negated when lower is better, so the
score is the accuracy drop in both cases. It also returns the float metric
measured in Step 2 instead of re-evaluating the float model.

(The AutoSearchPro user guide's "maximize accuracy" advice does the opposite of
what its code needs; this skill does not depend on that guidance.)

## Devices

`optim_device` / `infer_device` in the block decide where AdaRound/AdaQuant run.
`cuda:0` addresses the first GPU under both CUDA and ROCm builds of PyTorch. The
run refuses a GPU device that `torch.cuda.is_available()` cannot see, and never
falls back to CPU silently. On CPU, fine-tuning is far slower: re-estimate
before approving.

## Outputs and selection

- Every trial is a record in `results.jsonl` (`stage: 2`, id `tNNN`) with its
  full merged parameters, so the reproduce script can rebuild it.
- AutoSearchPro also writes `auto_search.log`, `stage2.db`, `best_params.json`,
  and one `quantized_model_<n>.onnx` per trial under `models/stage2`. With
  `keep_models: best`, losing trial models are deleted at the end.
- The delivered config is the record with the smallest drop across both stages.
  Fine-tuning can make things worse; when it does, the stage-1 winner is
  delivered and the log says so.
- Fine-tuning is not bit-reproducible on every GPU stack, so a reproduced
  stage-2 model can differ slightly from the logged number.
