# Troubleshooting

Find the symptom, apply the smallest fix, and return to the earliest affected
checkpoint. Never retry a failed command blindly, and never change the
environment without asking.

## Step 1 and 2

| Symptom | Cause | Fix |
|---|---|---|
| `inspect_model.py` exits 2, "already quantized" | QDQ or Quark custom-op nodes in the graph | Ask for the float model; tuning needs one |
| "external data file(s) missing" | the `.onnx_data` sibling was not copied | Put the data file next to the model |
| reader: `keys [...] != model inputs [...]` | dict keys are not the graph input names | Use the names from `model_facts.json` |
| reader: dtype or shape mismatch | e.g. float64 arrays, NHWC data for an NCHW graph, missing batch dim | Fix the reader; do not change the model to fit wrong data |
| float metric is not deterministic | random sampling or augmentation in the evaluator; GPU nondeterminism | Fix the evaluator; use the CPU provider |
| float metric does not reproduce the reference | preprocessing, labels, post-processing, or export | Work through `float-baseline.md` before anything else |
| user's quantized model does not reproduce its reported number | two different evaluation harnesses | Reconcile them first; the tuned number would not be comparable |
| calibration/evaluation overlap > 0 | the splits share samples | Re-split; tuning on evaluation data overstates every config |
| `ImportError` in the user's file | its dependencies are not importable from the run's interpreter | Run with the user's environment; their file's directory is on `sys.path` |

## Step 3

| Symptom | Cause | Fix |
|---|---|---|
| "keys nothing in the installed Quark reads" | a typo, or an option from another Quark release | Use the suggested name, or drop it. If the option is documented for the installed release and the probe missed it, list it in `run.allow_options` |
| Quark logs "X is an invalid parameter in QCONFIG" | the option is read but missing from Quark's list (e.g. `RemoveQDQConvSilu`) | Expected; `plan_configs.py` names these; they do apply |
| every config invalid | e.g. MinMax with `ScaleType.Int16`, or asymmetric XInt8 | Read each reason in `configs.json`; fix the space |
| `dedupe_mode: "exact"` | a Quark internal the key uses has moved | Proceed (only literal repeats merged) and say so; report the missing names |
| far more configs than expected | many binary dimensions | Show the axis multipliers; drop the dimensions the user can decide up front |
| `exclude` seems to have no effect | a nested list `[[start], [end]]`, or a `(start, end)` pair that misses nodes | Use `{"nodes": [...]}`; see `subgraph-exclusion.md` |

## Step 4

| Symptom | Cause | Fix |
|---|---|---|
| "requires_confirmation=true" | the plan was not approved | Return to Checkpoint 3 |
| "already has results; pass --resume" | re-running into a used workdir | `--resume` to continue, or a new workdir for a new plan |
| a config `failed` | quantization or evaluation raised; the traceback is in `results.jsonl` | The run continues; investigate after |
| configs `skipped`: "would fail like …; they all share X" | `max_identical_failures` configs failed with one error and all have setting X | Expected; fix X (e.g. `ConvertOpsetVersion` for per-channel on opset < 13) in a follow-up run |
| "stopped after repeated identical failures" | identical failures across configs that share no setting | Systemic: reader, model, environment. Fix, then `--resume` |
| `Per-Channel support with QDQ format requires onnx opset version 13 or above` | per-channel weights on an opset < 13 model | `plan_configs.py` now flags it; add `ConvertOpsetVersion: [13]` |
| `quantize_model returned without writing a model` | Quark's one-sample float run failed inside `quantize_static` | Run the float model through the reader's first sample by hand |
| OOM during calibration | large model or many samples, Percentile-family histograms | Fewer calibration samples, or `CalibOptimizeMem: [true]` |
| stage 2: "requested but torch sees no GPU" | `cuda:*` device without a visible GPU | Re-plan with `cpu` devices, with the user's agreement |
| stage 2: "every fine-tune trial failed" | e.g. a device, memory or algorithm error on every trial | Read the failed records; shrink `data_size` / `batch_size`, or fix the device |
| stage 2 stopped with "error" and a `_onnx_quantize_model` message | the installed AutoSearchPro changed the hook this skill overrides | Do not patch Quark; report the installed version and stop |
| the delivered model is from stage 1 although stage 2 ran | fine-tuning did not beat stage 1 | Expected; the log shows both |
| the reproduce script's number differs slightly from the log | stage-2 fine-tuning is not bit-exact on every GPU stack | Expected for stage-2 winners; stage-1 winners should match exactly |

## Interrupted runs

`results.jsonl` is appended after every config, and `tuning_log.md` is rewritten
after every record, so nothing finished is lost. Re-run the same command with
`--resume`:

- scored stage-1 configs are skipped; failed and skipped ones are retried, so fix the
  cause first;
- a model file left by the interrupted config is deleted before it is quantized again;
- an incomplete final line in `results.jsonl` (a write cut off mid-record) is dropped;
- stage 2 continues its study from `stage2.db` with only the remaining trial budget,
  and does not start at all if a recorded trial already met the target. Failed trials
  do not use up the budget, so they are retried;
- a stage-2 setup error (for example `optuna` missing) is recorded as the stage-2 stop
  reason, and the stage-1 winner is still delivered;
- if `baseline.json` now holds a different float metric than the recorded results were
  measured against, the run stops: start a fresh work directory.

Changing the target in `tuning_plan.json` between runs is allowed: the threshold is
recomputed from the plan at run time, and earlier records are re-judged against it.
