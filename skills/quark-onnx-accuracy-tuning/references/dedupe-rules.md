# Invalid and duplicate configs

Use this reference in Step 3 to explain what `plan_configs.py` removed before
anything runs, and in Recovery when a merge looks wrong.

## Provenance

Maintainer source paths (provenance, not runtime paths):

- `quark/onnx/quantization/api.py` (`ModelQuantizer.quantize_model`)
- `quark/onnx/quantization/config/maps.py` (`_check_q_config`, `_map_q_config`)
- `quark/onnx/calibration/calibrators.py` (`_CALIB_METHOD_DEFAULTS`)
- `quark/onnx/calibration/interface.py` (`extra_options_keys_mapping`)
- `quark/onnx/utils/print_utils.py` (`_resolve_active_quantizer`, `_QCFG_CATEGORIES`)
- `quark/onnx/quantizers/npu_cnn_quantizer.py`, `quark/onnx/quantization/quantize.py`
  (`quantize_static`: the `TensorQuantOverrides` format switch)
- `quark/onnx/quantizers/interface.py` (`static_quantizer_class`)
- `quark/onnx/quantizers/extended_quantizer.py` (`_simulate_transforms`, `_quantize_refine`)

## How a config is checked

For each enumerated config, `plan_configs.py` replays what
`ModelQuantizer.quantize_model` does before it calls `quantize_static`, without
quantizing anything:

1. build the `QConfig` (the same builder every stage uses);
2. `_check_q_config`, then `_map_q_config`, with the algorithm configs passed on
   as they are (a deprecated `LegacyAlgoConfig` has its `_get_config` merged into
   the options instead). The result is what `quantize_static` would receive.

A config is **invalid** when any step raises, when it names an option nothing in
Quark reads (a typo; the script suggests the nearest name), or when it breaks the
NPU-CNN rules that the quantizer only checks at run time (per-tensor, Int8,
symmetric weights and activations under power-of-two scales).

Two configs are **duplicates** when the mapped result is equal after removing
every option the effective calibration method or quantizer never reads. Only
the first in run order is quantized, and the log shows "differs only in …".

## Rules

### A. Calibration options read by only some methods

| Option | Ignored when |
|---|---|
| `PercentileCandidates`, `LWPMetric`, `LWPUseHistogram` | the method is not LayerwisePercentile |
| `Percentile` | the method is not Percentile (LayerwisePercentile overwrites it; power-of-two MinMSE reads it only in `MinMSEModePof2Scale="Percentile"`) |
| `NumBins`, `NumQuantizedBins`, `Scenario`, `MinMSEModePof2Scale`, `CalibMovingAverage` | the method's defaults table does not list them |
| `CalibMovingAverageConstant` | `CalibMovingAverage` is off |
| `CalibOptimizeMem` | always: it only chooses disk or RAM caching |
| every calibration option | activations are BF16, FP16, BFP or MX (calibration is skipped) |

The "which method reads what" table is Quark's own `_CALIB_METHOD_DEFAULTS`, read
at run time.

### B. Settings the mapping already merges

These need no rule. They vanish in `_map_q_config` itself:

- weight `calibration_method`: for float-scale weights everything except MinMSE
  becomes MinMax; for power-of-two and Int16 weights it is ignored;
- activation `quant_granularity`: never read;
- weight `quant_granularity` `Group`: same as `Tensor`;
- spec class (`Int8Spec` versus `XInt8Spec`): same model once `scale_type` and
  `calibration_method` are equal.

### C. Options read by only some quantizers

The quantizer is the one `quantize_static` actually builds. Resolve it with Quark's
own `_resolve_active_quantizer`, from the **effective** format:

- `_map_q_config` picks `QuantFormat.QDQ` when activations and weights are both
  Int8, UInt8 or FP8 E4M3FN, and `ExtendedQuantFormat.QDQ` otherwise.
- `quantize_static` then switches `QuantFormat.QDQ` to `ExtendedQuantFormat.QDQ`
  whenever `TensorQuantOverrides` is non-empty. After mapping, that dict also holds
  the entries from `specific_layer_config` and `layer_type_config`. The switch
  happens before stale tensor names are pruned, so an override that names no
  tensor still triggers it. Under the Extended format the quantizer is
  `ExtendedQDQQuantizer`, even when `EnableNPUCnn` is on.

Each option's consumers come from Quark's summary table (`_QCFG_CATEGORIES`).
The rows below add to that table or correct it:

| Option | Read only by |
|---|---|
| `FoldRelu` | `ExtendedQDQQuantizer`. Int8/UInt8/FP8 pairs use `BaseExtendedQDQQuantizer` unless a tensor override switches them. |
| `AlignConcat`, `AlignPool`, `AlignPad`, `AlignSlice` | NPU-CNN or Extended QDQ |
| `AlignTranspose`, `AlignReshape`, `AdjustBiasScale` | Extended QDQ |
| `ConvertLeakyReluToDPUVersion`, `ConvertSigmoidToHardSigmoid`, `ConvertHardSigmoidToDPUVersion`, `ConvertAvgPoolToDPUVersion`, `ConvertReduceMeanToDPUVersion`, `ConvertSoftmaxToDPUVersion`, `ConvertClipToDPUVersion`, `ConvertInstanceNormToDPUVersion` | NPU-CNN or Extended QDQ. Quark's table tags the first seven as NPU-CNN only, which is wrong: `ExtendedQDQQuantizer._simulate_transforms` reads all of them. |
| `AlignEltwiseQuantType` | the effective format is `ExtendedQuantFormat.QDQ` and NPU modes are off |

### D. Layout only

`use_external_data_format` changes the file layout, never the weights.

## Safety net

The risk of a dedupe rule is merging two configs that are not really identical,
which would silently drop a real candidate. Every rule above is pinned by a test
in `test/test_for_onnx/test_skill_onnx_accuracy_tuning.py`: two configs the key
calls equal are quantized, and the two output files must be byte-identical. A
second set of tests checks that configs which do differ keep different keys.

## When Quark internals move

The key depends on private functions. Every import is guarded; if one is missing,
`configs.json` reports `dedupe_mode: "exact"` and the missing names, and only
literal repeats are merged. Say so at Checkpoint 3: more configs will run than
strictly necessary, but none is dropped wrongly.

## Built-in presets, as a sanity check

Stage-1 grids of the built-in AutoSearchPro presets (amd-quark 0.14; re-run
`plan_configs.py` to get the installed answer):

| Preset | Enumerated | Distinct | What repeats |
|---|---|---|---|
| ADVANCED_SEARCH | 36 | 36 | nothing |
| XINT8_SEARCH | 3 | 3 | nothing |
| A8W8_SEARCH | 36 | 24 | `PercentileCandidates` crossed with MinMax / Percentile |
| A16W8_SEARCH | 12 | 12 | nothing |
