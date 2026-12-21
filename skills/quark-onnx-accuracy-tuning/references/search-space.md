# Building the search space

Use this reference in Step 3 to turn the confirmed facts, the float baseline,
and the user's priorities into the `search_space` of `tuning_plan.json`.

## Provenance

Maintainer source paths in the Quark repository (provenance, not runtime paths):

- `quark/onnx/quantization/auto_search/qconfig_mapping.py` (presets, string maps)
- `quark/onnx/quantization/auto_search/config_generator.py` (`generate_all_configs`)
- `quark/onnx/quantization/config/maps.py` (`QCONFIG_ALL_PARAMS`, `_map_q_config`)
- `docs/source/onnx/appendix_full_quant_config_features.rst` (every option)

Every catalog below is **illustrative**. Resolve the installed answer with the
probes in this file.

## Format

The space uses AutoSearchPro's `search_space` format, so a built-in preset is a
valid starting point and the fine-tune block can be handed to AutoSearchPro
unchanged.

- **Dimension**: a top-level key whose value is a list of candidates,
  e.g. `"FoldRelu": [false, true]`. A single-element list pins the value.
- **Conditional group**: a dict with an `only_if` key and list-valued members.
  `"only_if": "activation"` means "when `activation` is set";
  `"only_if": {"algorithms": "adaround"}` means "when `algorithms` equals `adaround`".
- **Spec groups**: `activation` / `weight` name a spec class; `activation_params` /
  `weight_params` hold `symmetric`, `calibration_method`, `scale_type`,
  `quant_granularity` (strings, resolved through the maps in `qconfig_mapping.py`).
- **CLE**: `"cle_algo": [null, "cle"]` plus `"cle_params": {"cle_steps": [1], "only_if": {"cle_algo": "cle"}}`.
- **Exclusion**: `"exclude": [null, {"nodes": [...], "label": "decode tail"}]`, or
  `{"subgraphs": [{"start": [...], "end": [...]}]}`. JSON has no tuples; the
  scripts convert this form. Never write `[[start], [end]]`: Quark drops a nested
  list silently.
- **List-valued options** (e.g. `PercentileCandidates`, `OpTypesToQuantize`) need
  a list of lists: `"PercentileCandidates": [[99.99, 99.999]]`.
- **Fine-tune block** (stage 2 only): `algorithms`, `adaround_params`,
  `adaquant_params`. See "Stage 2 block" below.

Probe the installed vocabulary:

```bash
python3 - <<'PY'
import copy
from quark.onnx.quantization.auto_search import qconfig_mapping as m
print("presets:", list(m.AUTO_SEARCH_CONFIGS))
print("specs:", sorted(m.ONNX_ACTIVATION_WEIGHT))
print("calibration:", sorted(m.ONNX_CALIBMETHOD))
print("scale types:", sorted(m.SCALE_TYPE), "granularity:", sorted(m.QUANT_GRANULARITY))
space = copy.deepcopy(m.AUTO_SEARCH_CONFIGS["A8W8_SEARCH"]["search_space"])  # never mutate the shared dict
print({k: v for k, v in space.items() if k not in ("adaround_params", "adaquant_params")})
PY
```

`plan_configs.py` rejects any top-level key that nothing in the installed Quark
reads, and suggests the nearest real name. The accepted set is probed from the
package source, because `QCONFIG_ALL_PARAMS` is incomplete: `RemoveQDQConvSilu`
is read by the post-processing but missing from it. Quark logs "invalid
parameter" for such keys and applies them anyway; the script prints a note.

## 3.2.1 Data-type candidates

Start from the deployment target, then confirm with the user which pairs their
compiler or runtime actually accepts. Orientation only:

| Target | Typical candidates (cheapest first) | Constraints |
|---|---|---|
| `npu_cnn` (Ryzen AI CNN) | XInt8/XInt8 (`XINT8`), then A16W8, BF16/BFP16 when the compiler supports them | XInt8: power-of-two scales, symmetric, per-tensor Int8 weights; the NPU-CNN quantizer raises otherwise |
| `npu_transformer` | Int8/Int8, Int16/Int8, BF16 | confirm per compiler release |
| `cpu`, `cuda`, `rocm` | Int8/Int8 (`A8W8`, optionally UInt8 activations), Int16/Int8 (`A16W8`), BFP16, BF16 | BF16/BFP16 models need Quark's custom-op library to run (the evaluator registers it) |

Guidance:

- **A16W8 as a probe.** If 8-bit activations fall short, A16W8 tells you what
  kind of problem you have. Near-float A16W8 means a real precision limit, and
  calibration or fine-tuning will help. A16W8 that is no better than A8W8 means the
  problem is not precision: go back to the data path (`float-baseline.md`) or the
  graph (exclusion, `subgraph-exclusion.md`).
- **BF16 / BFP16 skip calibration.** Calibration options do nothing for them, and
  `plan_configs.py` merges their calibration variants as duplicates.
- **A16W8 with `Int32Bias`**: bias can saturate silently when
  `input_scale × weight_scale` is small. Add
  `"AdjustWeightScaleForInt32Bias": [true]` when A16W8 is a candidate.

Record the chosen pairs in `dtype_candidates`, then express them as the
`activation` / `weight` dimensions (plus their `*_params`).

## 3.2.2 Suggestions from the graph

`inspect_model.py` emits triggers. Map each one to a suggestion, cite the
reference section, and let the user accept or reject it. **An accepted
suggestion becomes a dimension with the current behaviour listed first**
(`[false, true]`), so its effect is measured rather than assumed. Record every
suggestion, accepted or not, in `suggestions`.

| Trigger | Suggestion | Values | Read first |
|---|---|---|---|
| `silu` | `RemoveQDQConvSilu` | `[false, true]` | `graph-preparation.md` §7 |
| `gelu` | `RemoveQDQConvGelu` | `[false, true]` | `graph-preparation.md` §7 |
| `concat_fan_in`, float scales | `AlignConcat` (default off under float scales) | `[false, true]` | `graph-preparation.md` §2 Rule B, §6 |
| `depthwise_conv` | CLE | `cle_algo: [null, "cle"]` | can hurt; measure it |
| `batchnorm` | keep `OptimizeModel` on (folds BN) | `[true]` | `graph-preparation.md` §2 Rule C, §3 |
| `fp16_model` | `ConvertFP16ToFP32` | `[true]` | `graph-preparation.md` §4 |
| `shared_initializer` | `CopySharedInit` | `[null, []]` | `graph-preparation.md` §8 |
| `nchw_input` + NPU target | `ConvertNCHWToNHWC` | `[true]` | `graph-preparation.md` §4 |
| `dpu_approximated_ops` + NPU target | keep `SimulateDPU` on | `[true]` | `graph-preparation.md` §5 |
| `dynamic_shapes` | fix shapes before tuning | n/a | `graph-preparation.md` §4 |
| `opset_below_13` and per-channel weights wanted | `ConvertOpsetVersion` | `[13]` | `graph-preparation.md` §4; per-channel QDQ needs opset ≥ 13 |
| `decode_tail` | exclude the tail | `exclude: [null, {"nodes": [...], "label": "decode tail"}]` | `subgraph-exclusion.md` |

Notes:

- **Only suggest what the target accepts.** `RemoveQDQConv*` is correct only if
  the compiler fuses the pattern; an excluded region runs in float at deployment.
  Ask before adding either.
- **The decode tail** comes as `tail_candidate.recommended_exclude`, an explicit
  node list. Show its op types, its `start`/`end` boundary, and the compute nodes
  feeding it (the last nodes that stay quantized). If the user prefers the
  `(start, end)` form, check `tail_candidate.subgraph_form.misses` first: Quark's
  traversal can skip nodes (`subgraph-exclusion.md`, "The early-return trap").
  When `tail_candidate.unnamed_nodes` is above zero, `recommended_exclude` is null:
  Quark excludes nodes by name, so give the graph's nodes unique names first (a
  short `onnx` script that sets `node.name` and saves a copy), then re-run intake.
- **Calibration and granularity knobs** are not graph triggers, but they are the
  usual first dimensions: activation `calibration_method` (MinMax, Percentile,
  LayerwisePercentile, MinMSE, Entropy), activation `symmetric`, weight
  `quant_granularity` (`Tensor`, `Channel`; per-channel needs target support),
  weight `calibration_method` (`MinMax` versus `MinMSE` — every other value maps to
  MinMax for float-scale weights).

## Size of the grid

`plan_configs.py` prints each axis with its multiplier. Every binary dimension
doubles the run. Before Checkpoint 3, show the axes and let the user drop the
ones whose answer they already know (for example, symmetry fixed by the target).
Then report "N enumerated → I invalid → D duplicates → M to run", the estimate,
and the disk cost.

## Run order

The run stops at the first config that meets the target, so the order decides
what is returned. The default is **cheapest deployment first**
(`scripts/tuning_lib/ordering.py`):

1. data-type pair: fewer bits first (8/8, then BFP16, then 16/8, then 16/16; XINT8
   first on `npu_cnn`);
2. per-tensor before per-channel weights; symmetric before asymmetric;
3. fewer departures from each dimension's **first listed value** (so
   `exclude: [null, ...]` keeps the float region for last);
4. CLE off before on, then cheaper calibration first;
5. enumeration order.

Show the order at Checkpoint 3. Override it with `order.dtype_rank`
(e.g. `{"A16W8": 0, "A8W8": 1}`), or put chosen ids first with `order.manual`.

## The user's own config

If the user supplied a quantized model and its script, translate the script's
`QConfig` into params form and make sure the space contains it (add its values
to the relevant dimensions). It then runs in this harness like any other config.

## Stage 2 block (fine-tune)

Include it only when the user wants fast fine-tuning (AdaRound or AdaQuant). It
needs PyTorch, and a GPU is strongly advised.

```json
"algorithms": ["adaround"],
"adaround_params": {
  "num_iterations": [1000, 3000],
  "learning_rate": [0.01, 0.05, 0.1],
  "optim_device": ["cuda:0"], "infer_device": ["cuda:0"],
  "data_size": [1000], "batch_size": [4],
  "only_if": {"algorithms": "adaround"}
}
```

plus `"finetune": {"n_trials": 6}` in the plan.

- Ranges such as `{"type": "float", "low": 0.01, "high": 0.1, "log": true}` are
  allowed. The skill restores the trial budget that AutoSearchPro would otherwise
  cut (`stage2-finetune.md`).
- AdaRound learning rates sit around 1e-2 to 1e-1. AdaQuant learning rates are
  far smaller, around 1e-6 to 1e-4.
- `cuda:0` addresses the first GPU under both CUDA and ROCm builds of PyTorch.
  When `torch.cuda.is_available()` is false, rewrite the devices to `cpu` with the
  user's agreement. The run refuses a GPU device it cannot see; it never switches
  silently.
- Stage 2 runs only when stage 1 did not already meet the target.
