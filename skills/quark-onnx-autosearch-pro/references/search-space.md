# Search planning

Use this reference to turn confirmed model analysis and user intent into
`search_plan.json`.

## Provenance

Maintainer source paths in the Quark repository:

- `quark/onnx/quantization/auto_search/auto_search_pro.py`
- `quark/onnx/quantization/auto_search/qconfig_mapping.py`
- `quark/onnx/quantization/auto_search/utils.py`
- `examples/onnx/auto_search/auto_search_pro_model.py`
- `docs/source/onnx/user_guide_auto_search_pro.rst`

These are provenance, not runtime paths. The installed Quark package defines
executable support.

## Verify support instead of counting it

Preset names, sampler names, metric names, and search-space keys evolve. Never
treat a list written here as permanent. Query the installed package:

```bash
python3 - <<'PY'
import logging

from quark.onnx import get_auto_search_config
from quark.onnx.quantization.auto_search.auto_search_pro import DEFAULT_CONFIG, METRICS
from quark.onnx.quantization.auto_search.qconfig_mapping import AUTO_SEARCH_CONFIGS, get_sampler_dict

print("presets:", list(AUTO_SEARCH_CONFIGS))
print("metrics:", sorted(METRICS))
print("samplers:", sorted(get_sampler_dict(logging.getLogger("probe"))))
print("default config:")
for key, value in DEFAULT_CONFIG.items():
    if key != "search_space":
        print(f"  {key}: {value!r}")
PY
```

`get_auto_search_config` **does not raise on an unknown name** — it returns the
string `"Default"`. A typo therefore produces a string where a dict is expected,
and the failure appears later as an attribute error on a `str`. Always check the
name against the installed mapping before using it:

```bash
python3 -c "
from quark.onnx.quantization.auto_search.qconfig_mapping import AUTO_SEARCH_CONFIGS
name = '<PRESET>'
assert name in AUTO_SEARCH_CONFIGS, f'{name} not in {list(AUTO_SEARCH_CONFIGS)}'
print(name, 'OK')"
```

## Built-in presets

Current source ships four. Resolve each with `get_auto_search_config(name)` and
read its actual `search_space` rather than trusting a summary:

| Preset | Shape of the space | Suited to |
|---|---|---|
| `ADVANCED_SEARCH` | Int8 activations, symmetric and asymmetric, across several calibration methods; Int8 weights; CLE on/off; AdaRound or AdaQuant with fast-finetune ranges | Accuracy-first on CPU / CUDA / ROCm; the widest and slowest |
| `XINT8_SEARCH` | XInt8 activations and per-tensor XInt8 weights, power-of-two calibration; CLE on/off; AdaRound or AdaQuant | AMD NPU CNN (Ryzen AI) |
| `A8W8_SEARCH` | Int8 activations and weights with percentile candidates and alignment options | General CPU / GPU INT8 |
| `A16W8_SEARCH` | Int16 activations with Int8 weights | Recovering accuracy that 8-bit activations lost |

A preset is a full configuration dict, not just a space. It also carries the
sampler, budget, direction, study settings, and the `model_input`,
`calib_data_reader`, and `eval_data_reader` slots you must fill in.

## The budget is not what you ask for

Before running, AutoSearchPro measures the discrete size of the search space and
clamps the budget to it:

> if `n_trials` exceeds the discrete space size and the space reports no
> continuous parameters, `n_trials` is silently reduced to that size.

Two things make this sharper than it looks.

First, the validator's continuous detection only fires for a continuous
descriptor appearing **inside a list**. The fast-finetune ranges in the built-in
presets are dicts nested under a conditional block, so they are not counted. As
of current source, every built-in preset reports no continuous parameters, and
the clamp therefore always applies.

Second, the discrete size counts only the genuinely multi-valued list fields.
For a preset whose space varies little outside the algorithm choice, that number
can be far below the default budget.

Compute both numbers and show them:

```bash
python3 - <<'PY'
from quark.onnx import get_auto_search_config
from quark.onnx.quantization.auto_search.utils import validate_search_space

name = "<PRESET>"
config = get_auto_search_config(name)
space = config["search_space"]
result = validate_search_space(space)
requested = config["n_trials"]
effective = requested
if requested > result["discrete_space_size"] and not result["contains_continuous"]:
    effective = result["discrete_space_size"]

print(f"{name}: requested n_trials={requested}")
print(f"  discrete_space_size={result['discrete_space_size']}")
print(f"  contains_continuous={result['contains_continuous']}")
print(f"  EFFECTIVE n_trials={effective}")

# Two-stage search first runs a full grid over everything except the
# fast-finetune block, then spends the sampler budget on what is left.
stage1 = dict(space)
for key in ("algorithms", "adaround_params", "adaquant_params"):
    stage1.pop(key, None)
grid = validate_search_space(stage1)["discrete_space_size"]
print(f"  two-stage grid trials={grid}")
print(f"  total quantized models ~= {grid} + {effective}")
PY
```

Report the effective number at Checkpoint 2. A user who asked for a budget and
received a smaller one without being told has been misled about how thoroughly
their model was searched.

To actually spend a larger budget, widen the space so its discrete size exceeds
the budget, or add a continuous descriptor inside a list field. Do not raise the
budget alone and expect more trials.

## Samplers

`search_algo` accepts the samplers in `get_sampler_dict`, plus a special `Grid`
value handled separately. As of current source that list is `TPE`, `Random`,
`CmaEs`, `GPS`, `NSGAII`, and `QMC`. Any other value raises, except
`PartialFixed`, which reports itself as not implemented.

`Grid` takes a different code path with materially different output — see
`execution.md`. Prefer `TPE` unless the user has a reason not to.

## Metric and direction

`search_metric` selects a built-in comparison between the float model's outputs
and each trial's outputs. Current source offers `L1`, `L2`, `cos`, `psnr`, and
`ssim`. Leaving it unset falls back to `L2`; record the effective value in the
plan rather than omitting it.

For a task metric instead, set `search_evaluator` to a callable taking a model
path and returning a float. Keep `direction` as `minimize` and return the
negated value when your metric is higher-is-better. A custom evaluator also
changes what the temp directory is used for, since the built-in path dumps float
outputs there for comparison.

Do not set a custom evaluator and expect the built-in metric to still apply —
the evaluator replaces it.

## Two-stage search

With two-stage search enabled and an `algorithms` field present, the run splits:

1. The algorithm and fast-finetune blocks are removed from the space, and a
   **full grid** over everything that remains selects the best calibration
   configuration. This stage enumerates its whole space; the trial budget does
   not limit it.
2. The winning calibration values are pinned, and the sampler spends the trial
   budget on the algorithm and fast-finetune block alone.

If the space has no `algorithms` field, the run stops after stage one and
returns the best calibration configuration directly — without producing the
sampler-path artifacts.

This is usually the right default: it avoids spending expensive fast-finetune
trials on calibration settings. Its cost is that stage one is not bounded by the
budget, so include it in the estimate.

## Devices

Fast-finetune device placement lives inside the search space, under the
optimization and inference device fields of the algorithm parameter blocks. The
built-in presets request a CUDA device.

Gate this against the real environment. When no suitable accelerator is present,
rewrite those fields to CPU explicitly, for whichever algorithm blocks actually
declare them — the blocks differ between presets, so inspect the resolved space
rather than assuming both carry both fields:

```python
for block in ("adaround_params", "adaquant_params"):
    params = config["search_space"].get(block)
    if isinstance(params, dict):
        for field in ("optim_device", "infer_device"):
            if field in params:
                params[field] = ["cpu"]
```

Never leave a CUDA device in the space on a machine that has none, and never
quietly switch to CPU without telling the user — fast finetune on CPU is far
slower, and that changes the wall-clock estimate they approved.

## Custom search spaces

A custom space replaces the preset's `search_space`. The validator recognizes
three shapes:

- a plain field, given as a list of candidate values;
- a conditional block, given as a dict carrying an `only_if` key — naming a
  field that must be set, or a single field/value pair that must match — with
  its own list-valued parameters;
- a continuous parameter, given as a dict declaring an `int` or `float` type
  with bounds, and optionally a step or a logarithmic scale.

Validate any custom space and show the resulting size before the plan is
confirmed. Field names are checked against the installed parameter list and
near-misses may be silently remapped, so confirm the resolved space rather than
assuming your keys were taken verbatim.

## Required decisions

Show every decision and its reason:

| Decision | Requirement |
|---|---|
| `model.model_type` | `onnx`; copied from the confirmed analysis; required |
| `model.analysis_ref` | Path to the `model_analysis.json` this plan is built on; required |
| `search_space_source` | A preset name validated against the installed mapping, or `custom`; required |
| `sampler` | An installed sampler name, or `Grid` with its consequences understood |
| `requested_trials` / `effective_trials` | Both, with the clamp explained; required |
| `two_stage_search` | Boolean, with the extra grid stage counted in the estimate |
| `search_metric` | A built-in metric name, or `null` when a custom evaluator is used |
| `search_evaluator` | `null`, or a description of the callable and what it returns |
| `direction` | `minimize` or `maximize`, consistent with the metric |
| `calibration.data_source` | Absolute path or named source; required |
| `eval_data_source` | A separate slice, or an explicit decision to reuse calibration data |
| `devices` | Resolved fast-finetune device placement after gating |
| `output_dir` / `temp_dir` | Absolute paths |
| `study_storage_db` / `load_study_if_exists` | Resume behaviour, stated explicitly |
| `estimated_disk_gb` | Model size times expected trial count |
| `deployment_target` | `cpu`, `cuda`, `rocm`, `npu_cnn`, or `npu_transformer` |

An AMD NPU CNN target constrains the space the same way a fixed configuration
would: power-of-two calibration and per-tensor symmetric INT8. Choose a preset
whose space respects that rather than post-filtering the winner.

Validate `search_plan.json` with `contracts/search_plan.schema.json`. Keep
`requires_confirmation: true` until the user confirms the displayed decision
table at Checkpoint 2, then write `false`.
