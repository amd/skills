# Quantization planning

Use this reference to turn confirmed model analysis and user intent into
`quant_plan.json`.

## Provenance

Maintainer source paths in the Quark repository:

- `quark/onnx/quantization/config/custom_config.py`
- `quark/onnx/quantization/config/algorithm.py`
- `quark/onnx/calibration/methods.py`
- `quark/experimental/cli/quark_onnx/onnx_ptq.py`
- `docs/source/onnx/user_guide_config_description.rst`

These are provenance, not runtime paths. The installed Quark package and the
public `quark-cli onnx-ptq` command define executable support.

## Verify support instead of counting it

The preset catalog evolves with every release. Never treat an old list or total
as a permanent fact. Query the installed package:

```bash
python3 - <<'PY'
from quark.onnx.quantization.config.custom_config import DefaultConfigMapping
names = sorted(DefaultConfigMapping)
print(len(names), "presets")
print("\n".join(names))
PY
```

Resolve a specific preset and read its real defaults before writing them into
the plan:

```bash
python3 - <<'PY'
from quark.onnx.quantization.config.custom_config import get_default_config

config = get_default_config("<PRESET>")
for field in ("calibrate_method", "enable_npu_cnn", "enable_npu_transformer",
              "include_cle", "include_fast_ft", "execution_providers",
              "use_external_data_format", "quant_format"):
    print(f"{field}: {getattr(config, field, 'ABSENT')}")
PY
```

`get_default_config` raises on an unknown name, which makes it the cheapest way
to validate a preset the user asked for. Also use `quark-cli onnx-ptq --help`
for the exact command surface.

## Preset guide

Pick the smallest viable set for the user's architecture and deployment target;
never enumerate the whole catalog. Representative families in current source:

- **AMD NPU CNN** — `XINT8`, plus `XINT8_ADAROUND` and `XINT8_ADAQUANT` when
  base XINT8 loses accuracy. `VINT8` targets VAIML. These use power-of-two
  scales and expect NHWC layout.
- **AMD NPU transformer** — `INT8_TRANSFORMER_DEFAULT`,
  `INT16_TRANSFORMER_DEFAULT`, and their `_ACCURATE` counterparts.
- **General CPU / CUDA / ROCm INT8** — `A8W8`, `A16W8`, `INT8_CNN_DEFAULT`,
  `INT16_CNN_DEFAULT`, the `_ACCURATE` variants, and the explicit sym/asym
  combinations `S8S8_AAWS`, `U8S8_AAWS`, `U8U8_AAWA`, `S16S8_ASWS`,
  `U16S8_AAWS`. Most have `_ADAROUND` and `_ADAQUANT` variants.
- **Float fallbacks** — `FP16`, `BF16`, and their `_ADAQUANT` variants, when
  integer quantization is too lossy.
- **Block formats** — `BFP16`, `MX4`/`MX6`/`MX9`, `MXINT8`, and the OCP MX
  floating-point formats `MXFP4E2M1`, `MXFP6E2M3`, `MXFP6E3M2`, `MXFP8E4M3`,
  `MXFP8E5M2`. All require the Quark ONNX custom-ops library to have compiled,
  both to quantize and to run the result.
- **Mixed precision** — `BF16_BFP16`, `BF16_MIXED_BFP16`, `BF16_MXINT8`,
  `BF16_MIXED_MXINT8`, `MX9_INT8`, `S16S16_MIXED_S8S8`.
- **Weights-only INT4 for ONNX LLMs** — `MATMUL_NBITS`.

Hardware names are recommendation context, not proof of kernel availability.
Confirm the intended inference runtime separately.

## Deployment-target gates

These are hard constraints, not preferences:

| Target | Preset must be | Calibration must be | Notes |
|---|---|---|---|
| AMD NPU CNN | `XINT8` family | a power-of-two method | Per-tensor symmetric INT8, NHWC layout. Reject `A8W8`, `BFP16`, `MX*`, and `FP16`. |
| AMD NPU transformer | `INT8_TRANSFORMER_*` / `INT16_TRANSFORMER_*` | typically MinMax or Percentile | QDQ on `MatMul`/`Gemm`. Reject CNN-only presets. |
| CUDA | any, given a working `CUDAExecutionProvider` | any | Block formats additionally need the custom-ops library. |
| ROCm | any, given a working `ROCMExecutionProvider` | any | Verify the provider is actually present; see `environment.md`. |
| CPU | any | any | Block formats work through CPU custom ops, with a speed cost. |

If the requested preset conflicts with the requested target, say why, offer the
closest viable alternative, and respect the user's decision — recording the risk
in the plan rather than silently substituting.

## Calibration methods

`quark.onnx` exposes ONNX Runtime's `CalibrationMethod` (MinMax, Entropy,
Percentile, Distribution) plus Quark's own `PowerOfTwoMethod`,
`LayerWiseMethod`, `Int16Method`, and `ExtendedCalibrationMethod`. Pick by
target:

- MinMax is the cheap, deterministic default for most CNN work.
- Entropy or Percentile help when activations have long tails.
- `LayerWiseMethod.LayerWisePercentile` selects a per-tensor optimal percentile
  and is worth the extra cost when accuracy is critical.
- `PowerOfTwoMethod.MinMSE` and `PowerOfTwoMethod.NonOverflow` produce the
  power-of-two scales that AMD NPU CNN runtimes require. MinMSE is usually the
  better of the two.

Read the preset's own `calibrate_method` before deciding to override it. As of
current source, `XINT8` already defaults to `PowerOfTwoMethod.MinMSE`, so an
override is not only unnecessary but actively harmful — passing a non
power-of-two method to an NPU CNN run produces scales the runtime rejects.

## Algorithms

From `quark/onnx/quantization/config/algorithm.py`: `CLEConfig`,
`BiasCorrectionConfig`, `AdaRoundConfig`, `AdaQuantConfig`,
`AutoMixprecisionConfig`, `SmoothQuantConfig`, `GPTQConfig`, and
`QuarotConfig`.

- Cross-layer equalization is a pre-pass that equalizes per-channel scales
  across consecutive Conv/Linear layers; it is the standard first addition for
  an INT8 CNN that loses accuracy.
- AdaRound and AdaQuant are fast-finetune post-passes needing calibration data,
  a learning rate, and an iteration count. Reach for AdaRound first, AdaQuant
  when AdaRound is not enough.
- Bias correction is a cheap post-hoc fixup for INT8 CNNs.
- SmoothQuant, GPTQ, and rotation target transformer and LLM graphs.
- Auto mixed precision selects per-layer dtypes for block-format and
  mixed-precision presets.

Algorithms compose, but more than two is usually a red flag — record it as a
risk. Several presets already bundle an algorithm in their name, so adding the
same algorithm again is redundant.

## Required decisions

Show every decision and its reason:

| Decision | Requirement |
|---|---|
| `model.model_type` | `onnx`; copied from the confirmed analysis; required |
| `model.analysis_ref` | Path to the `model_analysis.json` this plan is built on; required |
| `global_scheme` | Exact installed preset name, validated with `get_default_config`; required |
| `deployment_target` | `cpu`, `cuda`, `rocm`, `npu_cnn`, or `npu_transformer` |
| `calibration.method` | Preset default, or an explicit override with a reason |
| `calibration.data_source` | Folder path, named dataset, or `none` for a preset that needs no calibration |
| `calibration.data_size` | Explicit integer justified by accuracy/memory tradeoff |
| `calibration.image_dim` | Explicit pixel size for image models; must match the model's spatial input |
| `calibration.batch_size` | Explicit integer |
| `algorithm` | `null`, one name, or a confirmed combination |
| `exclude_layers` | Node names to keep in float; `[]` when unused |
| `layer_quant_config` | Subgraph exclusions as `(start_nodes, end_nodes)` pairs, or `{}` when unused |
| `use_external_data_format` | `true` when the model or its output exceeds 2 GB |
| `execution_providers` | The providers calibration will actually use |
| `execution_mode` | `cli` or `script`, decided per `execution-modes.md` |
| `evaluation_intent` | `none`, `smoke`, or `full` |

The current CLI defaults are preset `XINT8`, `--num_calib_data 1000`,
`--calib_image_dim 224`, `--batch_size 1`, and `--device cpu`. Defaults change;
record the actual chosen values in the plan instead of omitting them.

## Exclusions

Two levers, and they are not interchangeable:

- Node exclusion keeps individually named nodes in float. Through the CLI these
  are semicolon-separated in a single `--exclude_nodes` value.
- Subgraph exclusion keeps everything between a start-node set and an end-node
  set in float, expressed as `(start_nodes, end_nodes)` pairs. This is the right
  tool for a detection head that must stay float end to end.

Node names must come from the graph that the quantizer will actually see. If the
plan includes a preprocessing pass, resolve exclusion names against the
post-preprocessing graph, not the original.

## External data

Set `use_external_data_format` to `true` when the analysis reports the input
model above 2 GB, or when the quantized output will plausibly exceed it. A
quantized model is usually smaller than its float input, so this is driven by
the input size in nearly every case. Getting it wrong produces a protobuf
serialization failure at the very end of an otherwise successful run.

## Execution providers

Calibration runs through ONNX Runtime, so the provider list decides where it
executes. Quark's default configuration uses `CPUExecutionProvider` only. A GPU
calibration run therefore needs the provider both available in the installed
`onnxruntime` build and explicitly requested — see `execution-modes.md`, because
the CLI does not expose this and generated-script mode does.

Validate `quant_plan.json` with `contracts/quant_plan.schema.json`. Keep
`requires_confirmation: true` until the user confirms the displayed decision
table at Checkpoint 2, then write `false`.
