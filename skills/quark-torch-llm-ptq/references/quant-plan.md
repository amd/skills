# Quantization planning

Use this reference to turn confirmed model analysis and user intent into
`quant_plan.json`.

## Provenance

Maintainer source paths in the Quark repository:

- `quark/torch/quantization/config/template.py`
- `quark/torch/quantization/config/config.py`
- `quark/torch/quantization/config/algo_configs.py`
- `quark/torch/quantization/api.py`
- `quark/torch/quantization/file2file_quantization.py`
- `quark/experimental/cli/torch_llm_ptq.py`
- `quark/experimental/cli/register_template.py`
- `examples/torch/language_modeling/llm_ptq/quantize_quark.py`
- `examples/torch/language_modeling/llm_ptq/README.md`

These are provenance, not runtime paths. The installed Quark package and the
public `quark-cli torch-llm-ptq` command define executable support.

## Verify support instead of counting it

Scheme and algorithm catalogs evolve. Never treat an old total as a permanent
fact. Ask the installed package, with the script that ships with this skill.
`SKILL_DIR` is the directory that contains `SKILL.md`:

```bash
python3 "$SKILL_DIR/scripts/quark_support.py" list
```

It prints the registered schemes, algorithms, and model templates. Also use
the command's own description for its exact surface: for the flat command
`quark-cli torch-llm-ptq --help`, or
`quark-cli torch-llm-ptq --model_dir <MODEL> --help` when that help lists
recipes; for a recipe (`llama`, or the one named after the model type),
`--describe` and `--list-supported` as `recipe-command.md` describes.
Algorithm registration alone does not guarantee a built-in configuration for
every model type; verify the selected model/algorithm pairing.

## Execution flow

Decide `quant_flow` first: it fixes which of the other decisions exist.

- `file2file` quantizes the safetensors shards one at a time and never loads
  the model. It runs no forward pass, and it writes the output with its own
  writer rather than the exporter. See [`file2file.md`](file2file.md).
- `standard` loads the model, calibrates on a dataset, and exports, through
  `quark-cli torch-llm-ptq`.

Choose in this order:

1. A request that names the flow decides it, unless that flow cannot deliver
   the plan. "file2file", "shard by shard", and "without loading the model"
   mean `file2file`. A request that requires the `quark-cli torch-llm-ptq`
   command means `standard`, and outranks file2file wording elsewhere in the
   same request.
2. Otherwise choose `file2file` when the weights are safetensors and both
   conditions below hold. Model size does not matter: a small model takes this
   flow too.
3. Otherwise choose `standard`.

A plan that is reused from an earlier run follows the same order: when its
`quant_flow` contradicts a flow the request requires, say so and rewrite it.

### Condition 1: the plan needs no calibration

A plan needs calibration when any of these holds:

- An activation quantizer is static, so its scale has to be observed from data.
  This covers the global scheme and every per-layer override.
- KV-cache quantization is planned. Its quantizers are static.
- It uses an algorithm that learns from calibration data, such as AWQ, GPTQ,
  GPTAQ, SmoothQuant, AutoSmoothQuant, AutoRound, or Qronos. file2file rejects
  only the imatrix algorithms; it ignores the others without a word and still
  writes them into the exported configuration. Rotation is the one algorithm
  it runs: the fixed Hadamard forms, online R1, R2, and R4, given as a custom
  `RotationConfig`. It rejects trainable, offline R1, R3, and random rotation,
  and the built-in rotation preset is the offline form.

file2file does not check this itself; [`file2file.md`](file2file.md) says what
it writes instead. Decide here, from the configuration the installed package
builds for the plan:

```bash
python3 "$SKILL_DIR/scripts/quark_support.py" calibration "<MODEL_TYPE>" \
  --scheme "<GLOBAL_SCHEME>"
```

Add `--kv-cache-scheme <SCHEME>` for planned KV-cache quantization, one
`--layer-scheme <PATTERN> <SCHEME>` for each per-layer override, and
`--exclude-layers <PATTERN>...` when the plan replaces the template's
exclusions. It prints `static activation quantizers: none` when the schemes of
the plan need no calibration, and names each static quantizer otherwise; its
second line lists the dynamic ones, which need no calibration. In
current source it names one for `fp8`, `int8`, `mxfp4_fp8`, `nvfp4`,
`fp4_block16_scale_e4m3`, the `amdfp4_global` schemes, `mx6`, `mx9`, and
`bfp16`.

### Condition 2: file2file writes a loadable export for every scheme

file2file does not go through the exporter, and for some schemes its writer
produces another layout than the standard export: zero points left out, or
scales stored in another form. Quark then cannot load the output, although the
run succeeds and every validation check passes. Check each scheme the plan
names, the global one and every per-layer override:

```bash
python3 "$SKILL_DIR/scripts/check_file2file_scheme.py" "<GLOBAL_SCHEME>" --device cpu 2>scheme_check.log
```

It quantizes a tiny random dense model through both flows, compares every
tensor, and loads both outputs with Quark's importer. It needs `transformers`
and no accelerator, and takes well under a minute per scheme. Quark's logging
goes to the log file, so stdout holds one `RESULT` line per scheme; when stdout
is empty, the log says why. The log stays in the working directory; keep it
with the plan or delete it. Read the `verdict`:

| `verdict` | Meaning | Flow |
|---|---|---|
| `identical` | Every tensor equals the standard export's | file2file |
| `reloads` | Tensors differ, but Quark loads and runs the output | file2file; state the listed differences in `quant_flow_reason` |
| `not_reloadable` | Quark cannot load or run the output | standard |
| `file2file_failed` | file2file raised | standard |
| `standard_failed` | The standard flow raised on the tiny model | Neither flow is confirmed: report the error and ask |

In current source the verdict is `identical` for the OCP microscaling schemes
`mxfp4`, `mxfp4_weight_only`, `mxfp6_e3m2`, `mxfp6_e2m3`, `mxfp8_e4m3`,
`mxfp8_e5m2`, and `mxfp4_mxfp6_e2m3`, and `reloads` for `ptpc_fp8`, whose scales
file2file stores in float32 where the standard export stores bf16. It is
`not_reloadable` for the INT4 and UINT4 schemes, `int4_wa_64`, `int4_fp8`, and
the `amdfp4` schemes. These names are a snapshot; the script is authoritative.
When it cannot run where the plan is written, choose file2file only for a
scheme the snapshot lists as `identical` or `reloads`, say so in
`quant_flow_reason`, and run the script during the environment check before
Checkpoint 3.

The check settles how a scheme is written, not whether the real output loads.
Its model has no fused experts and runs no weight converter, so the tensors a
converter produces are covered only by the structural checks after the run,
and no step of this workflow loads the quantized model. Say so with the plan
when the user relies on a particular runtime.

The `gguf_*` schemes are outside this workflow: file2file fails on them, and
the safetensors export of the standard flow rejects them. Say so and ask which
output the user needs.

### When the named flow cannot deliver the plan

Say why before planning further, and offer the ways out:

- file2file requested for a scheme that needs calibration, such as `fp8`:
  offer a scheme that needs none, where `ptpc_fp8` is the FP8 one, or the
  standard flow on a host that can load the model.
- file2file requested for a scheme the script rejects, such as `int4_wo_128`:
  offer the standard flow, or a scheme the script confirms. If the user still
  wants file2file because another runtime reads that layout, run it only on
  their explicit confirmation and record in `quant_flow_reason` that Quark's
  own importer does not load the output.
- The standard flow is required but the model does not fit in memory: offer
  `--multi_device`, or a scheme that file2file can deliver.

Record the decision as `quant_flow` and its evidence, both conditions, as
`quant_flow_reason`. For `file2file`, also record `adaptation_path` with
`adaptation_path_reason`, and `minimum_experiment`, the shards the experiment
will link, both as chosen in [`file2file.md`](file2file.md). When the
checkpoint facts are not known yet, as for a Hub source before its download,
leave those two out and say in `quant_flow_reason` that they follow the
inspection.

## Scheme guide

Current source includes these representative families:

- Weight-only INT4/UINT4: grouped and per-channel variants for size-oriented
  deployment; AWQ or GPTQ may improve accuracy when the model has a compatible
  configuration.
- `int8`: static per-tensor weight and activation quantization.
- `fp8` and `ptpc_fp8`: common GPU-oriented choices. `fp8` uses per-tensor
  weights and static per-tensor activations; PTPC uses per-channel weights and
  dynamic per-token activations.
- OCP microscaling variants such as MXFP4/MXFP6 and mixed MXFP4+FP8.
- AMD FP4 variants, NVFP4/block-scale variants, INT4+FP8, MX6, and BFP16.

Use exact names returned by the installed API. Hardware names are
recommendation context, not proof of kernel availability. Confirm the intended
inference stack separately.

A scheme may quantize activations as well as weights, which the runtime then
has to apply: `mxfp4` declares a dynamic activation quantizer, while
`mxfp4_weight_only` quantizes the weights alone. The calibration check of
Condition 1 prints the dynamic quantizers of a plan on its second line; state
in the plan which of the two the user gets. When the request names only a
family, such as MXFP4, plan the scheme of that exact name and show the other
one as the alternative at Checkpoint 2.

Use only KV-cache schemes listed by the command's description (above) and
supported by the selected model template.

## Required decisions

Show every decision and its reason:

| Decision | Requirement |
|---|---|
| `model.model_type` | Copied from the confirmed analysis; required |
| `model.analysis_ref` | Path to the `model_analysis.json` this plan is built on; required |
| `quant_flow` | `file2file` or `standard`, with `quant_flow_reason`; required |
| `global_scheme` | Exact installed scheme name; required |
| `kv_cache_scheme` | `fp8` or `null` after compatibility review; always `null` for file2file |
| `exclude_layers` | Start from the selected model template; do not assume every model excludes only `lm_head` |
| `layer_quant_config` | Pattern-to-scheme map; `{}` when unused |
| `algorithm` | `null`, one name, or a confirmed combination written as `--quant_algo` takes it, such as `rotation,gptq` |
| algorithm configuration | The template's built-in preset, or a custom one written with [`algo-config.md`](algo-config.md) |
| `adaptation_path` | file2file only: `direct`, `external_template`, `weight_converters`, or `conversion_script` |
| `minimum_experiment` | file2file only: the `shards` the minimum-scale experiment links |
| calibration dataset | Standard flow only: CLI-supported dataset |
| calibration sample count | Standard flow only: explicit integer justified by accuracy/memory tradeoff |
| sequence length | Standard flow only: explicit integer appropriate for the model and dataset |
| output format | Hugging Face safetensors |
| output directory | From the request, or asked at Checkpoint 2; a new directory for file2file |
| evaluation intent | `none`, `smoke`, or `full`; file2file runs no evaluation |
| remote code | Standard flow only: explicitly approved or disabled |
| device strategy | Single accelerator, multi-device, or CPU; a device list for parallel file2file shards |
| `command_form` | Standard flow only: `recipe` or `flat`, with the reason; for the recipe, the environment it runs in (`managed` unless the user chose otherwise) and the `--check` answer (`recipe-command.md`) |

For the standard flow, the current CLI defaults to `pileval`, batch size `1`,
sequence length `512`, and `512` calibration samples. Defaults can change;
record the actual chosen values in the plan instead of omitting them. Reduce
samples only with an explicit accuracy/resource rationale. A file2file plan has
no calibration settings; say that they do not apply if the user supplied some.

## Per-layer overrides

`layer_quant_config` is the single map for module-pattern overrides. In the
standard flow each entry becomes one repeated CLI pair:

```json
{
  "*self_attn*": "fp8",
  "*experts*": "int4_wo_32"
}
```

```bash
--layer_quant_scheme '*self_attn*' fp8 \
--layer_quant_scheme '*experts*' int4_wo_32
```

In the file2file flow the same map becomes `LAYER_CONFIG` in the script. An
override that names a scheme with static activations makes the whole plan need
calibration.

Patterns match model module names. Naming differs across LLaMA-style,
fused-QKV, MLA, MoE, and multimodal models. An unmatched pattern may silently
apply no override, so derive patterns from known architecture naming and flag
uncertainty before execution.

Passing `--exclude_layers` replaces template defaults. Omit the option to keep
the model-specific defaults; an empty `--exclude_layers` intentionally disables
all exclusions and must never be emitted accidentally.

## Algorithm configs and templates

Write a custom algorithm config, or a template for an unregistered
`model_type`, with [`algo-config.md`](algo-config.md). Then deliver it to the
flow the plan chose:

- Standard flow: write a template JSON file, `custom_template.json`, in the
  user's working directory and pass it as `--template_file`. Its keys are
  `model_type`, `kv_layers_name`, `q_layer_name`, `gate_up_layers_name`,
  `exclude_layers_name`, and `algorithm_configs`; any other key is rejected.
  Each `algorithm_configs` entry is keyed by the algorithm name that
  `--quant_algo` takes and carries the config's own `name` field. The two are
  equal except for SmoothQuant, whose key is `smoothquant` and whose `name` is
  `smooth`. AutoRound has no JSON form, so a template file cannot carry a
  custom `AutoRoundConfig`: the CLI runs AutoRound only from a built-in preset.
  Confirm that the flat command's help lists `--template_file` before
  planning on it: `quark-cli torch-llm-ptq --help`, or
  `quark-cli torch-llm-ptq --model_dir <MODEL> --help` when that help lists
  recipes. The CLI validates this file when it
  parses it; it is a CLI input, not a workflow artifact with a contract here.
- file2file flow: show the `LLMTemplate` code with the plan. It goes into
  `run_file2file.py`, which is written in Step 3.

A template file replaces the registered template of its `model_type` as a
whole. One that sets only `algorithm_configs` drops the built-in exclusions,
the attention layer names, and the built-in config of every algorithm it does
not list, so `--quant_algo` then fails for those. Start from the registered
template, add to it, and give a config for each algorithm the command names.
This prints the registered template as the JSON object a template file carries,
without `algorithm_configs`:

```bash
python3 "$SKILL_DIR/scripts/quark_support.py" template "<MODEL_TYPE>"
```

Show the finished file with the plan. Writing it is part of the plan; using it
is part of the command confirmed at Checkpoint 3.

## Resource and execution choices

- A file2file run needs accelerator memory for one shard at a time, and free
  disk for the whole output.
- `--multi_device` can reduce accelerator-memory pressure in the standard flow
  but is slower and is intended for common quantization flows without
  algorithms.
- Remote code is a decision of the standard flow only: the file2file flow
  reads `config.json` as data and executes no model code.

Validate `quant_plan.json` with `contracts/quant_plan.schema.json`. Keep
`requires_confirmation: true` until the user confirms the displayed decision
table at Checkpoint 2, then write `false`.
