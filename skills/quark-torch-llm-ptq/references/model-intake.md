# Model intake

Use this reference to produce `model_analysis.json` without loading model
weights. Read configuration, file listings, and safetensors headers only:
loading weights is slow and memory-heavy, and belongs to the quantization run.

## Provenance

Maintainer source paths in the Quark repository:

- `examples/torch/language_modeling/llm_ptq/quantize_quark.py`
- `quark/torch/quantization/config/template.py`
- `quark/torch/quantization/file2file_utils.py`
- `quark/torch/utils/llm/model_preparation.py`
- `quark/torch/utils/llm/compatibility.py`

These paths document provenance only. At runtime use the installed package,
model metadata, and files in this skill directory.

## Safe inspection

First classify the model source:

- Local: verify the directory and `config.json`, then run the checkpoint
  inspection below. It reads `config.json` as data, with its sub-configs, and
  the safetensors headers, and prints the architecture facts with the
  checkpoint facts, the files beside the shards, and whether the configuration
  declares custom code.
- Hugging Face Hub: read the configuration with `AutoConfig.from_pretrained`
  and the repository ID, as below. Network access and custom remote code
  require user awareness. Do not download weights during intake; record that no
  local snapshot exists yet.

```bash
python3 - <<'PY'
import json
from transformers import AutoConfig

config = AutoConfig.from_pretrained("<REPO_ID>", trust_remote_code=False)
# A multimodal model keeps most architecture facts in a sub-config such as text_config.
print(json.dumps(config.to_dict(), indent=2, default=str))
PY
```

If configuration loading requires custom code, explain that
`trust_remote_code=True` executes code from the model repository and ask before
enabling it. If the user declines, keep `trust_remote_code` false, set
`analysis_status: partial`, and name the facts that could not be read.

## Checkpoint facts

For a local checkpoint, read the header of every safetensors shard with the
script that ships with this skill. A header holds tensor names, dtypes, and
shapes, so the script needs only the standard library and reads no tensor
payload. `SKILL_DIR` is the directory that contains `SKILL.md`:

```bash
python3 "$SKILL_DIR/scripts/inspect_checkpoint.py" "<MODEL_DIR>"
```

Record what it prints under `checkpoint` in `model_analysis.json`:

- `location`: `local`, or `hub` when only a repository ID is known;
- `safetensors_files` and `has_index`, and any safetensors file that the index
  does not name or that repeats tensors of another file;
- every subdirectory of the model directory, with its unreadable files and any
  safetensors inside it;
- `source_format`: the source `quant_method`, or the floating-point dtype of the
  weights such as `bf16` when the source is not quantized;
- the modules with numbered children, such as decoder layers, vision blocks,
  and experts, with their ranges;
- the smallest shard set that holds every tensor name pattern, which the
  minimum-scale experiment of the file2file flow links;
- whether any weight sits in another shard than its companion tensors, which
  limits file2file to one device.

Then compare the tensor name patterns it lists with the registered template of
the `model_type`, which two more commands print, and record the result:

```bash
python3 "$SKILL_DIR/scripts/quark_support.py" template "<MODEL_TYPE>"
python3 "$SKILL_DIR/scripts/quark_support.py" converters "<MODEL_TYPE>"
```

- whether each exclusion pattern of the template matches real names, and which
  patterns match nothing. A pattern is a glob matched against the module name,
  that is, the tensor name without its last segment. The same holds for
  `kv_layers_name`, which matters only when KV-cache quantization is planned;
- whether expert weights are stored fused: a pattern with no `weight` leaf and
  a first shape of three dimensions, such as `experts.gate_up_proj`. Say
  whether a converter of the template has it as its source: a converter
  applies to the tensors whose names end with its source. Without one, the
  file2file flow copies such a tensor through unquantized.

A source that is already quantized shows companion tensors beside its weights,
such as `weight_scale_inv`, `weight_scale`, or `weight_packed`, and usually a
`quantization_config` in `config.json`, at the top level or in a sub-config.
Add a risk when the index is missing, when it disagrees with the shards, when
the weights are not safetensors, or when the source `quant_method` is not one
that [`file2file.md`](file2file.md) lists as recovered.

The directory walk is recursive, as the file2file flow's own walk is. A stray
safetensors file, in a subdirectory or beside the shards, makes the first line
count more shards than the index names, and a copy of a shard also shows as
tensors stored in more than one file. file2file would quantize every one of
them and write files of the same name over each other. A model downloaded from
the Hub with a local directory keeps a `.cache` subdirectory of download
records; file2file would copy it, and fails if it cannot read one file in it.

For a Hub repository these facts stay unknown until a local snapshot exists.
Record `location: hub`, leave out what could not be read, and add a risk that
names the open facts.

## Template and loading facts

Do not copy a historical template count into the analysis. The installed Quark
version is authoritative:

```bash
python3 "$SKILL_DIR/scripts/quark_support.py" list
```

Compare `model_type` with its `templates` line. A missing template is a high-risk or
partial analysis. Record the missing template and ask the user how to proceed
rather than modifying the installed CLI. If `amd-quark` is not installed yet,
record template support as unverified in a `partial` analysis rather than
reporting the model as unsupported.

Current Quark loading code has architecture-specific paths. Examples include:

- `mllama` and `llama4` conditional-generation loaders.
- `gpt_oss` loading with `Mxfp4Config(dequantize=True)`.
- `deepseek_vl_v2` through `AutoModel`.
- current multimodal and MoE families through their matching Transformers
  classes and preprocessing replacements.

Record architecture and version evidence from the model configuration. The
supported Transformers range is the one the installed `amd-quark[cli]` declares
for `quark-cli`. `python3 "$SKILL_DIR/scripts/check_environment.py"` prints it
from the package metadata, with the installed versions; use its
`Transformers range` line rather than memory or an example's requirements file.

Judge the installed Transformers against that range, not a remembered one. If
`amd-quark` is not installed yet, record the range as unverified; the
environment check before execution confirms it. An unverified range is a risk
of the analysis, not a reason to mark it `partial`. Some architecture classes
additionally have minimum versions in model preparation (for example Llama 4,
GPT-OSS/Granite MoE, Qwen3 VL MoE, and Qwen3.5 families). Do not generalize
those examples into one minimum for every model.

## Quantization targets

The schema fixes the shape. Required are `analysis_status`, `model.model_path`,
`model.model_type`, `quantization_targets.linear_layer_count`,
`quantization_targets.exclude_defaults`, and a `risks` array whose entries each
carry `severity` and `message`. Put the facts below inside that shape; extra
properties are allowed, but renaming a required one is not. Leave out an
optional property whose value you could not determine: the schema rejects
`null` for it.

Record:

- `model_type`, loading architecture, hidden-layer count, hidden size, and
  optional expert count;
- whether modality sub-configs such as `vision_config`, `audio_config`,
  `image_config`, or `video_config` are present;
- whether the model is MoE or has fused/pre-quantized expert tensors;
  `has_non_linear_experts` is true when the experts are stored fused, as one
  tensor per layer;
- template-provided default exclusions (often, but not always, `lm_head`);
- estimated quantizable linear count and how it was estimated. Count what the
  template's default exclusions leave for quantization. A fused expert tensor
  that a converter splits counts as its per-expert weights: the expert count,
  which is its first dimension, times the targets of the converter;
- local/remote source, model size estimate, and trust-remote-code decision;
- the checkpoint facts above, which the plan needs to choose the execution flow.

Do not use one hard-coded formula for all architectures. Dense decoder blocks,
fused QKV projections, multimodal wrappers, and MoE experts differ. If a
reliable count cannot be derived from config alone, use a conservative estimate
and explain it. Do not load full weights during intake.

## Compatibility and risks

Add structured risks for:

- unregistered or ambiguous `model_type`;
- installed Transformers outside the range `amd-quark[cli]` declares;
- model-declared Transformers version mismatch;
- use of APIs known to vary by Transformers version;
- custom remote code;
- memory pressure, huge MoE models, or likely need for multi-device execution;
- MoE experts held as fused tensors rather than per-expert linear modules:
  Quark replaces those expert modules before quantizing them, but only for the
  expert classes the installed version registers, so experts from custom remote
  code may stay unquantized;
- pre-quantized inputs;
- template patterns that match no tensor name, and fused expert tensors that
  no converter of the template takes;
- a missing or inconsistent safetensors index;
- missing tokenizer/config/safetensors files for a local model.

Use `analysis_status: partial` whenever a material fact is unavailable.
Otherwise use `complete`. Validate the result with
`contracts/model_analysis.schema.json`, then show a summary and wait at
Checkpoint 1.
