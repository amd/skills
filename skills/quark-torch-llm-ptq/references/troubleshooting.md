# PTQ troubleshooting

Use this reference after a failed command. Do not retry before collecting the
exact command, exit status, full traceback, package versions, accelerator state,
and available memory.

## Provenance

Maintainer source paths in the Quark repository:

- `examples/torch/language_modeling/llm_ptq/quantize_quark.py`
- `examples/torch/language_modeling/llm_ptq/requirements.txt`
- `quark/torch/quantization/file2file_quantization.py`
- `quark/torch/quantization/config/config.py`
- `quark/torch/quantization/config/template.py`
- `quark/torch/utils/llm/model_preparation.py`
- `quark/torch/utils/llm/compatibility.py`

The paths are provenance only. Diagnose with the installed environment and this
skill's artifacts.

## Evidence snapshot

```bash
python3 "$SKILL_DIR/scripts/check_environment.py"
```

`SKILL_DIR` is the directory that contains `SKILL.md`. The script reports the
interpreter, the package versions, whether `torch`, `transformers`, and `quark`
import, with the error when one does not, the accelerator state, and the
Transformers range that `amd-quark[cli]` declares. Use `nvidia-smi` or
`rocm-smi` when available. Do not install packages or change the environment
merely to gather evidence.

## Failure patterns

### Import or environment

- `No module named 'quark'`: wrong interpreter/environment or `amd-quark` is
  absent. Show the interpreter path before proposing installation.
- `torch.cuda.is_available() == False`: CPU-only/mismatched PyTorch build,
  unavailable device, or driver/runtime issue. Distinguish these before
  reinstalling.
- `quark-cli torch-llm-ptq` reports missing dependencies: the entry point comes
  with `amd-quark`, its dependencies with `amd-quark[cli]`. Install or repair
  the extra only after approval. The file2file flow does not need it.

### Model/config loading

- Hub access failure: verify the repository ID, authentication, and network.
- Unrecognized custom model code: ask whether the model repository is trusted
  before omitting `--no_trust_remote_code` from the command.
- Tokenizer failure: verify tokenizer assets and model-specific dependencies.
- Unsupported `model_type`: compare with
  `LLMTemplate.list_available()`. Do not patch the installed CLI during this
  workflow.

### Transformers compatibility

The supported Transformers range is the one the installed `amd-quark[cli]`
declares for `quark-cli`. The evidence snapshot prints it from the package
metadata; do not assume one.

Quark's compatibility checker also detects model code that uses APIs removed
after specific releases, including `seen_tokens`, `get_max_length`, and
`get_usable_length`. The model's own `config.json` may provide a version hint.

Do not blindly upgrade or downgrade. Report:

1. installed Transformers version;
2. model-declared version;
3. exact missing/deprecated API;
4. the `amd-quark[cli]` range read above;
5. smallest compatible change.

### Memory and device failures

- OOM during load with one visible accelerator: the model does not fit as
  loaded. Consider freeing memory or using `--multi_device`.
- OOM during calibration/quantization: reduce `num_calib_data`, sequence length,
  or batch size only after documenting the accuracy tradeoff.
- Huge multi-device MoE runs can exhaust Linux memory mappings and surface
  misleading OOM/resource errors. Capture `vm.max_map_count`; changing it is a
  privileged system mutation and requires explicit approval.
- On ROCm, keep `--device cuda` but use `HIP_VISIBLE_DEVICES` for pinning.

### Quantization configuration

- Invalid scheme: query `LLMTemplate.get_supported_schemes()` in the installed
  package; do not rely on a static count.
- Algorithm failure or missing built-in config: verify that the algorithm is
  registered and has a built-in configuration for the current model.
- Layer override has no effect: verify the wildcard against actual module naming
  for that architecture.
- Unexpected quantization of excluded layers: remember that an explicit
  `--exclude_layers` replaces template defaults, and an empty occurrence
  disables exclusions. A template file that omits `exclude_layers_name` has the
  same effect: it replaces the registered template as a whole.

### Algorithm configs and templates

- `ValueError: Unsupported algorithm: X`: check the spelling against
  `get_supported_algorithm_types()`. The installed list is authoritative.
- `NotImplementedError: No built-in <algo> configuration is available for the
  '<model_type>' architecture`: the template exists but has no preset for that
  algorithm. Supply one; this does not mean the algorithm is unsupported.
- `ValueError: AMD Quark does not support using GPTQ/GPTAQ/Qronos with
  desc_act=True and static_groups=False`: set `static_groups=True`, or set
  `desc_act=False`.
- `ValueError: ... importance_weighting=True ... needs static_groups=True`: set
  `static_groups=True`, or drop `importance_weighting`.
- `ValueError: Layer '<name>' uses gguf_iq2_xxs, which needs an importance
  matrix, but GPTQ gives one only to the layers of model.layers that
  inside_layer_modules selects`: add the layer to `inside_layer_modules`, or
  give it another format through `layer_quant_config`.
- Calibration touches zero layers, or the AWQ scale search finds nothing: a
  `scaling_layers` or `inside_layer_modules` pattern matched no real module
  name. This is common with MoE glob typos and with Llama-style names assumed
  on another architecture. Verify names against the live model, not memory.
- `There is no model template defined for the model type`: register a template
  as described in `algo-config.md`. For `--template_file`, an unknown key or a
  `model_type` that differs from the model's is rejected before loading.
- `No built-in <algo> configuration` after adding `--template_file`: the file
  replaced the registered template and lists no config for that algorithm. Add
  one for every algorithm `--quant_algo` names.
- `Unknown algorithm name smoothquant` in a template file: the entry is keyed
  `smoothquant`, but its `name` field is `smooth`.

### file2file

- Source shards incomplete, or the index disagrees with them: repair the
  checkpoint before quantizing. The intake inspection shows the mismatch.
- A weight stays in floating point without being excluded: an exclusion or
  override pattern matched something it should not, or the tensor is not named
  `weight`. Fix the adapter and run the minimum-scale experiment again; do not
  edit Quark source.
- Fused expert tensors such as `gate_up_proj` stay in floating point: no weight
  converter split them. A template registered over a built-in one drops the
  built-in `f2f_weight_converters`; restate them.
- A sibling `.scale` tensor, or a companion of a compressed-tensors source,
  sits in another shard than its weight: the source needs a conversion script
  first. A `_scale_inv` tensor of an FP8 source may sit in another shard; it is
  found through the index.
- The run ends normally and logs `File-to-file quantization completed`, but
  the output directory is missing: either the source directory holds no
  safetensors, or the source is FP8 and the `--device` value does not start
  with `cuda`. The log then also says `FP8 model dequantization requires a
  CUDA device`; pass `cuda`, which is also the spelling on ROCm.
- `ImportError: FP8 dequantization requires Triton`: install Triton for an FP8
  source, after approval. With several devices an FP8 source is rejected
  outright; use one device.
- `AssertionError: qscheme for <layer> must not be None`: the scheme is a
  `gguf_*` one, or `mx6`, `mx9`, or `bfp16`, none of which file2file can
  write. Change the flow or the scheme.
- Quark's importer rejects a file2file output, with `The loaded checkpoint
  misses the keys [...zero_point...]`, `[...input_scale...]`, or
  `dequantize_float8_e5m3_v2 expected uint8 input`: file2file does not write
  that scheme the way the exporter does, and the scheme check reports
  `not_reloadable` for it. The output is not a Quark export; run the standard
  flow.
- Rotation raises for a trainable, offline R1, R3, or random configuration:
  file2file applies only fixed Hadamard rotation, given as a custom
  `RotationConfig`. Change the plan or the flow.
- `shutil.Error` with `Permission denied` after the last shard: file2file
  copies every subdirectory of the source, and one file there, often under
  `.cache`, is not readable. The output then holds the quantized shards,
  possibly beside the source's own `config.json` and index; it is not a result.
  Run on a linked input that holds every shard instead, as `file2file.md`
  describes.
- After a failure the output directory may be gone, untouched, or partial,
  depending on where the run stopped. Inspect it; never treat it as a result.
  The source is never modified. Keep the log and the manifest.
- Out of memory on one shard: each worker holds one whole shard on its device,
  so a shorter device list does not help. Use a device with more free memory,
  or `cpu` when the source is not FP8.
- The exported `config.json` declares a static activation quantizer but the
  shards hold no activation scale: the plan needed calibration and should not
  have used file2file. Return to Checkpoint 2.

### Export/output

- Permission or disk error: verify parent permissions and free space without
  deleting user data.
- Output in an unexpected directory: regenerate the command with an absolute
  `--output_dir`; use an absolute `--model_dir` for local models as well.
- Missing output after exit code zero: inspect logs and the Hugging Face
  safetensors output; do not report success.
- Another user or a service cannot read the quantized model: both flows can
  leave the safetensors files readable by their owner only, mode `0600`, beside
  other files that everyone can read. Check the mode when the output is shared,
  and change it only with the user's approval.

### Validation

- The self-test exits non-zero: the scripts under `scripts/` are incomplete or
  damaged. Report that and run no check.
- A check cannot run because the source checkpoint or the exclude rules are
  missing: report it as skipped with the reason, never as passed.
- `auxiliary` reports tokenizer files as mismatched after the standard flow:
  the CLI saves the tokenizer again. Show which files differ and let the user
  judge; do not copy files over the output without approval.
- `config` reports mismatches: keys outside `quantization_config` changed. List
  each key with both values. After the standard flow, another
  `transformers_version` and keys that version renames or adds come from
  saving the configuration again, as `result-validation.md` explains.
- `md5` reports a mismatch: a tensor that should have stayed untouched was
  altered. Unless the plan explains it, as it does for the excluded weights of
  a quantized source that file2file recovered to floating point, do not accept
  the output; compare the exclusions the run applied with the plan and return
  to Checkpoint 2.
- `fuzzy` shows one pattern with several dtypes: part of that family was left
  unquantized or quantized differently. This is correct only when the plan
  asked for mixed precision.

## Recovery protocol

1. Classify the failure as environment, load, compatibility, memory,
   configuration, quantization, or export.
2. Tie the diagnosis to concrete evidence.
3. Propose the smallest bounded change and state side effects.
4. Get confirmation before package, environment, system, or artifact mutation.
5. Return to the affected checkpoint, update the plan and manifest, show the
   revised exact command, and obtain execution approval again.
6. Preserve failed artifacts and logs. Never patch or bypass the installed
   `quark-cli` or package, and never retry blindly.
