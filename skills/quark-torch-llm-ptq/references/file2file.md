# file2file quantization

Use this reference when the confirmed plan sets `quant_flow: file2file`, and for
questions about file2file itself. file2file quantizes a safetensors checkpoint
one shard at a time through `ModelQuantizer.direct_quantize_checkpoint()`. The
model is never loaded whole, so peak memory follows the largest shard rather
than the model. Deciding whether a plan may use this flow belongs to
[`quant-plan.md`](quant-plan.md).

## Provenance

Maintainer source paths in the Quark repository:

- `quark/torch/quantization/api.py` (`ModelQuantizer.direct_quantize_checkpoint`)
- `quark/torch/quantization/file2file_quantization.py`
- `quark/torch/quantization/file2file_rotation.py`
- `quark/torch/quantization/weight_convert.py`
- `quark/torch/quantization/config/template.py` (`f2f_weight_converters`)
- `quark/experimental/cli/main.py` (the `quark-cli` subcommands)
- `docs/source/pytorch/file2file_quantization.rst`
- `examples/torch/language_modeling/llm_ptq/quantize_quark.py`

These are provenance, not runtime paths. The installed package defines what
runs.

## What it does to the checkpoint

- It quantizes weights only. There is no forward pass, so nothing that needs
  calibration data is computed.
- It writes the output itself and never calls the exporter. For the OCP
  microscaling schemes the result is byte-identical to the standard export.
  For others it is not: an INT4 or UINT4 output has no zero points, and its
  weights are packed and its scales laid out in another way, so Quark cannot
  load it. The run still succeeds and every validation check passes, so only
  the scheme check in [`quant-plan.md`](quant-plan.md) keeps such a scheme out
  of this flow.
- It does not reject a plan that needs calibration. Run with a scheme whose
  activations are static, it still writes the quantized weights and exports a
  configuration that declares the static activation quantizer, with no
  activation scale in the output. Only the plan keeps such a scheme out of this
  flow.
- It quantizes every tensor that looks like a Linear weight: a parameter named
  `weight` with two or more dimensions, not excluded, whose module name does
  not end in `norm` and does not contain `embed`. A per-layer override pattern
  lifts only that name test, so a broad pattern also captures the embedding
  tables it matches.
- A matrix stored under another name is not a Linear weight to that test. A
  fused expert tensor such as `experts.gate_up_proj` is copied through
  unquantized unless a weight converter turns it into `weight` tensors.
- It walks the source directory recursively and processes every `.safetensors`
  file below it. Keep experiment inputs, outputs, and anything else that holds
  safetensors out of the source directory.
- It deletes the output directory before writing when that directory already
  exists. The output directory must be new or dedicated to this run, and it
  must differ from the source directory.
- After the last shard it copies every other file and every subdirectory of
  the source to the output, except README Markdown files, then writes a new
  `model.safetensors.index.json` and a `config.json` that carries the
  quantization configuration. One unreadable file under the source fails the
  run at that point, after every shard is written.
- It can end without output and without an error. For an FP8 source on a
  device whose name does not start with `cuda`, and for a source directory
  with no safetensors, it logs the problem, returns, and still logs
  `File-to-file quantization completed`. Exit status and that line prove
  nothing: check that the output directory exists and holds the shards.

Source checkpoints may be floating point (BF16 or FP16) or already quantized.
These quantized sources are recovered to floating point first:

| Source `quantization_config.quant_method` | Extra requirement |
|---|---|
| none (BF16 or FP16) | None |
| `fp8` (weights with `_scale_inv` tensors) | Triton and a `cuda` device, which is also the spelling on ROCm; single device only |
| `compressed-tensors` | The `compressed-tensors` package, 0.19 or newer |
| `mxfp8` (may hold packed NVFP4 experts) | None |

A source with any other `quant_method` is not recovered, and the flow does not
reject it. Stop and ask before planning file2file on such a source.

## Adaptation path

Compare the tensor name patterns from the checkpoint inspection in
[`model-intake.md`](model-intake.md) with what file2file matches against
names:

- exclusion patterns and per-layer override patterns are globs, matched
  against the module name, which is the tensor name without its last segment;
- a weight converter applies to the tensors whose names end with its source,
  so the source `down_proj` takes `experts.down_proj` and leaves
  `shared_expert.down_proj.weight` alone.

file2file does not use the template's `kv_layers_name` or `q_layer_name`. Then
choose one path and record it as `adaptation_path` in the plan, with the
reason:

| Situation | `adaptation_path` | Action |
|---|---|---|
| Names match a registered template, with any `f2f_weight_converters` it carries | `direct` | Use the template as is; adjust `exclude_layers` only |
| No template for the `model_type`, or its patterns miss the real names | `external_template` | Register an `LLMTemplate` in the script; see [`algo-config.md`](algo-config.md) |
| One source tensor must be renamed or split, such as a fused `gate_up_proj`, and the template has no converter for it | `weight_converters` | Add `WeightConverter` entries in the script |
| Several sources merge into one tensor, a companion tensor cannot be found from its weight, or the stored dtype must change | `conversion_script` | Normalize the checkpoint first with a separate script |

A `WeightConverter` runs after recovery and before quantization, and takes one
source tensor. Registering a template replaces the registered one as a whole:
a template registered over a built-in one loses that template's
`f2f_weight_converters` unless the new template restates them, and the fused
experts then stay unquantized.

For an FP8 source, a `_scale_inv` tensor stored in another shard than its
weight is found through the index and needs no conversion. A sibling `.scale`
tensor and the companions of a compressed-tensors source must sit in the same
shard as their weight.

A conversion script must stream safetensors without loading the model, name
its `remap_name()` rule explicitly, check that every scale still pairs with its
weight, write shards and a rebuilt index into a new directory, and never rename
tensors in the source checkpoint in place.

Solve naming and layer-selection mismatches with these external adapters. Do
not edit an installed Quark package, a Quark source checkout, or an example
script, and write nothing under `examples/` or `tutorials/`. If the capability
is truly absent from Quark, say so and let the user decide; a Quark source
change needs its own unit test and review.

## The script

file2file has no `quark-cli` subcommand; its public entry point is the Python
API. Write the script as `run_file2file.py` in the user's working directory,
beside the workflow artifacts, and show its full body before Checkpoint 3. It
takes the paths on the command line so that the minimum-scale experiment and
the full run execute the same code, and it fixes every plan decision in its
body:

```python
"""file2file quantization, generated by the quark-torch-ptq workflow."""

import argparse
import json
from pathlib import Path

from quark.torch import LLMTemplate, ModelQuantizer

SCHEME = "<global_scheme>"
LAYER_CONFIG: dict[str, str] = {}  # layer_quant_config of the plan
EXCLUDE_LAYERS: list[str] | None = None  # None keeps the template defaults


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", nargs="+", default=["cuda"])
    args = parser.parse_args()

    config = json.loads((Path(args.model_dir) / "config.json").read_text(encoding="utf-8"))
    model_type = config.get("model_type") or config["architectures"][0]
    template = LLMTemplate.get(model_type)
    quant_config = template.get_config(scheme=SCHEME, layer_config=LAYER_CONFIG, exclude_layers=EXCLUDE_LAYERS)

    print(f"model_type={model_type} scheme={SCHEME} layer_config={LAYER_CONFIG}")
    print(f"model_dir={args.model_dir}")
    print(f"output_dir={args.output_dir}")
    print(f"exclude={quant_config.exclude}")
    ModelQuantizer(quant_config).direct_quantize_checkpoint(
        pretrained_model_path=args.model_dir,
        save_path=args.output_dir,
        weight_converters=template.f2f_weight_converters,
        device=args.device[0] if len(args.device) == 1 else args.device,
    )


if __name__ == "__main__":
    main()
```

Keep these properties when adapting it:

- The `if __name__ == "__main__":` guard is required. With several devices the
  work runs in spawned worker processes, which import the script again.
- Call only the public `quark.torch` API. Do not copy or patch a Quark example
  script.
- For `external_template`, build the `LLMTemplate` and call
  `LLMTemplate.register_template()` at module level, before `main()`. Give it
  `f2f_weight_converters` when the checkpoint stores fused expert tensors.
- For a confirmed rotation plan, pass `algorithm="rotation"` and a custom
  `RotationConfig` as `algo_configs={"rotation": ...}` to `get_config()`. A
  built-in rotation preset, where a template has one, is the offline form,
  which file2file rejects.
- Pass `keep_excluded_layers_as_original_model_state=True` to
  `direct_quantize_checkpoint()` only when the plan keeps the excluded layers
  of a quantized source in their source format.
- Print the model type, both directories, the scheme, and the exclusions, so the
  log records what ran.

Several devices quantize shards in parallel, one worker per device, with the
same result as one device. The run falls back to one device when a weight and
its companion tensors sit in different shards, when the index is missing, or
when the plan uses `weight_scale_groups`. A source with `quant_method: fp8` is
rejected on several devices. Speedup is bounded by the shard count, and each
worker still holds one whole shard on its device. Pass several devices, such
as `--device cuda:0 cuda:1`, only when the plan confirmed parallel shards.

## Minimum-scale experiment

The experiment is a gate: the full run must not start until the experiment's
output validates. It costs minutes and protects a run that costs hours.

Build the minimum input as a new directory in the user's working directory,
and give the experiment a scratch output directory there too. Neither may sit
under the source directory, which is walked recursively, or under the final
output directory, which is deleted when the full run starts. The script that
ships with this skill links the shards rather than copying them, each at its
path relative to the source, copies the top-level files of the source, leaves
everything else below it out, and filters the index to the linked shards. A
subdirectory appears in the linked input only where the index names a shard in
it. When the script fails it removes the directory again, so the command can be
repeated. `SKILL_DIR` is the directory that contains `SKILL.md`, and every path
is absolute:

```bash
python3 "$SKILL_DIR/scripts/build_linked_input.py" \
  "<SOURCE_DIR>" "<MIN_INPUT_DIR>" "<SHARD_1>" "<SHARD_2>"

python3 "<WORK_DIR>/run_file2file.py" \
  --model_dir "<MIN_INPUT_DIR>" --output_dir "<MIN_OUTPUT_DIR>" --device cuda
```

Link the shards the checkpoint inspection lists as the smallest set that holds
every tensor name pattern, and record them in the plan as `minimum_experiment`:

- That set holds each kind of tensor the full run meets: expert weights, fused
  or per expert, attention projections, routers or gates, shared experts, and
  excluded tensors.
- Do not choose shards by layer number. Shards are often filled by tensor size,
  so one decoder layer can span many of them, and layer 0 of an MoE model may
  hold no expert at all.
- For a quantized source the set also holds the companion tensors of every
  linked weight. Without its scale a weight is not recovered the way the full
  run recovers it, so the experiment would not exercise that path.

Validate the experiment's output as described below, with the minimum input
as the source. When validation fails, fix the template, the converters, or the
shard choice and run the experiment again. Leave the experiment directories in
place once it passes and name them in the result; remove them only when the
user asks.

## Hub sources

file2file reads a local snapshot. For a Hub repository, download one first
with `huggingface_hub.snapshot_download(repo_id=..., local_dir=...)`, which
needs the `huggingface_hub` package. The download is approved on its own at
Checkpoint 3 and runs first. Then run the checkpoint inspection of
[`model-intake.md`](model-intake.md) on the snapshot, complete the analysis,
and add `adaptation_path` and `minimum_experiment` to the plan. Show the exact
commands that follow from them and ask Checkpoint 3 again before the
experiment. A naming mismatch found there calls for another adaptation path
than `direct`, which is a plan change and returns to Checkpoint 2.

## Full run

Point caches at a filesystem with room before a long run, so it does not fill
the home quota:

```bash
export TMPDIR=/path/to/run/tmp
export TORCH_EXTENSIONS_DIR=/path/to/run/torch_extensions
export TRITON_CACHE_DIR=/path/to/run/triton_cache
```

Run the same script on the full checkpoint with the confirmed output
directory:

```bash
python3 "<WORK_DIR>/run_file2file.py" \
  --model_dir "<SOURCE_DIR>" --output_dir "<OUTPUT_DIR>" --device cuda
```

Read the source directory itself only when the checkpoint inspection reports
no subdirectory and no safetensors file outside the index. Otherwise build a
second linked input first, naming no shard so that every shard of the index is
linked, and pass it as `--model_dir`: file2file then meets neither a file it
cannot read nor safetensors that are not part of the model.

```bash
python3 "$SKILL_DIR/scripts/build_linked_input.py" "<SOURCE_DIR>" "<FULL_INPUT_DIR>"
```

Name each subdirectory left out in the result, and ask before copying one the
model needs into the output.

Run the script in the foreground and wait for it to exit, then confirm that
the output directory exists and holds one shard per source shard.

After a failure, inspect the output directory instead of assuming its state.
An error raised while shards are processed removes it. One raised earlier
leaves what was there before, or an empty directory. An interrupted or killed
run, or an error while the other files are copied or the configuration is
exported, leaves the quantized shards in place, possibly beside the source's
own `config.json` and index, which describe the unquantized model. Never treat
such a directory as a result; keep the log.

## Validate the output

Validate the experiment output and, later, the full output in the same way, in
two parts.

First, five structural checks that only a file2file output needs. The script
reads safetensors headers and the output `config.json`, never tensor payloads.
It prints `PASS` or `FAIL` for each check, with the first names that fail it,
and exits non-zero when one fails:

```bash
python3 "$SKILL_DIR/scripts/check_file2file_output.py" "<OUTPUT_DIR>"
```

| Check | What a failure means |
|---|---|
| The index lists every tensor in its shard | The index and the shards disagree; a loader will miss or misplace tensors |
| Every weight scale sits beside its weight | A quantized weight cannot be decoded from its own shard |
| Every Linear weight is quantized or excluded | A weight was silently left in floating point: a pattern did not match |
| No floating-point matrix sits outside the weights | A matrix that is not named `weight`, usually a fused expert tensor, was copied through unquantized: no weight converter split it |
| A static activation quantizer has its scales | The configuration declares a calibrated activation quantizer but no activation scale was written: the plan needed calibration and must not use file2file |

Second, the four checks in [`result-validation.md`](result-validation.md):
tensor patterns and dtypes, auxiliary files, `config.json`, and byte identity
of the excluded tensors. For the minimum-scale experiment, pass the minimum
input as the source. For the full run, pass the model directory itself, also
when the run read a linked full input.

A failed check blocks the full run and the result, unless the plan explains the
difference; then say so and record the explanation. Two differences are
explained by the plan: a matrix the plan excludes on purpose, and, for a source
that is already quantized, excluded weights that are recovered to floating
point because the run did not keep them in their source format. Report a check
that did not run as skipped, never as passed.

Record in `run_manifest.yaml`, under `inputs`, the `adaptation_path` and the
`script` path, and under `outputs` a `minimum_experiment` entry with its
`shards`, `status`, and `validation` result, plus the `status` and
`validation` result of the full run.
