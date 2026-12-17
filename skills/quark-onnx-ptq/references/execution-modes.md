# Execution modes

Use this reference at Step 3 to decide how the confirmed plan is executed, and
to record that decision in `quant_plan.json` and `run_manifest.yaml`.

## Provenance

Maintainer source paths in the Quark repository:

- `quark/experimental/cli/quark_onnx/onnx_ptq.py`
- `quark/experimental/cli/quark_onnx/helper_utils.py`
- `quark/onnx/quantization/api.py`
- `quark/onnx/quantization/config/config.py`

These paths are provenance only. At runtime, confirm the command surface with
`quark-cli onnx-ptq --help` and the API with the installed package.

## Choosing the mode

Prefer CLI mode. It keeps execution aligned with the installed Quark package and
avoids maintaining a second copy of a quantization runner. Fall back to
generated-script mode only when a concrete requirement cannot be expressed
through the CLI.

Use **CLI mode** when all of these hold:

- the graph has exactly one input, and
- calibration is satisfied by one of:
  - a folder of images in class-subdirectory layout whose preprocessing is
    resize + center-crop + ImageNet normalization, or matches a named timm
    model's transform, or
  - a text dataset for an ONNX LLM whose tokenizer sits in the same directory as
    the `.onnx` file, or
  - nothing at all, because the chosen preset needs no calibration data, and
- CPU calibration is acceptable.

Use **generated-script mode** when any of these hold:

- preprocessing differs from what the CLI's reader produces — letterboxing,
  a different normalization, BGR ordering, a non-square input, audio, text
  tokenized differently, or anything else model-specific;
- the graph has more than one input, or needs specific input names;
- the calibration data is a flat directory, a list of arrays, a video, or any
  layout other than ImageFolder;
- calibration must run on a GPU execution provider;
- the plan needs per-layer specs, extra options, or algorithm parameters the CLI
  does not expose.

State the deciding reason in one sentence and record it. If the reason is
uncertain, prefer generated-script mode and show the user the script — an
explicit script is always reviewable, whereas a CLI run that silently calibrates
on the wrong preprocessing is not.

## CLI mode

### What the CLI actually does with calibration data

The CLI picks exactly one reader, in this order:

1. `--calib_dataset_name` is set → an LLM reader. It loads the `pileval` text
   dataset, and reads the tokenizer from **the directory containing the
   `.onnx` file**, not from a separate argument. It uses `--hidden_size` and
   `--num_head` to shape the KV-cache inputs, with batch size 1 and sequence
   length 512 fixed in the helper. `--num_calib_data` applies here.
2. Otherwise `--calib_data_path` is set → an image reader built on
   `torchvision.datasets.ImageFolder`. **The folder must contain class
   subdirectories holding the images**; pointed at a flat directory the dataset
   refuses to construct, because it finds no class folder. The default transform
   is `Resize(dim)` → `CenterCrop(dim)` → `ToTensor()` →
   ImageNet mean/std normalization, where `dim` is `--calib_image_dim`. Passing
   `--model_name <TIMM_NAME>` replaces that with the named timm model's own
   transform, falling back silently to the default if the name does not resolve.
   The reader feeds the model's **first** input only, one sample per batch.
3. Otherwise no reader is used, and the run proceeds without calibration.

Two consequences worth stating to the user before Checkpoint 3:

- `--num_calib_data`, `--batch_size`, and `--workers` do not affect the image
  reader. The image reader consumes the whole ImageFolder dataset one sample at
  a time. Control the sample count by pointing `--calib_data_path` at a folder
  holding exactly the samples you want.
- The image reader swallows per-sample exceptions and reports exhaustion
  instead. An unreadable or undecodable image therefore truncates calibration
  silently rather than raising, and a preprocessing mismatch that still decodes
  shows up only as accuracy loss.

### Execution provider

`--device` selects the torch device used while tokenizing LLM calibration text.
It does **not** set the ONNX Runtime execution provider. Quark's configuration
defaults to `CPUExecutionProvider`, and the CLI does not override it, so CLI
mode calibrates on CPU. Do not promise a GPU calibration run in CLI mode; if the
user needs one, switch to generated-script mode.

### Configuration the CLI imposes on every preset

The CLI starts from the named preset and then overrides part of it. As of
current source it disables graph optimization, input-initializer removal, and
model simplification; forces symmetric activations and constant-B-only MatMul
handling; excludes `MatMul` and `Gemm` output quantization; and always writes a
GPTQ parameter block. A run through the Python API with the same preset name is
therefore not byte-identical to a CLI run. Mention this if the user is comparing
against an earlier API-based result.

### Command shape

```bash
quark-cli onnx-ptq \
  --input_model_path "<ABSOLUTE_INPUT_ONNX>" \
  --output_model_path "<ABSOLUTE_OUTPUT_ONNX>" \
  --config "<PRESET>" \
  --calib_data_path "<ABSOLUTE_CALIB_DIR>" \
  --calib_image_dim "<PIXELS>"
```

`--input_model_path` is the only required option. `--output_model_path` defaults
to `quantized.onnx` in the current directory, which is almost never what the
user wants — always pass it explicitly as an absolute path.

Add only what the plan confirmed: `--cle`, `--adaround` or `--adaquant` with
`--learning_rate` and `--num_iters`, `--calib_method`, `--exclude_nodes`,
`--exclude_subgraphs`, `--save_as_external_data`, `--include_sq` with
`--sq_alpha`, `--use_gptq`, `--include_rotation` with `--hidden_size`,
`--num_head`, `--use_random_had` and `--r_config_path`, `--use_moving_average`,
or `--use_crypto`.

Note that requesting rotation disables cross-layer equalization, so `--cle` and
`--include_rotation` together is a contradiction the CLI resolves in favour of
rotation. Do not emit both.

## Generated-script mode

Write the script into the user's working directory — never into an installed
package, a Quark source checkout, or anything under `examples/` or `tutorials/`.
Name it after the model, print the entire body to the user, and reference its
absolute path in the manifest.

### Structure

```python
#!/usr/bin/env python3
"""Quark ONNX PTQ for <MODEL>. Generated by quark-onnx-ptq; edit freely."""

import numpy as np
from onnxruntime.quantization.calibrate import CalibrationDataReader

from quark.onnx import Config, ModelQuantizer
from quark.onnx.quantization.config.custom_config import get_default_config

INPUT_MODEL = "<ABSOLUTE_INPUT_ONNX>"
OUTPUT_MODEL = "<ABSOLUTE_OUTPUT_ONNX>"
CALIB_DIR = "<ABSOLUTE_CALIB_DIR>"
NUM_CALIB = <N>


class ModelDataReader(CalibrationDataReader):
    """Yields {input_name: array} batches matching the model's declared inputs."""

    def __init__(self):
        self.samples = self._load()
        self.iterator = None

    def _load(self):
        # Model-specific preprocessing. Must produce the dtype and shape
        # recorded in model_analysis.json.
        raise NotImplementedError

    def __len__(self):
        return len(self.samples)

    def get_next(self):
        if self.iterator is None:
            self.iterator = iter(self.samples)
        return next(self.iterator, None)

    def rewind(self):
        self.iterator = None


def main():
    quant_config = get_default_config("<PRESET>")
    # Only the overrides the confirmed plan asked for:
    # quant_config.include_cle = True
    # quant_config.use_external_data_format = True
    # quant_config.nodes_to_exclude = [...]
    # quant_config.subgraphs_to_exclude = [([...], [...])]
    # quant_config.execution_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    quantizer = ModelQuantizer(Config(global_quant_config=quant_config))
    quantizer.quantize_model(INPUT_MODEL, OUTPUT_MODEL, ModelDataReader())
    print("Wrote", OUTPUT_MODEL)


if __name__ == "__main__":
    main()
```

Starting from `get_default_config("<PRESET>")` keeps the script faithful to the
named preset and to whatever that preset means in the installed version. Build a
`QConfig` from `QLayerConfig` and the per-dtype specs instead only when the plan
requires per-layer configuration that a preset cannot express.

### Data reader requirements

- Keys must be the exact input names from `model_analysis.json`, and arrays must
  match the recorded dtype and shape. A float64 array fed to a float32 input
  fails inside the session, not in the reader.
- Implement `__len__`. Quark's calibrators ask for the data size and raise when
  the reader does not provide it.
- `get_next` returns `None` exactly once, at exhaustion. Returning `None`
  immediately produces "no data is collected".
- Implement `rewind` so multi-pass algorithms can re-read the data.
- Do not swallow exceptions inside `get_next`. A visible traceback during
  calibration is more useful than a silently short run.

### Execution

```bash
python3 "<ABSOLUTE_SCRIPT_PATH>"
```

Run it from the environment that provides `amd-quark` and `onnxruntime`. The
script writes the quantized model, plus an `.onnx_data` file when external data
is enabled.
