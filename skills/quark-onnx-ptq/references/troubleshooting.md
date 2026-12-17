# PTQ troubleshooting

Use this reference after a failed command. Do not retry before collecting the
exact command, exit status, full traceback, package versions, the available and
requested execution providers, the preset name, the model path and size, and the
calibration data source.

## Provenance

Maintainer source paths in the Quark repository:

- `quark/onnx/quantization/input_check.py`
- `quark/onnx/calibration/calibrators.py`
- `quark/onnx/quantization/api.py`
- `quark/onnx/operators/custom_ops/build_custom_ops.py`

The paths are provenance only. Diagnose with the installed environment and this
skill's artifacts.

## Evidence snapshot

This captures import and provider state specifically. For a fuller picture of
versions and variant conflicts, use the check in `environment.md`.

```bash
python3 - <<'PY'
import shutil
import sys

print("Python:", sys.version)
print("interpreter:", sys.executable)
print("quark-cli:", shutil.which("quark-cli") or "MISSING")
for name in ("onnx", "onnxruntime", "quark"):
    try:
        module = __import__(name)
        print(name, getattr(module, "__version__", "unknown"))
    except Exception as exc:
        print(name, "IMPORT FAILED:", repr(exc))
try:
    import onnxruntime as ort
    print("providers:", ort.get_available_providers())
except Exception:
    pass
try:
    import quark.onnx.operators.custom_ops  # noqa: F401
    print("custom ops: OK")
except Exception as exc:
    print("custom ops FAILED:", repr(exc))
PY
```

Use `nvidia-smi` or `rocm-smi` when available. Do not install packages or change
the environment merely to gather evidence.

## Failure patterns

### Import or environment

- `No module named 'quark'` or `No module named 'onnxruntime'`: wrong
  interpreter, or the package is genuinely absent. Show the interpreter path
  before proposing an install.
- Two `onnxruntime` variants installed: the wrong shared library loads. This is
  the cause behind many provider and symbol errors. Removing all variants and
  installing exactly one is the fix, and it needs user approval.
- `quark-cli` missing while `quark` imports: the environment has `amd-quark` but
  not the `[cli]` extra, or the active shell resolves a different environment.
- Custom-ops compile failure: usually a missing C++ toolchain, or `ROCM_PATH` /
  `CUDA_HOME` unset for a GPU build. Report the compiler error rather than
  retrying the import.
- Symbol or ABI errors loading the custom-ops library: it was built against a
  different ONNX Runtime. Deleting the cached artifact and re-importing rebuilds
  it.

### Execution provider

- A requested provider absent from `get_available_providers()`: the installed
  build does not carry it. Distinguish this from a provider that is available
  but not requested — Quark's configuration defaults to `CPUExecutionProvider`,
  and CLI mode never changes that, so a GPU-capable install can still calibrate
  entirely on CPU.
- No accelerator utilization during a run that was expected to use one: check
  the configured provider list before suspecting the driver.
- Provider library fails to load: the toolkit or driver version does not match
  the `onnxruntime` build. Report both versions.

Never resolve a provider gap by switching the plan to CPU without saying so and
getting agreement.

### Model loading and shapes

- Input model not found: verify the absolute path.
- ONNX checker validation error: the graph itself is invalid. Localize with
  `onnx.checker.check_model`; this is an export problem upstream of Quark.
- Protobuf "exceeds 2GB": the model needs external data. Both reading and
  writing must be configured for it.
- External data file not found: the `.onnx` was moved without its weight blobs,
  or the recorded relative location no longer resolves.
- Shape inference failure or unresolved symbolic dimensions: fix shapes before
  quantizing rather than working around it in the data reader.

### Calibration

- A reader without `__len__`: Quark's calibrators need the data size up front.
- "No data is collected": the reader returned `None` on its first call. In CLI
  mode with an image folder this usually means every sample failed to decode or
  transform — the reader swallows per-sample exceptions and reports exhaustion
  instead of raising.
- A dataset that refuses to construct because it found no class folder: the
  CLI's image reader needs class subdirectories, and was given a flat directory
  of images. Either restructure the folder or switch to generated-script mode.
- Input name or dtype mismatch: the reader's keys must equal the model's
  declared input names, and the arrays must match the declared dtypes. Compare
  against `model_analysis.json`.
- Shape mismatch: the reader must produce the model's declared shape, including
  the batch dimension, and must concretize any symbolic dimension.
- Unsupported calibration method: the name does not resolve in the installed
  enum. Check the spelling against the installed package.
- OOM during calibration: reduce the number of samples first, then the batch
  size, then enable Quark's memory- or disk-optimized calibration path. Document
  the accuracy tradeoff before reducing samples.

### Quantization configuration

- Unknown preset name: `get_default_config` raises on names outside
  `DefaultConfigMapping`. List the installed names rather than guessing.
- Wide-bit types rejected: 16-bit and 32-bit quantization requires the QDQ
  format rather than the operator format.
- Fast finetune rejected for 4-bit weights: AdaRound and AdaQuant do not support
  INT4/UINT4. Use a different accuracy strategy.
- A quantization override naming a tensor that is not in the graph: the name is
  stale, usually because it came from the pre-preprocessing graph.
- Per-channel override on a type that does not support it: remove the
  per-channel request for that entry.
- Exclusions apparently ignored: node names must match the graph the quantizer
  sees, after any preprocessing pass. Dump the post-preprocessing graph and
  re-derive them.
- Crypto mode with a file path: encrypted quantization takes a loaded model
  object, not a path.

### Algorithms

- Fast-finetune device mismatch: the requested optimization device is not backed
  by an available provider.
- AdaRound or AdaQuant diverging to NaN: lower the learning rate, and consider
  running cross-layer equalization first.
- GPTQ shape mismatch: the group size must divide the weight's reduction
  dimension.
- SmoothQuant alpha outside its valid range: keep it within `[0, 1]`.
- Rotation configuration incomplete: rotation needs its pair definitions, and it
  disables cross-layer equalization.

### AMD NPU targets

- Power-of-two scale validation failure: a non power-of-two calibration method
  was used. The `XINT8` preset already defaults to the correct method, so this
  usually means an explicit override undid it.
- Unsupported op for the NPU CNN backend: fold or replace it during
  preprocessing; it cannot be fixed at quantization time.
- Layout mismatch: the NPU CNN target expects NHWC, and most exports are NCHW.
  Convert before quantizing, then re-run intake because node names change.

### Export and output

- Permission or disk error on the output path: verify parent permissions and
  free space without deleting user data.
- Quantized model above 2 GB without external data enabled: the run fails at the
  final write, after all the expensive work. Re-run with external data enabled.
- Output written to an unexpected location: the CLI's output path defaults to
  `quantized.onnx` in the current directory. Regenerate the command with an
  absolute path.
- Exit status zero but no output file, or an output with no quantization nodes:
  do not report success. Inspect the file and the log.

## Recovery protocol

1. Classify the failure as environment, provider, model, calibration,
   configuration, algorithm, NPU-target, or export.
2. Tie the diagnosis to concrete evidence.
3. Propose the smallest bounded change and state its side effects, including
   cascading ones — changing `onnxruntime` forces a custom-ops rebuild, and
   moving `onnx` outside its supported range can break QDQ insertion.
4. Get confirmation before package, environment, system, or artifact mutation,
   and before any re-run long enough to matter.
5. Return to the affected checkpoint, update the plan and manifest, show the
   revised exact command or script, and obtain execution approval again.
6. Preserve failed artifacts and logs. Never patch or bypass the installed
   `quark-cli` or the installed package, and never retry blindly.
