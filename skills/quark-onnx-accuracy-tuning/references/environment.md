# Environment

Use this reference before the first command (Checkpoint 1) and again before the
execution gate (Checkpoint 3). This skill never installs or upgrades anything on
its own: it reports what is missing and asks.

## Provenance

Maintainer source paths (provenance, not runtime paths): `requirements.txt`,
`pyproject.toml`, `docs/source/install.rst`,
`quark/onnx/operators/custom_ops/build_custom_ops.py`.

## What each step needs

| Step | Needs |
|---|---|
| 1. intake | `onnx` |
| 2. baseline | `amd-quark`, `onnx`, exactly one `onnxruntime` variant, `numpy`, the user's own dependencies |
| 3. plan | `amd-quark` (no quantization runs) |
| 4. stage 1 | as step 2, plus free disk and RAM |
| 4. stage 2 | as stage 1, plus `optuna` and `torch` (and a GPU for any `cuda:*` device) |
| BF16 / BFP16 / MX candidates | Quark's custom-op library, compiled and loadable |

## One probe

```bash
python3 - <<'PY'
import importlib.metadata as md, shutil, sys
print("python", sys.version.split()[0], sys.executable)
variants = ["onnxruntime", "onnxruntime-gpu", "onnxruntime_rocm"]  # md normalizes names; list each once
found = []
for name in ("amd-quark", "onnx", "numpy", "optuna", "torch", *variants):
    try:
        v = md.version(name); print(f"{name}: {v}")
        found += [name] if name in variants else []
    except md.PackageNotFoundError:
        print(f"{name}: MISSING")
print("onnxruntime variants:", found, "<- BLOCKER" if len(found) != 1 else "")
try:
    import onnxruntime as ort; print("providers:", ort.get_available_providers())
except Exception as e:
    print("onnxruntime import failed:", e)
try:
    import torch; print("torch GPU:", torch.cuda.is_available(), torch.version.hip or torch.version.cuda)
except Exception as e:
    print("torch:", e)
try:
    from quark.onnx.operators.custom_ops import get_library_path; print("custom ops:", get_library_path())
except Exception as e:
    print("custom ops: FAILED", e)
print("free disk (GB):", round(shutil.disk_usage(".").free / 1e9, 1))
PY
```

## Blocking findings

- **Two `onnxruntime` variants installed.** CPU, GPU and ROCm builds share one
  import name; the wrong shared library loads and fails later in confusing ways.
- **`optuna` missing when the space has a fine-tune block.** AutoSearchPro
  imports it lazily and logs, rather than raises, a failed import; the run then
  fails much later. Check before the gate.
- **A `cuda:*` fine-tune device with no visible GPU.** The run refuses it. Never
  rewrite it to `cpu` without telling the user: CPU fine-tuning is far slower.
- **Custom ops fail to load** while BF16/BFP16/MX are candidates: those configs
  would all fail. Drop the candidates or fix the build first.

## Disk, memory and time

- Disk: with `keep_models: best` (default), about two model sizes for stage 1, plus
  `finetune.n_trials` model sizes for stage 2 until the end of the run. With
  `keep_models: all`, one model per config and per trial.
- RAM: the run reads the calibration set once and keeps a decoded copy for the whole
  run. Each config and each trial then quantizes from a fresh copy of its own, so
  nothing one quantization does to the data reaches the next. Peak is about 2x the
  decoded calibration set in stage 1 and 3x in stage 2, on top of what Quark's
  calibration itself uses. For example, 512 float32 images of 3x224x224 are about
  0.3 GB per copy, and at 3x1024x1024 about 6.4 GB. If that does not fit, use fewer
  calibration samples.
- Time: `plan_configs.py` gives a lower bound from the measured float evaluation
  time. Quantization time per config is unknown until the first config finishes;
  `run_tuning.py` prints a running ETA. Say the first estimate is provisional.
- Calibration methods differ in cost. MinMax is cheapest, and LayerwisePercentile
  and MinMSE are the slowest. `CalibOptimizeMem: [false]` keeps Percentile-family
  statistics in RAM rather than on disk, which is faster when memory allows and
  does not change the result.

Quark's own execution provider for calibration defaults to CPU
(`ExecutionProviders`). Changing it can shift calibration numbers slightly; keep
it fixed across the whole search.
