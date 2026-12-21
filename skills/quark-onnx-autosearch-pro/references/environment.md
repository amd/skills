# Environment

Use this reference to confirm the environment before proposing a command, and to
report exact versions when something fails. This skill never installs or
upgrades anything on its own; it reports what is missing and asks.

## Provenance

Maintainer source paths in the Quark repository:

- `requirements.txt`
- `requirements-cli.txt`
- `pyproject.toml`
- `docs/source/install.rst`
- `quark/onnx/operators/custom_ops/build_custom_ops.py`

These paths are provenance only. At runtime, inspect the installed environment
rather than trusting any version written here.

## What the workflow needs

- Python 3.11 to 3.14.
- `onnx`, and exactly one `onnxruntime` variant.
- `amd-quark`.
- **`optuna`.** The search backend. It is imported lazily and there is no
  fallback.
- A C++ compiler, because Quark's ONNX custom-ops library is compiled on first
  import. Any search space reaching a block-format specification depends on that
  compile succeeding.
- Free disk proportional to the model size times the expected trial count.

Compare the installed `onnx` and `onnxruntime` with the ranges the installed
`amd-quark` declares, which the script below prints, rather than with a range
from memory. `onnx` is a base requirement; `onnxruntime` is declared only by the
`cli` extra, and its range applies to every variant.

## optuna is not optional, and its absence is misreported

The run imports `optuna` inside a `try` block and, on failure, **logs an error
and keeps going**. It then fails further in with a confusing message about an
unbound name — long after the user approved a search, and possibly after the
float model evaluation has already run.

Check it yourself before writing the script, and treat a failure as a blocker at
Step 3 rather than a runtime surprise:

```bash
python3 -c "import optuna; print('optuna', optuna.__version__)"
```

Some samplers are marked experimental by Optuna and emit a warning when the
sampler table is built. That warning is expected and is not a failure.

## Exactly one onnxruntime variant

`onnxruntime`, `onnxruntime-gpu`, and ROCm builds install into the same import
name. pip will happily install two of them; the result is that the wrong shared
library loads, and the failure appears much later as a missing execution
provider or an unexplained symbol error. Detect this before anything else, and
treat two installed variants as a blocking finding rather than a warning.

## Confirming the environment

```bash
python3 - <<'PY'
import importlib.metadata as md
import re
import shutil
import sys

print("Python:", sys.version.split()[0])
print("interpreter:", sys.executable)

# importlib.metadata normalizes names, so list each variant once.
variants = ["onnxruntime", "onnxruntime-gpu", "onnxruntime_rocm"]
installed = []
for name in ("onnx", "amd-quark", "optuna", *variants):
    try:
        version = md.version(name)
        print(f"{name}: {version}")
        if name in variants:
            installed.append(name)
    except md.PackageNotFoundError:
        print(f"{name}: MISSING")

if len(installed) > 1:
    print("BLOCKING: multiple onnxruntime variants installed:", installed)

try:
    declared = [line for line in md.requires("amd-quark") or []
                if re.split(r"[^\w.-]", line, maxsplit=1)[0].lower() in {"onnx", "onnxruntime"}]
    print("amd-quark declares:", declared)
except md.PackageNotFoundError:
    pass

print("quark-cli:", shutil.which("quark-cli") or "MISSING")

try:
    import onnxruntime as ort
    print("onnxruntime runtime:", ort.__version__)
    print("available providers:", ort.get_available_providers())
except Exception as exc:
    print("onnxruntime import failed:", repr(exc))
PY
```

Then confirm the pieces this run actually needs:

```bash
python3 -c "import optuna; print('optuna OK')"

# Only when the selected space can reach a block-format specification.
# The first run compiles the library and may take a while.
python3 -c "import quark.onnx.operators.custom_ops; print('custom ops OK')"
```

## Execution providers and devices

Check what the machine has before deciding what to promise:

```bash
# AMD
rocm-smi --showproductname 2>/dev/null | head -5

# NVIDIA
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv 2>/dev/null
```

Two different things depend on this, and they are worth separating for the user:

- **Calibration and inference** run through ONNX Runtime, so they depend on the
  provider list in the installed build.
- **Fast finetune** inside a trial uses the device named in the search space,
  independently of the provider list.

An accelerator present in the machine does not mean the provider is present in
the installed build, and a device named in the search space does not mean it
exists. Report what is available, what the plan requests, and what will actually
run. Gate the search space to CPU explicitly when there is no accelerator, and
say so — CPU fast finetune is far slower, which changes the wall-clock estimate
the user is being asked to approve.

## Disk

A search writes one quantized model per trial and keeps them. Measure free space
on the filesystem that holds the output directory, and compare it against the
model size times the expected trial count from the plan:

```bash
df -h "<ABSOLUTE_OUTPUT_PARENT>"
```

Surface the comparison at Step 3. Running out of disk mid-search wastes
everything already computed that was not captured in the study database.

## Custom-ops compilation

The compile runs against the local toolchain on first import. On Linux it needs
`g++`; on Windows it needs Visual Studio 2022 or newer with the desktop C++
workload. For GPU kernels, set `ROCM_PATH` or `CUDA_HOME` before the first
import so the compiler finds the headers — a library that compiled without them
works on CPU and fails on GPU.

The library is also built against a specific ONNX Runtime ABI. Changing the
`onnxruntime` version afterwards can produce symbol errors at load time; the fix
is to delete the cached artifact and re-import so it rebuilds.

## When something is missing

Report the interpreter path, the missing or conflicting package, and the
smallest install that unblocks the confirmed plan. Get approval before changing
the environment, then return to Checkpoint 3 and show the command again. Never
install packages merely to gather evidence, and never silently switch execution
provider, device, or budget to work around a mismatch.
