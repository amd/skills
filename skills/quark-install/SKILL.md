---
name: quark-install
description: >
  Installs or verifies AMD Quark and ensures the selected Python environment has an accelerator-matched PyTorch. Applies to "install Quark", "set up Quark", "pip install amd-quark", Quark dependency or import failures, ModuleNotFoundError for quark, and Quark kernel compiler errors. Also use to install or repair only the PyTorch build that Quark runs on, such as "set up PyTorch for Quark on this ROCm machine", a torch build that does not match the GPU, or "torch.cuda.is_available() returns False", or only the ONNX Runtime build that Quark's ONNX flow runs on, such as "set up onnxruntime for Quark", "onnxruntime-gpu vs onnxruntime", or two onnxruntime variants installed together. Defaults to GPU and requires explicit confirmation before CPU mode. Covers PyPI universal, exactly matched native, local-wheel, and local-source installs. Does not handle PyTorch or ONNX Runtime installs unrelated to Quark, or quantization.
---

# Quark Install

## Purpose

Install or verify `amd-quark` in one Python environment: detect the hardware, make sure PyTorch matches it, choose the smallest safe Quark install, get approval, run it, and verify the requested capabilities. A request to install or repair only the PyTorch build that Quark runs on follows the same flow and stops once PyTorch is verified. A request to install or repair only the ONNX Runtime build that Quark's ONNX flow runs on does the same for ONNX Runtime, following the [ONNX Runtime Rules](#onnx-runtime-rules).

## Prerequisites

- Python 3.11, 3.12, 3.13, or 3.14 and PyTorch 2.2 or newer. The `amd-quark` wheel does not install PyTorch.
- GPU support depends on the selected PyTorch build and Quark wheel. Record the actual runtime, host kernel and driver, and GPU architecture (`gfx...` from `gcnArchName` on AMD); verify compatibility with that environment instead of assuming a fixed ROCm version or GPU target.
- No container image is required. In a container, record its image name or digest when available and verify GPU device access.
- Inspect and preserve `QUARK_ACCELERATOR`, `PYTORCH_ROCM_ARCH`, `QUARK_BUILD_DISABLE_JIT_FALLBACK`, `HSA_OVERRIDE_GFX_VERSION`, `HIP_VISIBLE_DEVICES`, and `CUDA_VISIBLE_DEVICES`. Put any required change in the confirmed plan. Report `PIP_EXTRA_INDEX_URL` only as set or unset because its value may contain credentials.

## Inputs

- Python interpreter to modify: the active one by default, always resolved to an absolute path (`<PYTHON>` below).
- Quark source: an existing install, PyPI, an AMD native-wheel index, a local wheel, or a local source directory. Default to the universal PyPI wheel.
- Optional version constraint.
- Compute mode: GPU by default; CPU only after the user confirms it explicitly.
- Capabilities to verify: basic Quark import, Quark PyTorch kernels, ONNX custom operators, an ONNX Runtime execution provider, or `quark-cli`.

## Outputs

At a terminal outcome, write `quark_install_result.json` in the user's working directory and validate it against [`references/contracts/quark_install_result.schema.json`](references/contracts/quark_install_result.schema.json).

- `status: "ok"` only when installation and every requested verification pass. An install exit code or a build tag proves neither.
- `status: "skipped"` when a suitable existing install is verified or the user declines changes.
- `status: "failed"` with the exact failing command and error.
- Record `quark_version`, `install_source`, `extras_installed`, `verification`, `failure_reason`, the resolved interpreter, the imported Quark module path, the PyTorch version and backend, GPU availability, whether CPU mode was confirmed, the exact executed commands, and the `pip check` result.
- Set unrequested optional checks and unchecked `extras_installed` entries to `null`; do not report `llm_ptq_deps: true` merely because `quark-cli --help` works.
- For a PyTorch-only request, apply these statuses to the PyTorch change. Set `quark_version` to the installed version, or `null` when `amd-quark` is not installed.
- For an ONNX Runtime-only request, apply them to the ONNX Runtime change in the same way, and also record `environment.onnxruntime_package`, `environment.onnxruntime_version`, `environment.onnx_version`, `environment.onnxruntime_providers`, and `verification.onnxruntime_provider_ok`.

## Installation Rules

- **One interpreter.** Run every pip command as `"<PYTHON>" -m pip`, never unqualified `pip` or `sudo pip`.
- **Approval.** Read-only inspection needs none. Do not install, upgrade, uninstall, invoke a system package manager, or compile an optional component until the user approves the exact commands shown.
- **GPU readiness.** A CUDA/ROCm build tag alone is insufficient: require `torch.cuda.is_available()`, a positive device count, and a successful tensor operation on `cuda` (PyTorch uses this device spelling for both CUDA and ROCm).
- **PyTorch first.** Resolve and verify PyTorch before installing Quark. Install a GPU build only from the official index matching the detected CUDA/ROCm support: query the available versions, then choose a Python-compatible stable release satisfying `torch>=2.2`. In confirmed CPU mode, use the official CPU index instead of an unqualified PyPI install:

  ```bash
  "<PYTHON>" -m pip index versions torch --index-url "https://download.pytorch.org/whl/<GPU_INDEX>"
  "<PYTHON>" -m pip install "torch==<VERSION>" <COMPANIONS> --index-url "https://download.pytorch.org/whl/<GPU_INDEX>"
  "<PYTHON>" -m pip install "torch==<VERSION>" torchvision torchaudio --index-url "https://download.pytorch.org/whl/cpu"
  ```

- **Companion packages.** `<COMPANIONS>` is `torchvision` on ROCm and `torchvision torchaudio` on CUDA. Installing them in the same command makes pip resolve builds that match `torch` from the same index.
- **Wrong-backend build.** Replace a PyTorch build that does not match the confirmed compute mode, such as a `+cu126` or CPU-only build on an AMD GPU, instead of installing over it. pip treats `torch==<VERSION>` as already satisfied by the same version from another backend, and leaves a mismatched `torchvision` or `torchaudio` in place. Show the uninstall with the install command and run it first:

  ```bash
  "<PYTHON>" -m pip uninstall -y torch torchvision torchaudio
  ```

- **Universal wheel.** The safe default. It supports different PyTorch backends but compiles Quark kernels and custom operators on first use, so it may require a C++ compiler plus `nvcc` or `hipcc`:

  ```bash
  "<PYTHON>" -m pip install "amd-quark"
  ```

- **Native wheel.** Availability changes by release, so never select one from a hard-coded matrix or a bare `--extra-index-url`. Use only an observed candidate whose filename and local version exactly match the active PyTorch major.minor, CUDA/ROCm major.minor (or CPU), CPython tag, OS, and architecture, and pin its complete version with `===`:

  ```bash
  "<PYTHON>" -m pip install "amd-quark===<FULL_VERSION_WITH_VARIANT>" --index-url "<AMD_INDEX_URL>" --extra-index-url "https://pypi.org/simple"
  ```

- **Local input.** Apply the same match to a user-provided native wheel; a `py3-none-any` wheel is universal. Install from source only when the directory contains `pyproject.toml` or `setup.py`, PyTorch is already verified, and the user explicitly trusts and requests executing that source:

  ```bash
  "<PYTHON>" -m pip install "<ABSOLUTE_WHEEL_PATH>"
  "<PYTHON>" -m pip install --no-build-isolation "<ABSOLUTE_SOURCE_DIR>"
  ```

- **CLI extra and ONNX Runtime.** Add `[cli]` only when requested. First inspect the installed `onnxruntime*` distributions and the dry-run plan, because the CLI extra may add CPU `onnxruntime`; never combine it silently with `onnxruntime-gpu` or bypass dependencies with `--no-deps`. Unless the user asked to set up ONNX Runtime, verify and report the existing variant, and do not replace it.
- **Transformers.** Quark Torch import requires Transformers even though the base `amd-quark` wheel may not declare it. A missing Transformers module is a dependency failure, not a compiler failure. When kernel verification is requested and Transformers is absent, add a release- and model-compatible install to the plan. Take the version range from the `cli` extra that the installed `amd-quark` declares, never from memory; when `amd-quark` is not installed yet, read the range after the base install and confirm the Transformers command then:

```bash
"<PYTHON>" - <<'PY'
import re
from importlib.metadata import PackageNotFoundError, requires

try:
    lines = requires("amd-quark") or []
except PackageNotFoundError:
    lines = []
    print("amd-quark: not installed")
for line in lines:
    name = re.split(r"[^\w.-]", line, maxsplit=1)[0]
    cli = re.search(r"""extra\s*==\s*["']cli["']""", line)
    if name.lower() == "transformers" and ("extra" not in line or cli):
        print(line.split(";")[0].strip())
PY
```

## ONNX Runtime Rules

These apply when the user asks to install or repair ONNX Runtime for Quark's ONNX flow, and when a request to get Quark ready for its ONNX flow, or to verify its ONNX custom operators, finds no `onnxruntime` variant installed. Leave PyTorch and `amd-quark` as they are unless the user also asks for them.

- **Exactly one variant.** `onnxruntime`, `onnxruntime-gpu`, and `onnxruntime_rocm` all install the `onnxruntime` module, and pip installs them side by side; the wrong shared library then loads, and the failure surfaces later as a missing execution provider or a symbol error. Whenever any variant is installed, including the target itself, show the uninstall of every variant with the install command and run it first: pip treats `"onnxruntime-gpu==<VERSION>"` as already satisfied by the same version built for another CUDA major, and would change nothing.

  ```bash
  "<PYTHON>" -m pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime_rocm
  ```

- **Variant by accelerator.** Choose from the hardware detected in Step 1, not from what happens to be installed. On NVIDIA, the CUDA major is the `CUDA Version` that plain `nvidia-smi` prints. The PyPI `onnxruntime-gpu` wheel targets CUDA 12 up to 1.26.x and CUDA 13 from 1.27.0; the other CUDA majors come from their own feeds (see the install commands below).

  | Detected | Install | Expected provider |
  |---|---|---|
  | CPU only, or confirmed CPU mode | `onnxruntime` | `CPUExecutionProvider` |
  | CUDA 13.x | `onnxruntime-gpu` 1.27.0 or newer from PyPI | `CUDAExecutionProvider` |
  | CUDA 12.x | `onnxruntime-gpu` up to 1.26.x from PyPI, or 1.27.0 or newer from the `onnxruntime-cuda-12` feed | `CUDAExecutionProvider` |
  | CUDA 11.x | `onnxruntime-gpu` from the `onnxruntime-cuda-11` feed | `CUDAExecutionProvider` |
  | ROCm 6.x on Linux | `onnxruntime_rocm`, which has no PyPI build: only from a wheel or index the user supplies | `ROCMExecutionProvider` |
  | ROCm 7.x or newer, or an AMD GPU on Windows | `onnxruntime`; no ROCm build is available | `CPUExecutionProvider` only |

  The last row runs calibration on the CPU. State that trade-off and get the same explicit answer as for CPU mode. Without a ROCm 6.x wheel, stop; do not substitute the CPU build.
- **Versions.** Take the `onnx` and `onnxruntime` ranges from `amd-quark`'s metadata, never from memory. `onnx` is a base requirement; `onnxruntime` is declared only by the `cli` extra, and its range applies to every variant. Pin the chosen version after confirming that its source offers it, with `"<PYTHON>" -m pip index versions <VARIANT>`, adding `--index-url "<FEED>"` for a feed, which carries fewer versions than PyPI. When `amd-quark` is not installed, the dry run reads the same lines from the release that would be installed, without changing anything; they are under `install[0].metadata.requires_dist` in its JSON. Replace `"amd-quark"` there with the user's version constraint when there is one:

```bash
"<PYTHON>" - <<'PY'
import re
from importlib.metadata import PackageNotFoundError, requires

try:
    lines = requires("amd-quark") or []
except PackageNotFoundError:
    lines = []
    print("amd-quark: not installed")
for line in lines:
    if re.split(r"[^\w.-]", line, maxsplit=1)[0].lower() in {"onnx", "onnxruntime"}:
        print(line)
PY
"<PYTHON>" -m pip install --dry-run --no-deps --ignore-installed --quiet --report - "amd-quark"
```

- **Install commands.** Add `onnx` with its declared range to the same command when it is missing or outside that range; the Step 4 check imports it. Pass a CUDA feed with `--extra-index-url`, as below, so pip prefers the feed's wheel when PyPI has the same version. `--index-url "<FEED>" --extra-index-url https://pypi.org/simple` silently installs PyPI's wheel for the other CUDA major instead.

  ```bash
  "<PYTHON>" -m pip install "<VARIANT>==<VERSION>" "onnx<ONNX_RANGE>"
  "<PYTHON>" -m pip install "onnxruntime-gpu==<VERSION>" "onnx<ONNX_RANGE>" --extra-index-url "https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-<MAJOR>/pypi/simple/"
  ```

- **Custom operators.** Quark's ONNX custom operators load through the ONNX Runtime C API. When `amd-quark` is installed, rerun the ONNX custom-operator check after any ONNX Runtime change to confirm they still register.

## Interaction Flow

Complete these steps in order.

A request only to install or repair PyTorch for Quark ends at Checkpoint 1. After the approved PyTorch command runs, verify it with `pip check` and, in GPU mode, the Step 4 GPU operation, then write `quark_install_result.json` and stop. Do not plan or install `amd-quark` unless the user asks.

A request only to install or repair ONNX Runtime for Quark also ends at Checkpoint 1, where the variant is confirmed and the exact commands are approved. When `amd-quark` is installed, those include the ONNX custom-operator check; say that it may compile C++ on a universal wheel. After the approved commands run, verify them with `pip check`, the Step 4 ONNX Runtime check, and, when `amd-quark` is installed, the ONNX custom-operator check; then write `quark_install_result.json` and stop. Do not plan or install `amd-quark` or PyTorch unless the user asks.

### Step 1 — Inspect the environment

Run read-only checks with the resolved interpreter:

```bash
"<PYTHON>" -c "import platform, sys; print('executable:', sys.executable); print('prefix:', sys.prefix); print('python:', platform.python_version()); print('os:', platform.platform()); print('machine:', platform.machine())"
"<PYTHON>" -m pip --version
"<PYTHON>" -m pip show amd-quark torch torchvision torchaudio
"<PYTHON>" -c "import torch; ok=torch.cuda.is_available(); n=torch.cuda.device_count(); print('torch:', torch.__version__); print('cuda:', torch.version.cuda); print('hip:', torch.version.hip); print('gpu_available:', ok); print('device_count:', n); print('device:', torch.cuda.get_device_name(0) if ok and n else None)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
rocm-smi --showproductname
hipcc --version
```

Run only the hardware commands the host has; command-not-found is evidence, not permission to install utilities. Do not import optional Quark kernels or custom operators here: a universal wheel may compile them.

For an ONNX Runtime request, or before adding `[cli]`, also inspect ONNX Runtime. A failing import is evidence too:

```bash
"<PYTHON>" -m pip show onnx onnxruntime onnxruntime-gpu onnxruntime_rocm
"<PYTHON>" -c "import onnxruntime as ort; print('onnxruntime:', ort.__version__); print('providers:', ort.get_available_providers())"
nvidia-smi
cat /opt/rocm/.info/version
```

Plain `nvidia-smi` prints the `CUDA Version` the driver supports, and `/opt/rocm/.info/version` holds the installed ROCm version on Linux.

#### Checkpoint 1 — Confirm compute mode

Stop before selecting an install if Python is unsupported, PyTorch is missing or below 2.2, the hardware is ambiguous, PyTorch is CPU-only, the build family conflicts with the detected hardware, or a GPU build cannot access a device. For an ONNX Runtime-only request, the PyTorch conditions do not apply, but the Python and hardware ones do; also stop if more than one `onnxruntime` variant is installed, the installed variant does not match the hardware, or the only build for the hardware is CPU or needs a wheel the user has not supplied.

Ask: “I found `<EVIDENCE>`. Shall I install/fix the matching GPU PyTorch (or ONNX Runtime) build, or do you explicitly want CPU mode?”

Never install or accept CPU mode without an explicit answer. In GPU mode, get approval for the exact official-index PyTorch command, then verify a real GPU tensor operation before continuing.

### Step 2 — Select the install

1. If a suitable Quark version is already installed and no upgrade or reinstall was requested, skip installation and go to verification.
2. Otherwise prefer, in order: a local wheel or source the user asked for, an exactly matched native wheel, the universal PyPI wheel.
3. Add a requested version constraint to the package spec, for example `"amd-quark==<VERSION>"` or `"amd-quark[cli]==<VERSION>"`.
4. Preview every package change with `"<PYTHON>" -m pip install --dry-run "<PACKAGE_SPEC>"`. If dry-run is unsupported, report that instead of changing the environment.
5. Treat the installed distribution metadata as authoritative; the source-tree version and dependency limits do not describe a different published release.

### Step 3 — Confirm changes

Show:

- the resolved interpreter and environment;
- the detected hardware, PyTorch build, GPU runtime result, and confirmed compute mode;
- the selected Quark source and, for a native wheel, every matched dimension;
- the dry-run dependency changes and the exact commands;
- whether verification may trigger C++/CUDA/HIP compilation.

Ask: “Shall I run these exact commands?”

### Step 4 — Install and verify

Run only the approved commands and stop on the first failure. Install or fix PyTorch first when required, and verify the compute mode before installing Quark. For a wheel install, verify from a neutral directory outside any Quark source checkout and require the imported module path to sit under the selected environment; for a source install, require it to resolve to the confirmed source directory.

Basic checks:

```bash
"<PYTHON>" -m pip check
"<PYTHON>" -c "from importlib.metadata import version; import quark, torch; print('amd-quark:', version('amd-quark')); print('quark:', quark.__version__); print('quark_file:', quark.__file__); print('torch:', torch.__version__); print('cuda:', torch.version.cuda); print('hip:', torch.version.hip)"
```

GPU mode requires an actual operation:

```bash
"<PYTHON>" -c "import torch; assert torch.version.cuda or torch.version.hip, 'CPU-only PyTorch build'; assert torch.cuda.is_available(), 'GPU runtime unavailable'; assert torch.cuda.device_count() > 0, 'No visible GPU'; x=torch.ones(1024, device='cuda'); y=(x*x).sum(); torch.cuda.synchronize(); print(torch.cuda.get_device_name(0), y.item())"
```

For requested Quark kernels, assert that the extension loaded. Run exactly one of these: the first for a universal wheel, the second for a native wheel, where disabling JIT fallback proves the packaged extension itself is valid:

```bash
"<PYTHON>" -c "import quark.torch.kernel; from quark.torch.kernel.hw_emulation import extensions; assert extensions.kernel_ext is not None; print('Quark kernel OK')"
"<PYTHON>" -c "import os; os.environ['QUARK_BUILD_DISABLE_JIT_FALLBACK']='1'; import quark.torch.kernel; from quark.torch.kernel.hw_emulation import extensions; assert extensions.kernel_ext is not None; print('Native Quark kernel OK')"
```

Other checks, only when requested:

```bash
"<PYTHON>" -m quark.experimental.cli.main -h
"<PYTHON>" -c "import onnxruntime as ort; from quark.onnx.operators.custom_ops import get_library_path; p=get_library_path('CPU'); so=ort.SessionOptions(); so.register_custom_ops_library(p); print('Quark ONNX custom ops OK:', p)"
```

For ONNX Runtime, a provider that `get_available_providers()` lists can still fail to load, for example when the wheel targets another CUDA major, and ONNX Runtime then falls back to CPU. Require the expected provider from the variant table to be the first provider of a real session:

```bash
"<PYTHON>" - <<'PY'
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

EP = "<EXPECTED_PROVIDER>"
x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "probe", [x], [y])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
print("onnx:", onnx.__version__, "onnxruntime:", ort.__version__)
print("available:", ort.get_available_providers())
session = ort.InferenceSession(model.SerializeToString(), providers=[EP])
print("session:", session.get_providers())
assert session.get_providers()[0] == EP, f"{EP} did not load"
PY
"<PYTHON>" -m pip show onnxruntime onnxruntime-gpu onnxruntime_rocm
```

The last command must find exactly one `onnxruntime` variant.

Report the base installation, the GPU runtime, and each optional capability separately, then write and validate `quark_install_result.json`.

## Recovery

Keep the exact failing command, versions, and full error, and get approval again before any new change.

- **Matching GPU build, no visible device:** before reinstalling PyTorch, check `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES`, and for ROCm on Linux that the user belongs to the `render` and `video` groups.
- **No exact native wheel:** show each mismatched dimension and propose the universal wheel.
- **Compiler failure:** a universal-wheel kernel or custom-op check may need a C++ compiler plus `nvcc` or `hipcc`. Report the missing tool; do not install system packages unasked.
- **CLI/ONNX Runtime conflict:** show all installed and planned `onnxruntime*` distributions and prefer a separate environment.
- **Expected ONNX Runtime provider missing or not loading:** show every installed `onnxruntime*` distribution. A CPU build or a second variant is the usual cause, and a CUDA wheel for another CUDA major the next. `onnxruntime-gpu` also loads CUDA and cuDNN from the system unless it was installed with its `[cuda,cudnn]` extras. Replace it under the ONNX Runtime Rules, never by accepting CPU without an explicit answer.
- **Dependency or import failure:** prefer a fresh environment over forced downgrades.
- **Wrong environment or source shadowing:** compare `sys.executable`, `pip --version`, the distribution version, and `quark.__file__`, then rerun wheel verification from a neutral directory.
- **Network or index failure:** do not switch indexes or retry repeatedly without confirmation.
- **Unsupported Python:** propose a fresh Python 3.13 environment and restart at Step 1.

## Provenance

Maintainer drift-check references for the ONNX Runtime rules. They are not runtime dependencies of this skill:

- `tools/ci/install_onnxruntime.sh`
- `docs/source/install.rst`
- `pyproject.toml`
- `quark/onnx/operators/custom_ops/build_custom_ops.py`
