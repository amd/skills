# Environment

Use this reference to confirm the environment before proposing a command, and to
report exact versions when something fails. This skill never installs or
upgrades anything on its own; it reports what is missing and asks.

## Provenance

Maintainer source paths in the Quark repository:

- `pyproject.toml`
- `requirements-cli.txt`
- `tools/ci/install_torch.sh`
- `examples/torch/language_modeling/llm_ptq/requirements.txt`

These paths are provenance only. At runtime, inspect the installed environment
rather than trusting any version written here.

## What each flow needs

Both flows need:

- Python 3.11 to 3.14.
- `torch`, installed separately and matched to the accelerator. It is not a
  dependency of `amd-quark`, and the default PyPI build is usually wrong for a
  ROCm or CUDA machine.

The standard flow invokes the installed `quark-cli torch-llm-ptq` command and
also needs:

- `amd-quark[cli]`, which adds the dependencies of `quark-cli torch-llm-ptq`,
  including Transformers and Accelerate. The `quark-cli` entry point itself
  comes with plain `amd-quark`, so finding it on the path does not show that
  the extra is installed; `quark-cli torch-llm-ptq --help` does.
- `datasets`, required by calibration and evaluation data loading.

The file2file flow runs a generated script against the installed package and
also needs:

- `amd-quark` and `safetensors`. It uses neither the CLI extras nor `datasets`.
- `transformers`, but only for the scheme check of `quant-plan.md`, which
  decides whether file2file may be used at all. The run itself does not import
  it.
- Triton when the source checkpoint is FP8, and `compressed-tensors` when the
  source is in that format.
- Accelerator memory for the largest shard rather than for the model, free disk
  for the complete output, and cache directories on a filesystem with room.

Validating a checkpoint, in Step 4 or on its own, runs the scripts in this
skill's `scripts/` directory. They use only the Python standard library and
need neither an accelerator nor `amd-quark`.

Install the accelerator-matched PyTorch build first, then install `amd-quark`
with the extras the chosen flow needs. Confirm before changing either package.

## Matching PyTorch to the accelerator

The accelerator decides the wheel index, not the torch version alone. Upstream
publishes each combination under `https://download.pytorch.org/whl/<slug>`,
where `<slug>` is `cpu`, a CUDA tag such as `cu128`, or a ROCm tag such as
`rocm7.2`. A torch release exists on some slugs and not others, so pick the slug
first and then a version that slug publishes.

Detect what the machine actually has before choosing:

```bash
# AMD
rocm-smi --showproductname 2>/dev/null | head -5
cat /opt/rocm/.info/version 2>/dev/null

# NVIDIA
nvidia-smi --query-gpu=name,driver_version --format=csv 2>/dev/null
```

On ROCm, PyTorch keeps the CUDA spelling: `torch.cuda.is_available()`,
`--device cuda`, and `torch.version.hip` holds the HIP runtime. Use
`HIP_VISIBLE_DEVICES` to pin devices.

## Confirming the environment

One read-only script reports everything this reference asks about. `SKILL_DIR`
is the directory that contains `SKILL.md`:

```bash
python3 "$SKILL_DIR/scripts/check_environment.py"
```

It never stops at a missing or broken package: it prints `MISSING` or
`IMPORT FAILED` and goes on. Read it for the flow the plan chose:

- Both flows: `import torch` is `ok`, `accelerator available` is `True`, and
  the device that will run has the free memory the plan needs. Record the
  runtime, the device name and its architecture, the kernel, and the driver.
  From inside a container the image name is not visible; record it when the
  user or the host gives it.
- Standard flow: `amd-quark`, `transformers`, `datasets`, and `accelerate` are
  installed, the installed Transformers lies in the range `amd-quark[cli]`
  declares, and `quark-cli torch-llm-ptq --help` runs. A missing command
  usually means the active shell and the Python environment used for
  installation do not match.
- file2file flow: `import quark` is `ok`, `safetensors` is installed, and both
  `file2file interface` lines end in `True`. They describe the installed
  version, not a model: an installed Quark that prints `False` is too old for
  the script template in `file2file.md`, so report the version and ask rather
  than rewriting the script around it. A missing `datasets`, `accelerate`, or
  `quark-cli` is not a blocker.
- The variables on the last lines: preserve the device ones, and report
  `QUARK_UNFUSED_MOE_ALGO=1`. It makes Quark split the MoE
  experts of GPTQ, GPTAQ, or Qronos into per-expert linears, which it keeps
  packed otherwise. Setting or unsetting it is the user's decision.

`amd-quark: MISSING` beside `import quark: ok` means Quark is imported from a
source checkout rather than an installed package. The range it declares for
Transformers is then unknown.

If the plan was written without the package, run the calibration check and the
scheme check from `quant-plan.md` now. A result the plan did not assume is a
plan change and returns to Checkpoint 2. When `transformers` is missing, the
scheme check cannot run: say that the plan rests on the snapshot in
`quant-plan.md` and ask whether to install it or to proceed.

Pass absolute paths for local models and output directories so they remain
stable throughout execution.

A torch build whose accelerator does not match the machine reports
`accelerator available: False` while still importing cleanly. Treat that as an
environment mismatch and show the evidence rather than proposing a CPU run the
user did not ask for.

## When something is missing

Report the interpreter path, the missing package, and the smallest install that
unblocks the confirmed plan. Get approval before changing the environment, then
return to Checkpoint 3 and show the command again. Never install packages merely
to gather evidence, and never silently switch the device to work around a
mismatched build.
