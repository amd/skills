# AutoSearch troubleshooting

Use this reference after a failed or surprising run. Do not retry before
collecting the exact command, exit status, full traceback, the trial index it
reached, package versions, the available and requested execution providers, the
resolved search space, and free disk.

A search is long. Restarting one blindly can cost hours — check whether the
study database lets you resume instead.

## Provenance

Maintainer source paths in the Quark repository:

- `quark/onnx/quantization/auto_search/auto_search_pro.py`
- `quark/onnx/quantization/auto_search/utils.py`
- `quark/onnx/quantization/input_check.py`
- `quark/onnx/calibration/calibrators.py`

The paths are provenance only. Diagnose with the installed environment and this
skill's artifacts.

## Evidence snapshot

```bash
python3 - <<'PY'
import shutil
import sys

print("Python:", sys.version)
print("interpreter:", sys.executable)
print("quark-cli:", shutil.which("quark-cli") or "MISSING")
for name in ("onnx", "onnxruntime", "optuna", "quark"):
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
PY

ls -la "<ABSOLUTE_OUTPUT_DIR>"
df -h "<ABSOLUTE_OUTPUT_DIR>"
tail -50 "<ABSOLUTE_OUTPUT_DIR>/auto_search.log"
```

Do not install packages or change the environment merely to gather evidence.

## Failure patterns

### Search backend

- An unbound-name error mentioning `optuna` partway into the run: `optuna` is
  missing. The import failure was logged rather than raised, so the run got as
  far as building the study before failing. Install it and start again.
- A warning that a sampler is experimental: expected, not a failure.

### Configuration

- An attribute error on a `str` shortly after start: the preset name did not
  resolve. The resolver returns the string `"Default"` for an unknown name
  instead of raising. Check the name against the installed mapping.
- "model_input can not be None": the model path was never assigned into the
  configuration dict.
- "calib_data_reader ... can not None": the key was absent. Note that starting
  from a preset supplies the key already set to `None`, which passes this check
  and fails later instead — assign a real reader.
- "Unsupported search_algo": the sampler name is not in the installed table.
  `PartialFixed` reports itself as not implemented rather than unsupported.
- A warning about the study storage path: the database path should end in
  `.db`. This only warns, and the run continues.

### Budget and space

- A warning that the trial count was reduced: the requested budget exceeded the
  discrete size of the space and the space reported no continuous parameters.
  This is the documented clamp, not a bug, and it applies to every built-in
  preset as of current source. If the user needs more trials, widen the space —
  raising the number alone will not help.
- Far more trial models on disk than the budget suggested: two-stage search runs
  a full grid over the calibration portion first, and that stage is not bounded
  by the trial budget.
- A run that ends almost immediately with a configuration but no study database:
  either the sampler was `Grid`, or two-stage search ran on a space with no
  algorithm field and returned after stage one. Both are documented paths that
  skip the sampler-path artifacts; see `execution.md`.
- Search-space keys apparently ignored: near-miss key names may be remapped
  against the installed parameter list. Print the resolved space and confirm it
  matches the plan.

### Calibration and evaluation

- A reader without `__len__`: the calibrators need the data size up front.
- "No data is collected": the reader returned `None` on its first call. In a
  search this repeats identically on every trial, so fix the reader rather than
  retrying.
- Input name, dtype, or shape mismatch: compare the reader's output against
  `model_analysis.json`. Symbolic dimensions must be concretized.
- Every trial scoring identically, or suspiciously well: check whether the
  evaluation reader is the calibration reader. Reusing it is allowed and only
  warns, but it flatters the result.
- A custom evaluator whose sign is wrong: the search minimizes by default. A
  higher-is-better metric must be negated, or the search will select the worst
  configuration while reporting success.

### Memory, device, and disk

- OOM during fast finetune: narrow the iteration range, reduce the data size or
  batch size in the algorithm block, or move optimization to CPU. Each is a plan
  change — return to Checkpoint 2.
- A CUDA device requested in the search space on a machine without one: gate the
  space to CPU explicitly and re-estimate the wall clock. Do not leave the
  original value in place.
- Parallel trials exhausting device memory: reduce the parallelism to one.
  Concurrent trials each hold their own quantization working set.
- Disk exhaustion mid-search: trial models accumulate. Report how many trials
  completed, free space or lower the budget, and resume from the study database
  rather than restarting.

### Resume

- A resumed run that loads an incompatible study: the stored parameter
  distributions no longer match the space. Use a new study name, or move the old
  database aside.
- A resumed run that finishes instantly: the study already holds the full
  budget. Raise the budget — subject to the clamp — or start a new study.

### Execution provider and custom ops

- A requested provider absent from the available list: the installed build does
  not carry it. Distinguish that from a provider that is available but not
  requested.
- Custom-op load failure for a block-format specification: the custom-ops
  library did not compile, or compiled against a different ONNX Runtime. Report
  the compile error rather than removing the specification from the space
  without asking.

## Recovery protocol

1. Classify the failure as backend, configuration, budget, calibration,
   evaluation, memory, device, disk, resume, or provider.
2. Tie the diagnosis to concrete evidence, including the trial index reached.
3. Check whether the study database allows resuming before proposing a restart.
4. Propose the smallest bounded change and state its side effects, including
   cascading ones — changing `onnxruntime` forces a custom-ops rebuild, and
   changing the space invalidates an existing study.
5. Get confirmation before package, environment, system, or artifact mutation,
   and before any re-run long enough to matter.
6. Return to the affected checkpoint, update the plan and manifest, show the
   revised script and command, and obtain execution approval again.
7. Preserve failed artifacts, the log, and the study database. Never patch the
   installed package, and never retry blindly.
