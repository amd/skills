# The user contract: reader, preprocessing, evaluator

Use this reference in Step 1 to collect the user's code, and in Step 2 when a
check fails. The scripts import exactly two callables from the user's files. A
wrong evaluator turns the whole search into noise, so treat this contract as part
of the model, not as plumbing.

## What the user provides

| Item | Required | Form |
|---|---|---|
| Float model | yes | absolute path to a float `.onnx` (+ its external-data file) |
| Dataset | yes | a calibration split and a **disjoint** evaluation split |
| Reader + preprocessing | yes | a `.py` file defining `make_calib_reader()` |
| Evaluator | yes | a `.py` file defining `evaluate(model_path) -> float` |
| Metric name, direction, scale | yes | e.g. `top1`, higher is better, `percent` |
| Reference float accuracy | strongly advised | a published or previously measured number, and its source |
| Accuracy target | optional | none, an absolute value, or a maximum drop (absolute or %) |
| Existing quantized model | optional | the `.onnx`, the script that produced it, and its reported accuracy |

The reader and the evaluator may live in one file. Both files may import the
user's own modules: the directory of each file is put on `sys.path`.

## Reader file

```python
from onnxruntime.quantization.calibrate import CalibrationDataReader

from my_pipeline import preprocess          # the SAME function inference uses


class CalibReader(CalibrationDataReader):
    def __init__(self):
        self.data = [preprocess(p) for p in calibration_files()]   # list of np.ndarray
        self.it = None

    def get_next(self):
        if self.it is None:
            self.it = iter(self.data)
        x = next(self.it, None)
        return None if x is None else {"<input name>": x}

    def rewind(self):
        self.it = None

    def __len__(self):
        return len(self.data)


def make_calib_reader():          # required: return a FRESH reader on every call
    return CalibReader()


def calib_sample_ids():           # optional: enables the overlap check
    return [os.path.basename(p) for p in calibration_files()]
```

Rules (checked by `scripts/check_baseline.py`; violations block the run):

- `get_next()` returns a dict keyed by the model's **exact input names**, with
  `numpy.ndarray` values whose dtype and static dimensions match the graph. A
  float64 array fed to a float32 input fails inside the session, not in the reader.
- It yields at least one sample and then returns `None`.

Warnings (reported, not blocking): no `__len__`, a `rewind()` that does not
restart, a first sample that differs after `rewind()`, fewer than ~50 samples.
Each stage builds a fresh reader and wraps it in Quark's caching reader, so one
pass over the data is enough.

**Import the preprocessing; do not re-implement it.** A calibration reader that
re-implements resize, colour order, normalization or layout "the same way" is the
most common silent cause of an unrecoverable accuracy loss. Every activation range
gets calibrated against the wrong distribution, and no quantization setting can
repair that. When the user's inference code has a preprocessing function, the
reader must call it.

Size the calibration set at roughly 100 in-distribution samples to start, with
the hard cases included. Tens of generic samples are usually too few.

## Evaluator file

```python
import numpy as np
import onnxruntime as ort


def _session(model_path):
    so = ort.SessionOptions()
    try:  # BF16 / BFP16 / MX quantized models need Quark's custom-op library
        from quark.onnx.operators.custom_ops import get_library_path
        so.register_custom_ops_library(get_library_path())
    except Exception:
        pass
    return ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])


def evaluate(model_path: str) -> float:      # required
    sess = _session(model_path)
    ...                                      # run the evaluation split, post-process, score
    return float(score)


def eval_sample_ids():                       # optional: enables the overlap check
    return [...]
```

Rules:

- **One harness for every model.** The float model, every quantized config, and
  the user's existing quantized model all go through this one function. Only
  `model_path` changes: same execution provider, same session options, same
  preprocessing, same post-processing thresholds, same input shapes.
- **Deterministic.** Two calls on the same file must return the same number;
  Step 2 checks this. No random sampling, no data augmentation.
- **Return the metric as-is**, in its natural direction. The plan records
  `higher_is_better`, and the scripts handle the sign.
- **Finite float.** `nan` or an exception is recorded as a failed config.
- **Cache the decoded evaluation data** (in memory or on disk). The function is
  called once per config, and image decoding often dominates the wall clock.
- **Pick the execution provider deliberately.** CPU is the safest reference.
  Do not compare numbers across providers.

### Size of the evaluation split

For a proportion metric (accuracy, top-1, precision at a threshold) the
standard error is `SE = √(p(1−p)/n)`. At 76% top-1, 1,000 samples give
SE ≈ 1.35 points, so a 1-point "drop" is noise; 50,000 samples give SE ≈ 0.19.
Choose `n` so the target tolerance is clearly larger than 2·SE. Step 2 warns when
it is not. For metrics that are not proportions (mAP, mIoU, PSNR), set
`metric.scale` to `other` and agree on a tolerance with the user.

If one full evaluation is too slow to run per config, the user can supply a
smaller-split evaluator for the search, then re-score the delivered model with the
full split through the reproduce script.

## When the user has no evaluator

Draft one with them from their inference code, following the template above. Do
not invent the post-processing (NMS thresholds, box decoding, label mapping): ask
for it, or copy it from their code. Step 2 is the acceptance test for the draft:
if the float number does not reproduce the reference, the draft is wrong.

## The user's existing quantized model (optional)

When the user supplies a quantized model, its script, and its reported accuracy:

1. Put the model in `user_baseline.quantized_model`, and the reported number in
   `user_baseline.reported_metric`. Step 2 re-scores it in this harness. A
   mismatch with the reported number means the two harnesses differ; stop and
   reconcile them before anything else.
2. Read the user's quantization script and translate its configuration into the
   search-space params format (see `search-space.md`). Record it in
   `user_baseline.params`, and make sure the search space contains it, so the
   tuned result is compared against the user's own config inside one harness.
3. The tuned result is reported against the user's model in the final log.

## Plan fields

```json
"user_code": {
  "reader_file": "/abs/path/reader.py",   "reader_factory": "make_calib_reader",
  "evaluator_file": "/abs/path/evaluate.py", "evaluator_function": "evaluate"
},
"metric": {
  "name": "top1", "higher_is_better": true, "scale": "percent", "eval_samples": 1000,
  "reference_float": 74.93, "reference_source": "model card, 50k val", "reference_tolerance": null
}
```
