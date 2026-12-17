# Model intake

Use this reference to produce `model_analysis.json` without loading external
weight data.

## Provenance

Maintainer source paths in the Quark repository:

- `quark/onnx/quantization/api.py`
- `quark/onnx/quantization/input_check.py`
- `quark/onnx/quantization/config/custom_config.py`
- `quark/onnx/operators/custom_ops/build_custom_ops.py`
- `docs/source/onnx/basic_usage_onnx.rst`

These paths document provenance only. At runtime use the installed package, the
model file itself, and files in this skill directory.

## Safe inspection

First resolve and classify the model source:

- The path must end in `.onnx` and must be a file, not a directory. Resolve it
  to an absolute path before anything else.
- Check for a sibling external-weights file. The common name is
  `<model>.onnx_data`, but the `external_data` entries in the model proto carry
  the authoritative filenames, and they are resolved relative to the `.onnx`
  file's directory. The `.onnx` and its weight blobs must always move together.
- A `.onnx` file larger than 2 GB without external data is invalid; protobuf
  cannot serialize it. Record that as a high risk.

Read graph metadata with `load_external_data=False` so multi-GB tensors are
never pulled into memory:

```bash
python3 - <<'PY'
import collections
import json
import os

import onnx
from onnx import TensorProto

MODEL_PATH = "<ABSOLUTE_MODEL_PATH>"

model = onnx.load(MODEL_PATH, load_external_data=False)
graph = model.graph

dtype_name = {v: k for k, v in TensorProto.DataType.items()}


def value_info(vi):
    tensor = vi.type.tensor_type
    shape = [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?")
             for d in tensor.shape.dim]
    return {"name": vi.name, "dtype": dtype_name.get(tensor.elem_type, "UNKNOWN"),
            "shape": shape}


inputs = [value_info(i) for i in graph.input]
outputs = [value_info(o) for o in graph.output]
op_counts = collections.Counter(n.op_type for n in graph.node)
domains = sorted({n.domain for n in graph.node if n.domain})

external_files = sorted({
    entry.value
    for init in graph.initializer
    if init.data_location == TensorProto.EXTERNAL
    for entry in init.external_data
    if entry.key == "location"
})

qdq_ops = {"QuantizeLinear", "DequantizeLinear"}
quark_ops = {"BFPQuantizeDequantize", "MXQuantizeDequantize",
             "ExtendedQuantizeLinear", "ExtendedDequantizeLinear"}

print(json.dumps({
    "ir_version": model.ir_version,
    "producer_name": model.producer_name,
    "producer_version": model.producer_version,
    "opsets": [{"domain": o.domain or "ai.onnx", "version": o.version}
               for o in model.opset_import],
    "node_domains": domains,
    "file_size_bytes": os.path.getsize(MODEL_PATH),
    "uses_external_data": bool(external_files),
    "external_data_files": external_files,
    "inputs": inputs,
    "outputs": outputs,
    "has_dynamic_dims": any(not isinstance(d, int) for i in inputs for d in i["shape"]),
    "has_qdq_already": any(n.op_type in qdq_ops for n in graph.node),
    "has_quark_custom_ops": any(n.op_type in quark_ops for n in graph.node),
    "op_counts": dict(op_counts.most_common(40)),
    "total_nodes": len(graph.node),
}, indent=2))
PY
```

Optionally run `onnx.checker.check_model(model, full_check=False)` and
`onnx.shape_inference.infer_shapes(model)` to surface schema or shape problems
before they fail inside the quantizer. Report the exception rather than
attempting a repair.

Measure the on-disk footprint of the model and its weight blobs together:

```bash
ls -lh "<ABSOLUTE_MODEL_PATH>"*
```

## Architecture and quantization targets

The schema fixes the shape. Required are `analysis_status`,
`model.model_path`, `model.model_type`,
`quantization_targets.linear_layer_count`,
`quantization_targets.exclude_defaults`, and a `risks` array whose entries each
carry `severity` and `message`. Put the facts below inside that shape; extra
properties are allowed, but renaming a required one is not. Set
`model.model_type` to `onnx` and keep graph-level detail under
`model.onnx_specific`.

Derive the architecture guess from the op histogram rather than the file name:

- Conv-dominated with few `MatMul` → CNN.
- `MatMul`/`Gemm`-dominated with `Softmax` and normalization → transformer.
- `LSTM`/`GRU`/`RNN` present → recurrent.
- Substantial Conv and MatMul together → hybrid, including most detection and
  BEV perception models.

Record:

- IR version, producer name/version, and every opset with its domain;
- input and output names, dtypes, and shapes, plus whether any dimension is
  symbolic;
- the op-type histogram and the counts of quantizable ops — `Conv`, `Gemm`,
  `MatMul`, `ConvTranspose`, `Add`, `Mul`, and `BatchNormalization`, which folds
  into `Conv` during preprocessing;
- `linear_layer_count` as the sum of `Conv`, `Gemm`, and `MatMul`;
- external-data state and the total measured size;
- whether QDQ or Quark custom-op nodes are already present;
- non-default node domains such as `com.microsoft` or `com.amd.quark`;
- an architecture guess and the evidence for it;
- `exclude_defaults`, usually empty for ONNX because there is no template-driven
  default exclusion list; name the final classifier `Gemm`/`MatMul` here only
  when the user's accuracy target makes it a real candidate.

Do not invent node names. Node names change after preprocessing passes such as
NCHW→NHWC conversion or BatchNorm folding, so any exclusion list built from the
pre-processing graph must be re-derived afterwards.

## Calibration data requirements

Intake is where the calibration contract becomes concrete. Record what the user
must supply:

- The exact input names and dtypes a data reader must yield, and the shape each
  input expects.
- Whether the graph has more than one input. Multi-input graphs cannot use the
  CLI's built-in readers.
- Whether any input dimension is symbolic and therefore must be concretized by
  the reader or fixed in the graph first.
- A suggested sample count: roughly 64–512 for vision, 128–1024 for an ONNX LLM.
  Fewer samples are acceptable with an explicit accuracy rationale.

## Compatibility and risks

Add structured risks for:

- a model already containing QDQ or Quark custom-op nodes — high severity, do
  not re-quantize; a cleaned copy is required first;
- an `ai.onnx` opset below 13, which is where QDQ support begins; 19 or later is
  needed for the full INT4/FP8 surface;
- symbolic input dimensions, which most deployment targets and several
  preprocessing steps do not tolerate;
- a model above 2 GB, which forces external data on both input and output;
- NCHW inputs when the target is AMD NPU CNN, which expects NHWC;
- an FP16-only graph when the selected calibrator expects FP32;
- non-default node domains that may need curated op-type selection or a matching
  custom-op library at inference time;
- a requested block-format preset when the Quark ONNX custom-ops library has not
  compiled;
- missing or unreadable external-weight files.

Quark ships preprocessing tools under `quark.onnx.tools` for several of these —
shape fixing, NCHW→NHWC conversion, FP16→FP32 conversion, and QDQ removal.
Verify a tool exists in the installed package before recommending it by name,
and treat each as a separate user-approved step that produces a new file rather
than editing the user's model in place.

Use `analysis_status: partial` whenever a material fact is unavailable.
Otherwise use `complete`. Validate the result with
`contracts/model_analysis.schema.json`, then show a summary and wait at
Checkpoint 1.
