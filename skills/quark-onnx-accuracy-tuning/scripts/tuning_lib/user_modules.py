#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Load the user's reader and evaluator files and check the reader contract.

Contract (references/user-contract.md):

* reader file: ``make_calib_reader()`` returns a fresh ``CalibrationDataReader``.
  Optionally, ``calib_sample_ids()`` returns the calibration sample identifiers.
* evaluator file: ``evaluate(model_path: str) -> float`` scores one ``.onnx`` on the
  evaluation set. Optionally, ``eval_sample_ids()`` returns the evaluation sample
  identifiers. With both id hooks present, the two sets are checked for overlap.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, cast

_ONNX_TO_NUMPY = {
    1: "float32",
    2: "uint8",
    3: "int8",
    4: "uint16",
    5: "int16",
    6: "int32",
    7: "int64",
    9: "bool",
    10: "float16",
    11: "float64",
    12: "uint32",
    13: "uint64",
}


def load_module(path: str | Path, alias: str) -> ModuleType:
    path = Path(path).resolve()
    if not path.is_file():
        raise SystemExit(f"user file not found: {path}")
    # The user's helpers may import siblings (e.g. their own preprocessing module).
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


class UserCode:
    def __init__(self, plan: dict[str, Any]):
        uc = plan["user_code"]
        self.reader_module = load_module(uc["reader_file"], "_tuning_user_reader")
        self.evaluator_module = (
            self.reader_module
            if Path(uc["evaluator_file"]).resolve() == Path(uc["reader_file"]).resolve()
            else load_module(uc["evaluator_file"], "_tuning_user_evaluator")
        )
        factory_name = uc.get("reader_factory", "make_calib_reader")
        evaluate_name = uc.get("evaluator_function", "evaluate")
        self.make_calib_reader: Callable[[], Any] = _require(self.reader_module, factory_name, uc["reader_file"])
        self.evaluate: Callable[[str], float] = _require(self.evaluator_module, evaluate_name, uc["evaluator_file"])

    def sample_id_overlap(self) -> dict[str, Any]:
        calib_ids = getattr(self.reader_module, "calib_sample_ids", None)
        eval_ids = getattr(self.evaluator_module, "eval_sample_ids", None)
        if not callable(calib_ids) or not callable(eval_ids):
            return {"checked": False, "overlap": None, "examples": []}
        overlap = sorted(set(map(str, calib_ids())) & set(map(str, eval_ids())))
        return {"checked": True, "overlap": len(overlap), "examples": overlap[:5]}


def _require(module: ModuleType, name: str, path: str) -> Callable[..., Any]:
    fn = getattr(module, name, None)
    if not callable(fn):
        raise SystemExit(f"{path} must define a callable {name}(); see references/user-contract.md")
    return cast(Callable[..., Any], fn)


def model_inputs(model_path: str) -> list[dict[str, Any]]:
    """Graph inputs that are not initializers, with numpy dtype and shape (None for dynamic dims)."""
    import onnx

    model = onnx.load(model_path, load_external_data=False)
    init_names = {i.name for i in model.graph.initializer}
    out = []
    for inp in model.graph.input:
        if inp.name in init_names:
            continue
        tt = inp.type.tensor_type
        shape = [d.dim_value if d.HasField("dim_value") and d.dim_value > 0 else None for d in tt.shape.dim]
        out.append({"name": inp.name, "dtype": _ONNX_TO_NUMPY.get(tt.elem_type, str(tt.elem_type)), "shape": shape})
    return out


def check_reader(
    make_reader: Callable[[], Any], inputs: list[dict[str, Any]], max_samples: int | None = None
) -> dict[str, Any]:
    """Exercise one fresh reader against the model inputs and report every violation."""
    import numpy as np

    problems: list[str] = []
    warnings: list[str] = []
    reader = make_reader()
    if not callable(getattr(reader, "get_next", None)):
        problems.append("reader has no get_next()")
    has_rewind = callable(getattr(reader, "rewind", None))
    if not has_rewind:
        warnings.append("reader has no rewind(); fine here (each stage builds a fresh reader), but add it for reuse")
    has_len = callable(getattr(reader, "__len__", None))
    if not has_len:
        warnings.append("reader has no __len__(); calibrators that ask for the data size will fail")
    if problems:
        return {"ok": False, "samples": 0, "problems": problems, "warnings": warnings}

    expected = {i["name"]: i for i in inputs}
    first = None
    count = 0
    while True:
        item = reader.get_next()
        if item is None:
            break
        count += 1
        if first is None:
            first = {k: np.array(v, copy=True) for k, v in item.items()} if isinstance(item, dict) else None
        if not isinstance(item, dict):
            problems.append(f"sample {count}: get_next() returned {type(item).__name__}, expected dict")
            break
        if set(item) != set(expected):
            problems.append(f"sample {count}: keys {sorted(item)} != model inputs {sorted(expected)}")
            break
        for name, arr in item.items():
            spec = expected[name]
            if not isinstance(arr, np.ndarray):
                problems.append(f"sample {count}: {name} is {type(arr).__name__}, expected numpy.ndarray")
                continue
            if str(arr.dtype) != spec["dtype"]:
                problems.append(f"sample {count}: {name} dtype {arr.dtype} != model {spec['dtype']}")
            if len(arr.shape) != len(spec["shape"]) or any(
                s is not None and s != a for s, a in zip(spec["shape"], arr.shape, strict=True)
            ):
                problems.append(f"sample {count}: {name} shape {list(arr.shape)} != model {spec['shape']}")
        if problems or (max_samples is not None and count >= max_samples):
            break
    if count == 0:
        problems.append("get_next() returned None immediately: no calibration data")
    elif not problems and (max_samples is None or count < max_samples):
        if reader.get_next() is not None:
            warnings.append("get_next() returned data again after returning None; only the first pass is used")
        if has_len and len(reader) != count:
            warnings.append(f"__len__() is {len(reader)} but get_next() yielded {count} samples")
        if not has_rewind:
            return {"ok": True, "samples": count, "problems": problems, "warnings": warnings}
        reader.rewind()
        again = reader.get_next()
        if again is None:
            warnings.append("rewind() did not restart the reader; fine here, but it breaks any reuse of the reader")
        elif first is not None and isinstance(again, dict):
            if any(not np.array_equal(first[k], again[k]) for k in first if k in again):
                warnings.append("first sample differs after rewind(); the reader is not deterministic")
    return {"ok": not problems, "samples": count, "problems": problems, "warnings": warnings}


def calibration_reader_factory(make_reader: Callable[[], Any]) -> Callable[[], Any]:
    """Read the user's calibration data once; return a factory of independent readers over copies.

    Quark wraps whatever reader it receives in a ``CachedDataReader`` and, with
    ``ConvertNCHWToNHWC``, transposes the cached arrays in place. A reader shared across
    configs would therefore hand every later config transposed data. Each reader made here
    owns fresh copies of the samples, so nothing a quantization does to them leaks into the next.
    """
    import numpy as np
    from onnxruntime.quantization.calibrate import CalibrationDataReader

    source = make_reader()
    samples: list[dict[str, Any]] = []
    while (item := source.get_next()) is not None:
        samples.append({name: np.array(value, copy=True) for name, value in item.items()})

    class _SampleCopies(CalibrationDataReader):  # type: ignore[misc]
        def __init__(self) -> None:
            self._data = [{name: value.copy() for name, value in sample.items()} for sample in samples]
            self._iter: Any = None

        def get_next(self) -> dict[str, Any] | None:
            if self._iter is None:
                self._iter = iter(self._data)
            return next(self._iter, None)

        def rewind(self) -> None:
            self._iter = None

        def __len__(self) -> int:
            return len(self._data)

    return _SampleCopies
