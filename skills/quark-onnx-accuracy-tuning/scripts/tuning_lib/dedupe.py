#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Validate a config and compute the key that identifies the model it produces.

Two configs with the same key produce the same quantized model, so only the first
one in run order is quantized. The key replays what ``ModelQuantizer.quantize_model``
does before it calls ``quantize_static``: ``_check_q_config``, then ``_map_q_config``,
with the algorithm configs passed on as they are. (A ``LegacyAlgoConfig``, or any
algorithm config of a release before the algorithms took their configs whole, has its
``_get_config`` merged into the options instead.) It then drops every option that the
effective calibration method or quantizer never reads.

The rules, and the evidence for each, are in references/dedupe-rules.md. They rely
on Quark internals, so every import is guarded. If an internal moves, the key falls
back to the exact params (mode ``"exact"``): only literal repeats are merged, and the
caller is told.
"""

from __future__ import annotations

import contextlib
import copy
import difflib
import functools
import json
import logging
import re
from collections.abc import Callable, Iterator
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from quark.onnx import QConfig

from .qconfig_builder import STRUCTURAL_KEYS, ConfigError, build_qconfig

# Calibration is skipped for these activation dtypes (quark/onnx/quantization/quantize.py).
_NO_CALIB_DTYPES = ("BFloat16", "Float16", "BFP16", "BFP", "MX")

# Option -> quantizer families that read it, for options Quark's own summary table
# does not tag or tags wrongly. Verified in references/dedupe-rules.md section C.
_NPU_OR_EXTENDED = frozenset({"XINT8QDQQuantizer", "ExtendedQDQQuantizer"})
_EXTRA_CONSUMERS = {
    "FoldRelu": frozenset({"ExtendedQDQQuantizer"}),
    # Quark tags these NPU-CNN only, but ExtendedQDQQuantizer._simulate_transforms reads them too.
    "ConvertLeakyReluToDPUVersion": _NPU_OR_EXTENDED,
    "ConvertSigmoidToHardSigmoid": _NPU_OR_EXTENDED,
    "ConvertHardSigmoidToDPUVersion": _NPU_OR_EXTENDED,
    "ConvertAvgPoolToDPUVersion": _NPU_OR_EXTENDED,
    "ConvertReduceMeanToDPUVersion": _NPU_OR_EXTENDED,
    "ConvertSoftmaxToDPUVersion": _NPU_OR_EXTENDED,
    "ConvertClipToDPUVersion": _NPU_OR_EXTENDED,
    "ConvertInstanceNormToDPUVersion": _NPU_OR_EXTENDED,
}


@contextlib.contextmanager
def quiet_quark(level: int = logging.ERROR) -> Iterator[None]:
    """Silence Quark's per-config mapping warnings while enumerating."""
    try:
        from quark.common.utils.log import ScreenLogger
    except Exception:  # pragma: no cover
        yield
        return
    previous = ScreenLogger._shared_level
    ScreenLogger.set_shared_level(level)
    try:
        yield
    finally:
        ScreenLogger.set_shared_level(previous)


class Internals:
    """Quark-private hooks the key depends on, resolved once."""

    def __init__(self) -> None:
        self.mode = "effective"
        self.missing: list[str] = []
        self.check_q_config: Callable[[QConfig, str], None] | None
        self.map_q_config: Callable[[QConfig, str], dict[str, Any]] | None
        self.recursive_update: Callable[[dict[str, Any], dict[str, Any]], None] | None
        self.calib_defaults: dict[Any, dict[str, Any]] | None
        self.calib_keys: list[tuple[str, str]] | None
        self.resolve_quantizer: Callable[[Any, Any, bool], str] | None
        self.consumers: dict[str, frozenset[str]] | None
        self.extended_format: Enum | None
        self.allowed_keys: set[str] | None
        try:
            from quark.onnx.quantization.config.maps import _check_q_config, _map_q_config

            self.check_q_config = _check_q_config
            self.map_q_config = _map_q_config
        except Exception as exc:  # pragma: no cover - depends on the installed build
            self.check_q_config = self.map_q_config = None
            self.missing.append(f"maps._map_q_config ({exc})")
        try:
            from quark.onnx.quantization.quant_utils import recursive_update

            self.recursive_update = recursive_update
        except Exception as exc:  # pragma: no cover
            self.recursive_update = None
            self.missing.append(f"quant_utils.recursive_update ({exc})")
        try:
            from quark.onnx.calibration.calibrators import _CALIB_METHOD_DEFAULTS
            from quark.onnx.calibration.interface import extra_options_keys_mapping

            self.calib_defaults = _CALIB_METHOD_DEFAULTS
            self.calib_keys = list(extra_options_keys_mapping)
        except Exception as exc:  # pragma: no cover
            self.calib_defaults, self.calib_keys = None, None
            self.missing.append(f"calibrators._CALIB_METHOD_DEFAULTS ({exc})")
        try:
            from quark.onnx.utils.print_utils import _QCFG_CATEGORIES, _resolve_active_quantizer

            self.resolve_quantizer = _resolve_active_quantizer
            self.consumers = {
                key: consumed_by
                for _title, _desc, entries in _QCFG_CATEGORIES
                for key, _default, consumed_by in entries
                if consumed_by is not None
            }
            self.consumers.update(_EXTRA_CONSUMERS)
        except Exception as exc:  # pragma: no cover
            self.resolve_quantizer, self.consumers = None, None
            self.missing.append(f"print_utils._resolve_active_quantizer ({exc})")
        try:
            from onnxruntime.quantization.quant_utils import QuantFormat

            from quark.onnx.quantization.quant_utils import ExtendedQuantFormat

            self.qdq_format, self.extended_format = QuantFormat.QDQ, ExtendedQuantFormat.QDQ
        except Exception as exc:  # pragma: no cover
            self.qdq_format = self.extended_format = None
            self.missing.append(f"quant_utils.ExtendedQuantFormat ({exc})")
        try:
            from quark.onnx.quantization.config.maps import QCONFIG_ALL_PARAMS

            listed = set(QCONFIG_ALL_PARAMS)
            read = read_option_names()
            # Quark warns "invalid parameter" for these but still applies them.
            self.read_but_unlisted = {k: v for k, v in read.items() if k not in listed}
            self.allowed_keys = listed | set(read) | set(STRUCTURAL_KEYS)
        except Exception as exc:  # pragma: no cover
            self.allowed_keys, self.read_but_unlisted = None, {}
            self.missing.append(f"maps.QCONFIG_ALL_PARAMS ({exc})")
        if self.missing:
            self.mode = "exact"


_OPTION_READ = re.compile(r'extra_options(?:\.get\(|\[)\s*"([A-Z][A-Za-z0-9]+)"')


def read_option_names() -> dict[str, str]:
    """Every extra option the installed quark.onnx reads, with the first place it is read.

    ``QCONFIG_ALL_PARAMS`` is not complete (``RemoveQDQConvSilu`` is read by the
    post-processing but missing from it), so the accepted set is probed from source.
    """
    import quark.onnx

    root = Path(quark.onnx.__file__).parent
    found: dict[str, str] = {}
    for path in sorted(root.rglob("*.py")):
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for m in _OPTION_READ.finditer(line):
                found.setdefault(m.group(1), f"{path.relative_to(root.parent.parent)}:{lineno}")
    found.update({k: v for k, v in _legacy_argument_names().items() if k not in found})
    return found


def _legacy_argument_names() -> dict[str, str]:
    """The top-level extra options that ``LEGACY_ARGUMENTS`` reads, with the place that reads them.

    Since the algorithms read their configs, no implementation reads these keys with a literal
    ``extra_options.get("X")`` any more. ``convert_legacy_arguments`` does, from one table. An older
    Quark has no table (its literal reads are all found by the scan), so the import is guarded.
    """
    try:
        from quark.onnx.quantization.config import legacy_arguments
    except ImportError:
        return {}
    path = Path(legacy_arguments.__file__)
    where = f"{path.relative_to(path.parents[4])}"  # quark/onnx/..., as the scan writes its paths
    names: dict[str, str] = {}
    for arguments in legacy_arguments.LEGACY_ARGUMENTS:
        if not arguments.flag.startswith("include_"):
            names[arguments.flag] = where
        if arguments.section is not None:
            names[arguments.section] = where
        else:
            names.update(dict.fromkeys(arguments.keys.values(), where))
    return names


def unknown_keys(space_or_params: dict[str, Any], internals: Internals) -> list[str]:
    """Top-level keys that nothing in the installed Quark reads: typos, or options from another release."""
    if internals.allowed_keys is None:
        return []
    return sorted(k for k in space_or_params if k not in internals.allowed_keys)


def suggest_key(key: str, internals: Internals) -> str | None:
    if not internals.allowed_keys:
        return None
    match = difflib.get_close_matches(key, sorted(internals.allowed_keys), n=1)
    return match[0] if match else None


def effective_mapping(params: dict[str, Any], model_path: str, internals: Internals) -> tuple[Any, dict[str, Any]]:
    """Replay ModelQuantizer.quantize_model up to the quantize_static call."""
    qc = build_qconfig(params)
    if internals.map_q_config is None or internals.check_q_config is None:
        return qc, {}
    probe = copy.deepcopy(qc)
    internals.check_q_config(probe, model_path)
    algo_config = []
    for algo in probe.algo_config or []:
        get_config = getattr(algo, "_get_config", None)
        if get_config is None:
            # The algorithm takes its config whole, so the config is part of what runs.
            algo_config.append(algo.to_dict())
        elif internals.recursive_update is not None:
            internals.recursive_update(probe.extra_options, get_config(probe.extra_options))
    mapping = internals.map_q_config(probe, model_path)
    if algo_config:
        mapping = {**mapping, "algo_config": algo_config}
    return qc, mapping


def npu_cnn_violations(mapping: dict[str, Any]) -> list[str]:
    """Checks XINT8QDQQuantizer performs in its constructor (npu_cnn_quantizer.py)."""
    eo = mapping.get("extra_options", {})
    if not eo.get("EnableNPUCnn"):
        return []
    method = mapping.get("calibrate_method")
    try:
        from quark.onnx.calibration.methods import Int16Method, PowerOfTwoMethod
    except Exception:  # pragma: no cover
        return []
    if not (method in PowerOfTwoMethod or method in Int16Method):
        return []
    problems = []
    if mapping.get("per_channel"):
        problems.append("NPU-CNN mode supports only per-tensor weights")
    if getattr(mapping.get("weight_type"), "__name__", str(mapping.get("weight_type"))) != "Int8":
        problems.append("NPU-CNN mode supports only Int8 weights")
    if eo.get("WeightSymmetric") is False:
        problems.append("NPU-CNN mode requires symmetric weights")
    if eo.get("ActivationSymmetric") is False:
        problems.append("NPU-CNN mode requires symmetric activations")
    return problems


@functools.lru_cache(maxsize=8)
def model_opset(model_path: str) -> int | None:
    try:
        import onnx

        model = onnx.load(model_path, load_external_data=False)
        return next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), None)
    except Exception:
        return None


def opset_violations(mapping: dict[str, Any], model_path: str) -> list[str]:
    """Per-channel QDQ weights need opset >= 13; the quantizer raises only mid-run."""
    if not mapping.get("per_channel"):
        return []
    target = mapping.get("extra_options", {}).get("ConvertOpsetVersion")
    opset = target if isinstance(target, int) else model_opset(model_path)
    if opset is not None and opset < 13:
        return [f"per-channel weights need opset >= 13, the model is opset {opset}: add ConvertOpsetVersion: [13]"]
    return []


def _calibration_skipped(mapping: dict[str, Any]) -> bool:
    eo = mapping.get("extra_options", {})
    name = getattr(mapping.get("activation_type"), "__name__", str(mapping.get("activation_type")))
    return (
        any(name.startswith(prefix) for prefix in _NO_CALIB_DTYPES)
        and not eo.get("ActivationScaled", False)
        and not eo.get("TensorQuantOverrides")
    )


def effective_quant_format(mapping: dict[str, Any], internals: Internals) -> Any:
    """The format quantize_static builds the quantizer from.

    quantize_static switches QuantFormat.QDQ to ExtendedQuantFormat.QDQ whenever
    TensorQuantOverrides is non-empty (quantize.py). After _map_q_config that dict also
    holds the specific_layer_config and layer_type_config entries, and the switch happens
    before stale tensor names are pruned.
    """
    fmt = mapping.get("quant_format")
    if fmt is internals.qdq_format and mapping.get("extra_options", {}).get("TensorQuantOverrides"):
        return internals.extended_format
    return fmt


def _reduce_extra_options(mapping: dict[str, Any], internals: Internals) -> dict[str, Any]:
    eo = dict(mapping.get("extra_options", {}))
    method = mapping.get("calibrate_method")

    # A. Calibration options the effective method never reads.
    if internals.calib_defaults is not None and internals.calib_keys is not None:
        if _calibration_skipped(mapping):
            used: set[str] = set()
        else:
            used = set(internals.calib_defaults.get(method, {})) | {"data_size"}
        for camel, lower in internals.calib_keys:
            if lower not in used:
                eo.pop(camel, None)
        name = getattr(method, "name", str(method))
        if name == "LayerWisePercentile":
            eo.pop("Percentile", None)  # overwritten by each candidate
        if name == "MinMSE" and eo.get("MinMSEModePof2Scale", "All") != "Percentile":
            eo.pop("Percentile", None)
        if not eo.get("CalibMovingAverage", False):
            eo.pop("CalibMovingAverageConstant", None)
    # CalibOptimizeMem only chooses disk or RAM caching.
    eo.pop("CalibOptimizeMem", None)

    # C. Options read only by some quantizer families.
    if internals.resolve_quantizer is not None and internals.consumers is not None:
        quant_format = effective_quant_format(mapping, internals)
        quantizer = internals.resolve_quantizer(quant_format, method, eo.get("EnableNPUCnn", False))
        if quantizer:
            for key, consumed_by in internals.consumers.items():
                if key in eo and quantizer not in consumed_by:
                    eo.pop(key)
        if eo.get("AlignEltwiseQuantType"):
            if (
                quant_format is not internals.extended_format
                or eo.get("EnableNPUCnn")
                or eo.get("EnableNPUTransformer")
            ):
                eo.pop("AlignEltwiseQuantType")
    return eo


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def effective_key(params: dict[str, Any], mapping: dict[str, Any], internals: Internals) -> str:
    if internals.mode == "exact" or not mapping:
        return "exact:" + _canonical(params)
    eo = _reduce_extra_options(mapping, internals)
    key = {
        "calibrate_method": mapping.get("calibrate_method"),
        "quant_format": mapping.get("quant_format"),
        "activation_type": mapping.get("activation_type"),
        "weight_type": mapping.get("weight_type"),
        "per_channel": mapping.get("per_channel"),
        "nodes_to_exclude": sorted(mapping.get("nodes_to_exclude", [])),
        "subgraphs_to_exclude": sorted(_canonical(s) for s in mapping.get("subgraphs_to_exclude", [])),
        "extra_options": eo,
        "algo_config": mapping.get("algo_config", []),
        # use_external_data_format changes only the file layout, never the weights.
    }
    return "effective:" + _canonical(key)


def diff_params(a: dict[str, Any], b: dict[str, Any], prefix: str = "") -> list[str]:
    """Dotted paths whose values differ between two params dicts."""
    out = []
    for key in sorted(set(a) | set(b)):
        va, vb = a.get(key), b.get(key)
        path = f"{prefix}{key}"
        if isinstance(va, dict) and isinstance(vb, dict) and key != "exclude":
            out.extend(diff_params(va, vb, path + "."))
        elif va != vb:
            out.append(path)
    return out


def classify(params: dict[str, Any], model_path: str, internals: Internals) -> dict[str, Any]:
    """Return ``{"valid": bool, "reason": str | None, "key": str | None}`` for one config."""
    bad = unknown_keys(params, internals)
    if bad:
        hints = {k: suggest_key(k, internals) for k in bad}
        text = ", ".join(f"{k} (did you mean {h}?)" if h else k for k, h in hints.items())
        return {"valid": False, "reason": f"unknown option(s) {text}: nothing in Quark reads them", "key": None}
    try:
        _qc, mapping = effective_mapping(params, model_path, internals)
    except ConfigError as exc:
        return {"valid": False, "reason": f"config error: {exc}", "key": None}
    except Exception as exc:  # whatever Quark's own checks raise, this config cannot run
        return {"valid": False, "reason": f"Quark rejects it: {type(exc).__name__}: {exc}", "key": None}
    problems = (npu_cnn_violations(mapping) + opset_violations(mapping, model_path)) if mapping else []
    if problems:
        return {"valid": False, "reason": "; ".join(problems), "key": None}
    return {"valid": True, "reason": None, "key": effective_key(params, mapping, internals)}
