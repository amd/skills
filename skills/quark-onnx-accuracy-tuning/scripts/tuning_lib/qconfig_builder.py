#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Turn one AutoSearchPro-format params dict into a Quark ``QConfig``.

The params dict is one element of ``quark.onnx.generate_all_configs(space)``:
``{"activation": "Int8Spec", "activation_params": {...}, "weight": ..., "cle_algo": ...,
"algorithms": ..., "adaround_params": {...}, "exclude": ..., "<ExtraOption>": value}``.

This mirrors ``AutoSearchPro._onnx_quantize_model`` so a config means the same thing
here as it does inside AutoSearchPro, with two deliberate differences:

* ``exclude`` is converted explicitly. AutoSearchPro wraps the raw value in a 1-tuple,
  and Quark's mapping keeps only ``str`` and ``tuple`` entries, so a list of node names
  is silently dropped there. JSON has no tuples either, so the plan spells an exclusion
  as ``{"nodes": [...], "subgraphs": [{"start": [...], "end": [...]}]}``.
* Extra options are passed as ``extra_options={...}`` instead of flat keyword
  arguments, which Quark has deprecated. ``_check_q_config`` flattens both forms to the
  same thing.

Every stage uses this one builder: enumeration, the stage-1 loop, the stage-2
override, and the reproduce-script renderer.
"""

from __future__ import annotations

import copy
from typing import Any

STRUCTURAL_KEYS = frozenset(
    {
        "activation",
        "activation_params",
        "weight",
        "weight_params",
        "algorithms",
        "adaround_params",
        "adaquant_params",
        "cle_algo",
        "cle_params",
        "specific_layer_config",
        "layer_type_config",
        "exclude",
        "use_external_data_format",
        "extra_options",
    }
)

DTYPE_LABELS: dict[tuple[str | None, str | None], str] = {
    ("XInt8Spec", "XInt8Spec"): "XINT8",
    ("Int8Spec", "Int8Spec"): "A8W8",
    ("UInt8Spec", "Int8Spec"): "A8W8(u8)",
    ("UInt8Spec", "UInt8Spec"): "A8W8(u8u8)",
    ("Int16Spec", "Int8Spec"): "A16W8",
    ("UInt16Spec", "Int8Spec"): "A16W8(u16)",
    ("Int16Spec", "Int16Spec"): "A16W16",
    ("BFloat16Spec", "BFloat16Spec"): "BF16",
    ("BFP16Spec", "BFP16Spec"): "BFP16",
}


class ConfigError(ValueError):
    """The params dict cannot be turned into a QConfig."""


def _maps() -> dict[str, dict[str, Any]]:
    from quark.onnx.quantization.auto_search import qconfig_mapping as m

    return {
        "spec": m.ONNX_ACTIVATION_WEIGHT,
        "calibration_method": m.ONNX_CALIBMETHOD,
        "scale_type": m.SCALE_TYPE,
        "quant_granularity": m.QUANT_GRANULARITY,
        "data_type": m.DATA_TYPE,
        "algorithm": m.ONNX_ALGORITHM,
    }


def _tensor_spec(kind: str, spec_name: Any, spec_params: dict[str, Any] | None, maps: dict[str, Any]) -> Any:
    if spec_name not in maps["spec"]:
        raise ConfigError(f"unknown {kind} spec {spec_name!r}; installed: {sorted(maps['spec'])}")
    kwargs = dict(spec_params or {})
    kwargs.pop("only_if", None)
    for field in ("calibration_method", "scale_type", "quant_granularity", "data_type"):
        if field in kwargs and isinstance(kwargs[field], str):
            table = maps[field]
            if kwargs[field] not in table:
                raise ConfigError(f"unknown {kind} {field} {kwargs[field]!r}; installed: {sorted(table)}")
            kwargs[field] = table[kwargs[field]]
    try:
        return maps["spec"][spec_name](**kwargs)
    except TypeError as exc:
        raise ConfigError(f"{kind} {spec_name}: {exc}") from exc


def _joint_numiter_lr(params: dict[str, Any]) -> dict[str, Any]:
    """Same split as ``AutoSearchPro.process_joint_numiter_lr``."""
    params = dict(params)
    if "NumIterLR" in params:
        item = params.pop("NumIterLR")
        if len(item) != 2:
            raise ConfigError(f"NumIterLR must be [num_iterations, learning_rate], got {item!r}")
        params["num_iterations"], params["learning_rate"] = item[0], item[1]
    params.pop("only_if", None)
    return params


def convert_exclude(value: Any) -> list[Any] | None:
    """Plan-format exclusion -> the list Quark's ``QConfig.exclude`` expects."""
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        unknown = set(value) - {"nodes", "subgraphs", "label"}
        if unknown:
            raise ConfigError(f"exclude has unknown keys {sorted(unknown)}; use nodes / subgraphs / label")
        out: list[Any] = []
        for name in value.get("nodes", []) or []:
            if not isinstance(name, str):
                raise ConfigError(f"exclude.nodes entries must be node-name strings, got {name!r}")
            out.append(name)
        for sub in value.get("subgraphs", []) or []:
            if not isinstance(sub, dict) or not sub.get("start") or not sub.get("end"):
                raise ConfigError(f"exclude.subgraphs entries need non-empty start and end lists, got {sub!r}")
            ends = []
            for side in ("start", "end"):
                names = [sub[side]] if isinstance(sub[side], str) else sub[side]
                if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
                    raise ConfigError(f"exclude.subgraphs {side} must be a list of node names, got {sub[side]!r}")
                ends.append(list(names))
            out.append((ends[0], ends[1]))
        return out or None
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return list(value)
    raise ConfigError(
        "exclude must be null, a node name, a list of node names, or "
        '{"nodes": [...], "subgraphs": [{"start": [...], "end": [...]}]}; '
        f"got {value!r}. A nested list such as [[start], [end]] is silently ignored by Quark."
    )


def build_qconfig(params: dict[str, Any]) -> Any:
    """Build the ``QConfig`` for one config. Raises ``ConfigError`` on a malformed config."""
    from quark.onnx import QConfig, QLayerConfig

    maps = _maps()
    p = copy.deepcopy(params)

    activation = _tensor_spec("activation", p.pop("activation", None), p.pop("activation_params", None), maps)
    weight = _tensor_spec("weight", p.pop("weight", None), p.pop("weight_params", None), maps)

    algo_config: list[Any] = []
    algorithm = p.pop("algorithms", None)
    algo_blocks = {"adaround": p.pop("adaround_params", None), "adaquant": p.pop("adaquant_params", None)}
    if algorithm is not None:
        if algorithm not in ("adaround", "adaquant") or algorithm not in maps["algorithm"]:
            raise ConfigError(f"unknown fine-tune algorithm {algorithm!r}")
        try:
            algo_config.append(maps["algorithm"][algorithm](**_joint_numiter_lr(algo_blocks[algorithm] or {})))
        except TypeError as exc:
            raise ConfigError(f"{algorithm}: {exc}") from exc

    cle_algo = p.pop("cle_algo", None)
    cle_params = p.pop("cle_params", None) or {}
    if cle_algo == "cle":
        cle_kwargs = {k: v for k, v in cle_params.items() if k != "only_if"}
        try:
            algo_config.append(maps["algorithm"]["cle"](**cle_kwargs))
        except TypeError as exc:
            raise ConfigError(f"cle: {exc}") from exc
    elif cle_algo is not None:
        raise ConfigError(f"cle_algo must be 'cle' or null, got {cle_algo!r}")

    specific_layer_config = p.pop("specific_layer_config", None)
    layer_type_config = p.pop("layer_type_config", None)
    for key, value in (("specific_layer_config", specific_layer_config), ("layer_type_config", layer_type_config)):
        if value:
            raise ConfigError(
                f"{key} is not supported in the search space: Quark keys it by QLayerConfig objects, "
                "which JSON cannot express; leave it null"
            )
    exclude = convert_exclude(p.pop("exclude", None))
    use_external_data_format = bool(p.pop("use_external_data_format", False))

    extra_options = dict(p.pop("extra_options", None) or {})
    extra_options.update(p)

    return QConfig(
        global_config=QLayerConfig(activation=activation, weight=weight),
        specific_layer_config=specific_layer_config,
        layer_type_config=layer_type_config,
        exclude=exclude,
        use_external_data_format=use_external_data_format,
        algo_config=algo_config,
        extra_options=extra_options,
    )


def dtype_label(params: dict[str, Any]) -> str:
    pair = (params.get("activation"), params.get("weight"))
    return DTYPE_LABELS.get(pair, f"{pair[0]}/{pair[1]}")


def _short(v: Any) -> str:
    if isinstance(v, bool):
        return "on" if v else "off"
    if v is None:
        return "none"
    if isinstance(v, dict) and "label" in v:
        return str(v["label"])
    if isinstance(v, dict):
        n = len(v.get("nodes", []) or []) + len(v.get("subgraphs", []) or [])
        return f"{n} item(s)"
    return str(v)


def config_label(params: dict[str, Any]) -> str:
    """One-line human label used in tables and logs."""
    ap = params.get("activation_params") or {}
    wp = params.get("weight_params") or {}
    parts = [dtype_label(params)]
    act = [str(ap.get("calibration_method", "default"))]
    if "symmetric" in ap:
        act.append("sym" if ap["symmetric"] else "asym")
    parts.append("act " + " ".join(act))
    w = [str(wp.get("calibration_method", "default"))]
    if "symmetric" in wp:
        w.append("sym" if wp["symmetric"] else "asym")
    if "quant_granularity" in wp:
        w.append(str(wp["quant_granularity"]))
    parts.append("w " + " ".join(w))
    if params.get("cle_algo") == "cle":
        steps = (params.get("cle_params") or {}).get("cle_steps")
        parts.append("CLE" + (f"(steps={steps})" if steps is not None else ""))
    if params.get("algorithms"):
        block = params.get(f"{params['algorithms']}_params") or {}
        detail = ", ".join(f"{k}={block[k]}" for k in ("num_iterations", "learning_rate", "NumIterLR") if k in block)
        parts.append(f"{params['algorithms']}({detail})" if detail else str(params["algorithms"]))
    if params.get("exclude") is not None:
        parts.append(f"exclude={_short(params['exclude'])}")
    for key in sorted(params):
        if key in STRUCTURAL_KEYS:
            continue
        parts.append(f"{key}={_short(params[key])}")
    return " | ".join(parts)
