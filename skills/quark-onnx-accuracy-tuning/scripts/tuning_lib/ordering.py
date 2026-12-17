#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Cheapest-deployment-first run order.

With an accuracy target, the run stops at the first config that meets it, so the
order decides which config is returned. Configs are sorted by:

1. data-type pair rank for the deployment target (lower precision first);
2. weight granularity (per-tensor before per-channel);
3. symmetry (symmetric before asymmetric: no zero-point arithmetic);
4. graph-level deviations: for every other dimension, the **first value listed in
   the search space is its baseline**, and configs that deviate from fewer
   baselines run first (``exclude: [null, {...}]`` keeps the float region last);
5. tuning cost: CLE off before on, then activation and weight calibration cost;
6. enumeration index.

Steps 1-4 approximate deployment cost and step 5 approximates tuning time, so the
early stop is both cheap to deploy and quick to reach. The default ranks are
orientation, not fact. The plan can override them with ``order.dtype_rank``,
or pin an explicit order with ``order.manual``.
"""

from __future__ import annotations

import functools
from typing import Any

from .qconfig_builder import dtype_label

# Effective bits per value, used as the generic rank (lower first).
_DTYPE_BITS = {
    "XINT8": (8, 8),
    "A8W8": (8, 8),
    "A8W8(u8)": (8, 8),
    "A8W8(u8u8)": (8, 8),
    "BFP16": (9, 9),
    "A16W8": (16, 8),
    "A16W8(u16)": (16, 8),
    "A16W16": (16, 16),
    "BF16": (16, 16),
}

# Among same-width types, pow2 (XINT8) is the native NPU-CNN path; on every other target
# float-scale INT8 comes first.
_POW2_LABELS = frozenset({"XINT8"})

_CALIB_COST = {
    "MinMax": 0,
    "Percentile": 1,
    "Entropy": 2,
    "Distribution": 3,
    "MinMSE": 4,
    "LayerwisePercentile": 5,
}

_ORDERED_KEYS = ("activation", "activation_params", "weight", "weight_params", "cle_algo", "cle_params")


def default_dtype_rank(label: str, target: str | None) -> tuple[Any, ...]:
    bits = _DTYPE_BITS.get(label, (99, 99))
    prefers_pow2 = target == "npu_cnn"
    tiebreak = 0 if (label in _POW2_LABELS) == prefers_pow2 else 1
    return (bits[0] + bits[1], bits[0], tiebreak)


@functools.cache
def _spec_default_method(spec_name: str | None) -> str | None:
    """The calibration method a spec class uses when the config does not set one."""
    if spec_name is None:
        return None
    try:
        from quark.onnx.quantization.auto_search.qconfig_mapping import ONNX_ACTIVATION_WEIGHT

        return ONNX_ACTIVATION_WEIGHT[spec_name]().calibration_method.name
    except Exception:
        return None


def _calib_cost(spec_name: str | None, spec_params: dict[str, Any]) -> int:
    method = spec_params.get("calibration_method") or _spec_default_method(spec_name)
    return _CALIB_COST.get(str(method), len(_CALIB_COST))


def _baselines(space: dict[str, Any]) -> dict[str, Any]:
    """First listed value of every multi-valued top-level dimension outside the dtype/calib keys."""
    out = {}
    for key, value in space.items():
        if key in _ORDERED_KEYS:
            continue
        if isinstance(value, list) and len(value) > 1:
            out[key] = value[0]
    return out


def order_key(
    params: dict[str, Any],
    index: int,
    space: dict[str, Any],
    target: str | None,
    dtype_rank: dict[str, int] | None = None,
) -> tuple[Any, ...]:
    label = dtype_label(params)
    if dtype_rank and label in dtype_rank:
        d_rank: tuple[Any, ...] = (dtype_rank[label],)
    else:
        d_rank = (1_000,) + default_dtype_rank(label, target) if dtype_rank else default_dtype_rank(label, target)
    ap = params.get("activation_params") or {}
    wp = params.get("weight_params") or {}
    granularity = 0 if wp.get("quant_granularity", "Tensor") in ("Tensor", "Group") else 1
    symmetry = int(ap.get("symmetric", True) is False) + int(wp.get("symmetric", True) is False)
    deviations = sum(1 for key, base in _baselines(space).items() if params.get(key) != base)
    cle = 0 if params.get("cle_algo") is None else 1
    act_cost = _calib_cost(params.get("activation"), ap)
    w_cost = _calib_cost(params.get("weight"), wp)
    return (d_rank, granularity, symmetry, deviations, cle, act_cost, w_cost, index)


def apply_manual(ids_in_order: list[str], manual: list[str] | None) -> list[str]:
    """Move the ids named in ``manual`` to the front, in that order.

    Repeated ids are kept once. An id that is not an enumerated config is an error: a typo
    would otherwise leave the user's pinned order silently unapplied.
    """
    if not manual:
        return ids_in_order
    known = set(ids_in_order)
    unknown = [i for i in manual if i not in known]
    if unknown:
        raise ValueError(f"order.manual names configs that do not exist: {unknown}")
    head = list(dict.fromkeys(manual))
    pinned = set(head)
    return head + [i for i in ids_in_order if i not in pinned]
