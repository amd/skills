#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Accuracy arithmetic and the append-only ``results.jsonl`` record store.

Definitions used everywhere (and printed in tuning_log.md):

* ``drop = float - quant`` when higher is better, ``quant - float`` otherwise.
  Smaller is better; a negative drop means the quantized model scored above float.
* The best config has the smallest drop. Ties go to the earlier run position.
* A target is normalized once, after the float baseline, to an absolute threshold.
* Identical failures (same error type and message) are grouped. If every config in a
  group shares a setting that varies across the run, configs with that setting are
  skipped; if they share nothing, the failure is systemic and the run stops.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from .common import is_finite_number

TARGET_TYPES = ("none", "absolute", "max_drop_abs", "max_drop_rel")


def drop(metric: float, float_metric: float, higher_is_better: bool) -> float:
    return float_metric - metric if higher_is_better else metric - float_metric


def threshold(target: dict[str, Any] | None, float_metric: float, higher_is_better: bool) -> float | None:
    """Absolute metric value the quantized model must reach, or None for "as close as possible"."""
    if not target or target.get("type", "none") == "none":
        return None
    kind, value = target["type"], float(target["value"])
    if kind == "absolute":
        return value
    if kind == "max_drop_abs":
        return float_metric - value if higher_is_better else float_metric + value
    if kind == "max_drop_rel":
        allowed = abs(float_metric) * value / 100.0  # abs: a negative metric must still loosen the bar
        return float_metric - allowed if higher_is_better else float_metric + allowed
    raise ValueError(f"unknown target type {kind!r}; expected one of {TARGET_TYPES}")


def target_met(metric: float, thr: float | None, higher_is_better: bool) -> bool | None:
    if thr is None:
        return None
    return metric >= thr if higher_is_better else metric <= thr


def standard_error(metric: float, n: int | None, scale: str | None) -> float | None:
    """Binomial SE for proportion metrics; None when the metric is not a proportion."""
    if not n or scale not in ("percent", "fraction"):
        return None
    p = metric / 100.0 if scale == "percent" else metric
    if not 0.0 <= p <= 1.0:
        return None
    se = math.sqrt(p * (1 - p) / n)
    return se * 100.0 if scale == "percent" else se


class Records:
    """Append-only JSONL store; the run's source of truth and resume point."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = [line for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]
        out = []
        for number, line in enumerate(lines, 1):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                if number == len(lines):
                    break  # an append interrupted mid-write; repair() removes it
                raise ValueError(f"{self.path}:{number} is not a valid record") from None
        return out

    def repair(self) -> bool:
        """Drop an incomplete final record left by an interrupted append. Returns True if it did."""
        if not self.path.exists():
            return False
        text = self.path.read_text(encoding="utf-8")
        head, _, last = text.rstrip("\n").rpartition("\n")
        try:
            json.loads(last)
            if text and not text.endswith("\n"):
                self.path.write_text(text + "\n", encoding="utf-8")
            return False
        except json.JSONDecodeError:
            self.path.write_text(head + "\n" if head else "", encoding="utf-8")
            return True

    def append(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
            f.flush()

    def scored_ids(self, stage: int) -> set[str]:
        """Ids with a scored record. Failed and skipped configs are not scored, so a resume retries them."""
        return {r["id"] for r in self.all() if r.get("stage") == stage and r.get("status") == "ok"}


def candidates(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Records eligible to be the deliverable: tuned configs that quantized and scored."""
    return [
        r for r in records if r.get("stage") in (1, 2) and r.get("status") == "ok" and is_finite_number(r.get("drop"))
    ]


def best_record(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    pool = candidates(records)
    if not pool:
        return None
    return min(pool, key=lambda r: (r["drop"], r["stage"], r.get("order", math.inf), r.get("seq", math.inf)))


_ABSENT = "<absent>"


def flatten(params: dict[str, Any], prefix: str = "") -> dict[str, str]:
    """Dotted path -> canonical JSON value, one entry per search dimension."""
    out: dict[str, str] = {}
    for key, value in params.items():
        if isinstance(value, dict) and key != "exclude":
            out.update(flatten(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = json.dumps(value, sort_keys=True, default=str)
    return out


def shared_signature(failing: list[dict[str, Any]], population: list[dict[str, Any]]) -> dict[str, str]:
    """Settings every failing config shares, among the settings that vary across the population."""
    flat_fail = [flatten(p) for p in failing]
    flat_pop = [flatten(p) for p in population]
    signature = {}
    for key in sorted(set().union(*flat_pop, *flat_fail)):
        if len({f.get(key, _ABSENT) for f in flat_pop}) < 2:
            continue
        values = {f.get(key, _ABSENT) for f in flat_fail}
        if len(values) == 1:
            signature[key] = values.pop()
    return signature


def matches(params: dict[str, Any], signature: dict[str, str]) -> bool:
    flat = flatten(params)
    return all(flat.get(k, _ABSENT) == v for k, v in signature.items())


_PATH = re.compile(r"(?:[A-Za-z]:)?(?:[\\/][^\s'\"(),:;]+)+")
_RUN_ID = re.compile(r"\b(?:c\d{3,}|t\d{3,}|quantized_model_\d+)\b")


def error_key(record: dict[str, Any]) -> tuple[str, str]:
    """Error type and first message line, with paths and config/trial ids removed.

    Messages often name the model file (``Load model from .../c001.onnx failed``); without
    normalizing, identical failures would never group.
    """
    message = str(record.get("error", "")).splitlines()[0] if record.get("error") else ""
    message = _RUN_ID.sub("<id>", _PATH.sub("<path>", message))
    return str(record.get("error_type")), message[:300]
