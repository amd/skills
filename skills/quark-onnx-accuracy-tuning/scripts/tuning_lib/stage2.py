#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Hand the stage-1 winner to AutoSearchPro's fine-tune stage (stage 2).

AutoSearchPro is driven with ``two_stage_search=False`` and a search space that holds
only the fine-tune block (``algorithms`` / ``adaround_params`` / ``adaquant_params``).
A subclass pins the full stage-1 winner. No library change is needed, and it fixes
four AutoSearchPro behaviours that would otherwise bite (references/stage2-finetune.md):

1. Its own two-stage hand-off keeps only ``str`` and ``dict`` winner values, so bools,
   lists and ``None`` revert to defaults. Here the whole winner is merged into every
   trial, and the config is built with the same builder as stage 1.
2. One failing trial aborts the study. Here a failed quantization or evaluation is
   recorded and raised as ``optuna.TrialPruned``, so the study continues.
3. The budget clamp never detects continuous ranges nested in a block, so a space
   of ranges is cut to a handful of trials. The requested budget is restored.
4. There is no target-based stop. The evaluator raises ``TargetReached`` after
   recording the trial; Optuna marks that trial FAIL and re-raises, and the caller
   stops cleanly.
5. TPE re-samples points it has already tried, which on a discrete block repeats a
   full fine-tune. A repeated parameter set is recorded as ``duplicate`` and scored
   from the earlier trial, without quantizing again.

Score sign: AutoSearchPro scores ``base - value`` and minimizes. The evaluator returns
the metric as-is when higher is better and negated otherwise, so the score is the
accuracy drop in both cases.
"""

from __future__ import annotations

import copy
import inspect
import json
import os
import re
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .common import as_metric, now
from .qconfig_builder import build_qconfig, config_label
from .records import drop, target_met
from .user_modules import calibration_reader_factory

_TRIAL_FILE = re.compile(r"quantized_model_(\d+)\.onnx$")


class TargetReached(Exception):
    def __init__(self, record: dict[str, Any]):
        super().__init__(f"target met by stage-2 trial {record['id']}")
        self.record = record


def _canonical(params: dict[str, Any]) -> str:
    return json.dumps(params, sort_keys=True, default=str)


def _has_ranges(space: dict[str, Any]) -> bool:
    for block in space.values():
        if isinstance(block, dict):
            for value in block.values():
                if isinstance(value, dict) and value.get("type") in ("int", "float"):
                    return True
    return False


def gpu_devices_requested(space: dict[str, Any]) -> list[str]:
    found = []
    for block in space.values():
        if isinstance(block, dict):
            for field in ("optim_device", "infer_device"):
                for dev in block.get(field, []) or []:
                    if isinstance(dev, str) and dev != "cpu":
                        found.append(dev)
    return sorted(set(found))


def check_quark_hook() -> None:
    from quark.onnx import AutoSearchPro

    hook = getattr(AutoSearchPro, "_onnx_quantize_model", None)
    if hook is None or list(inspect.signature(hook).parameters)[:3] != ["self", "params", "model_output"]:
        raise RuntimeError(
            "The installed AutoSearchPro no longer exposes _onnx_quantize_model(self, params, model_output). "
            "Stage 2 cannot pin the stage-1 winner safely; see references/stage2-finetune.md before continuing."
        )


def trial_id(model_output: str) -> tuple[str, int]:
    """``t<NNN>`` and its number, from AutoSearchPro's ``quantized_model_<N>.onnx`` trial file."""
    m = _TRIAL_FILE.search(os.path.basename(model_output))
    if m is None:
        raise RuntimeError(
            f"AutoSearchPro wrote trial model {os.path.basename(model_output)!r}, not quantized_model_<N>.onnx. "
            "Stage 2 cannot number its trials; see references/stage2-finetune.md before continuing."
        )
    n = int(m.group(1))
    return f"t{n:03d}", n


def run_stage2(
    *,
    float_model: str,
    float_metric: float,
    higher_is_better: bool,
    thr: float | None,
    pinned: dict[str, Any],
    finetune_space: dict[str, Any],
    n_trials: int,
    out_dir: Path,
    make_calib_reader: Callable[[], Any],
    evaluate: Callable[[str], float],
    record_sink: Callable[[dict[str, Any]], None],
    seq_start: int,
    prior: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the fine-tune study. Returns ``{"stop_reason", "error", "trials_requested"}``."""
    import optuna

    from quark.onnx import AutoSearchPro, ModelQuantizer

    check_quark_hook()
    out_dir.mkdir(parents=True, exist_ok=True)
    float_real = os.path.realpath(float_model)
    # AutoSearchPro shares one cached reader across trials; Quark can transpose cached
    # arrays in place (ConvertNCHWToNHWC), so each trial gets its own copies instead.
    fresh_reader = calibration_reader_factory(make_calib_reader)
    sign = 1.0 if higher_is_better else -1.0
    seq = [seq_start]
    trial_params: dict[str, dict[str, Any]] = {}
    trial_quant_seconds: dict[str, float] = {}
    # params -> earlier scored trial, so a re-sampled point is not fine-tuned twice
    scored: dict[str, dict[str, Any]] = {_canonical(r["params"]): r for r in prior or [] if r.get("params")}
    repeats: dict[str, dict[str, Any]] = {}

    statuses: list[str] = []

    def emit(model_output: str, status: str, **fields: Any) -> dict[str, Any]:
        statuses.append(status)
        tid, n = trial_id(model_output)
        params = trial_params.get(model_output, {})
        seq[0] += 1
        record = {
            "stage": 2,
            "id": tid,
            "order": n,
            "seq": seq[0],
            "label": config_label(params) if params else tid,
            "params": params,
            "status": status,
            "model_path": model_output if status == "ok" else None,
            "timestamp": now(),
            **fields,
        }
        record_sink(record)
        return record

    class PinnedStage2(AutoSearchPro):  # type: ignore[misc, valid-type]
        model_input: str

        def __init__(self, config: dict[str, Any], requested: int):
            super().__init__(config)
            if _has_ranges(self.search_space):
                self.n_trials = requested

        def _onnx_quantize_model(self, params: dict[str, Any], model_output: str) -> None:
            trial_id(model_output)  # an unexpected file name stops the study before any work
            merged = copy.deepcopy(pinned)
            merged.update(copy.deepcopy(params))
            trial_params[model_output] = merged
            earlier = scored.get(_canonical(merged))
            if earlier is not None:
                repeats[model_output] = earlier  # the evaluator answers from the earlier trial
                return
            if os.path.exists(model_output):
                os.remove(model_output)  # never score a file left by an interrupted attempt
            t0 = time.time()
            try:
                qconfig = build_qconfig(merged)
                ModelQuantizer(qconfig).quantize_model(
                    model_input=self.model_input,
                    model_output=model_output,
                    calibration_data_reader=fresh_reader(),
                )
                if not os.path.exists(model_output):
                    raise RuntimeError("quantize_model returned without writing a model")
            except Exception as exc:
                emit(
                    model_output,
                    "failed",
                    error=f"{type(exc).__name__}: {exc}",
                    error_type=type(exc).__name__,
                    traceback=traceback.format_exc(limit=8),
                    quantize_seconds=round(time.time() - t0, 2),
                )
                raise optuna.TrialPruned(f"quantization failed: {type(exc).__name__}: {exc}") from exc
            trial_quant_seconds[model_output] = round(time.time() - t0, 2)

    def evaluator(model_path: str) -> float:
        if os.path.realpath(model_path) == float_real:
            return sign * float_metric  # already measured and accepted at the baseline step
        if model_path in repeats:
            earlier = repeats[model_path]
            emit(
                model_path,
                "duplicate",
                duplicate_of=earlier["id"],
                metric=earlier["metric"],
                drop=earlier["drop"],
                target_met=earlier.get("target_met"),
            )
            return sign * float(earlier["metric"])
        t0 = time.time()
        try:
            metric = as_metric(evaluate(model_path))
        except Exception as exc:
            emit(
                model_path,
                "failed",
                error=f"{type(exc).__name__}: {exc}",
                error_type=type(exc).__name__,
                traceback=traceback.format_exc(limit=8),
            )
            raise optuna.TrialPruned(f"evaluation failed: {type(exc).__name__}: {exc}") from exc
        met = target_met(metric, thr, higher_is_better)
        record = emit(
            model_path,
            "ok",
            metric=metric,
            drop=drop(metric, float_metric, higher_is_better),
            target_met=met,
            quantize_seconds=trial_quant_seconds.get(model_path),
            eval_seconds=round(time.time() - t0, 2),
        )
        scored[_canonical(record["params"])] = record
        if met:
            raise TargetReached(record)
        return sign * metric

    config = {
        "search_space": copy.deepcopy(finetune_space),
        "n_trials": n_trials,
        "n_jobs": 1,
        "output_dir": str(out_dir),
        "temp_dir": str(out_dir / "tmp"),
        "search_algo": "TPE",
        "search_evaluator": evaluator,
        "search_metric": None,
        "direction": "minimize",
        "base_framework": "onnx",
        "study_storage_db": "stage2.db",
        "load_study_if_exists": True,
        "study_name": "accuracy_tuning_stage2",
        "model_input": float_model,
        "calib_data_reader": fresh_reader(),
        "eval_data_reader": None,
        "two_stage_search": False,
        "plot_results": False,
    }
    result: dict[str, Any] = {"stop_reason": "budget_exhausted", "error": None, "trials_requested": n_trials}
    try:
        PinnedStage2(config, n_trials).run()
    except TargetReached as hit:
        result["stop_reason"] = "target_met"
        result["trial"] = hit.record["id"]
    except Exception as exc:
        # study.best_trial raises once every trial was pruned; the message differs by
        # storage backend, so decide from this run's own records instead.
        if statuses and "ok" not in statuses:
            result["stop_reason"] = "all_trials_failed"
        else:
            result["stop_reason"] = "error"
            result["error"] = f"{type(exc).__name__}: {exc}"
            result["traceback"] = traceback.format_exc(limit=12)
    return result
