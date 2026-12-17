#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Step 2: make the float number trustworthy, then write baseline.json.

1. Checks the user's reader against the model inputs (names, dtype, shape, length).
2. Checks calibration/evaluation overlap when both id hooks exist.
3. Scores the float model ``--runs`` times (default 2) to prove determinism.
4. Compares with the reference accuracy, within max(2·SE, the user's tolerance).
5. Re-scores the user's quantized model, if one was supplied, against its reported number.
6. Normalizes the target to an absolute threshold.

Exit status: 0 = trusted, 2 = a check failed (the json is still written), 1 = crash.

Usage:
    python3 check_baseline.py --plan <workdir>/tuning_plan.json [--runs 2]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from tuning_lib.common import (  # noqa: E402
    as_metric,
    load_plan,
    now,
    ort_providers,
    package_versions,
    sha256_file,
    write_json,
)
from tuning_lib.records import drop, standard_error, target_met, threshold  # noqa: E402
from tuning_lib.user_modules import UserCode, check_reader, model_inputs  # noqa: E402


def _score(evaluate: Any, model_path: str) -> dict[str, Any]:
    t0 = time.time()
    value = evaluate(model_path)
    seconds = round(time.time() - t0, 2)
    try:
        metric = as_metric(value)
    except ValueError as exc:
        raise SystemExit(f"evaluate({model_path!r}): {exc}") from None
    return {"metric": metric, "seconds": seconds}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--runs", type=int, default=2, help="float evaluations; ≥2 proves determinism")
    args = parser.parse_args()

    plan, workdir = load_plan(args.plan)
    model_path = plan["model"]["path"]
    metric_cfg = plan["metric"]
    hib = bool(metric_cfg.get("higher_is_better", True))
    failures: list[str] = []
    warnings: list[str] = []

    user = UserCode(plan)
    inputs = model_inputs(model_path)
    print(f"[1/5] reader contract against inputs {[(i['name'], i['dtype'], i['shape']) for i in inputs]}")
    reader_check = check_reader(user.make_calib_reader, inputs)
    print(f"      {reader_check['samples']} samples; problems {reader_check['problems'] or 'none'}")
    for w in reader_check["warnings"]:
        print(f"      warning: {w}")
    failures += [f"reader: {p}" for p in reader_check["problems"]]
    warnings += [f"reader: {w}" for w in reader_check["warnings"]]
    if reader_check["samples"] and reader_check["samples"] < 50:
        warnings.append(f"only {reader_check['samples']} calibration samples; ~100 in-domain samples is a better start")

    print("[2/5] calibration/evaluation overlap")
    overlap = user.sample_id_overlap()
    if not overlap["checked"]:
        print("      not checked: define calib_sample_ids() and eval_sample_ids() to check it")
    else:
        print(f"      {overlap['overlap']} overlapping samples {overlap['examples']}")
        if overlap["overlap"]:
            failures.append(f"{overlap['overlap']} samples are in both the calibration and evaluation sets")

    print(f"[3/5] float model x{args.runs}: {model_path}")
    runs = []
    for i in range(max(1, args.runs)):
        runs.append(_score(user.evaluate, model_path))
        print(f"      run {i + 1}: {runs[-1]['metric']} ({runs[-1]['seconds']} s)")
    values = [r["metric"] for r in runs]
    spread = max(values) - min(values)
    deterministic = spread <= 1e-9 * max(1.0, abs(values[0]))
    if not deterministic:
        failures.append(f"float metric is not deterministic across runs (spread {spread}); fix the evaluator first")
    float_metric = sum(values) / len(values)
    se = standard_error(float_metric, metric_cfg.get("eval_samples"), metric_cfg.get("scale"))

    print("[4/5] reference accuracy")
    reference = None
    if metric_cfg.get("reference_float") is not None:
        ref_value = float(metric_cfg["reference_float"])
        user_tol = metric_cfg.get("reference_tolerance")
        tol_candidates = [t for t in (2 * se if se is not None else None, user_tol) if t is not None]
        tolerance = max(tol_candidates) if tol_candidates else None
        difference = float_metric - ref_value
        reproduced = None if tolerance is None else abs(difference) <= tolerance
        reference = {
            "value": ref_value,
            "source": metric_cfg.get("reference_source"),
            "difference": difference,
            "tolerance": tolerance,
            "reproduced": reproduced,
        }
        print(f"      {float_metric} vs reference {ref_value}: diff {difference:+.4g}, tolerance {tolerance}")
        if reproduced is False:
            failures.append(
                f"float metric {float_metric} differs from reference {ref_value} by {difference:+.4g} "
                f"(tolerance {tolerance}); audit preprocessing, labels and post-processing before tuning"
            )
        if reproduced is None:
            warnings.append("no tolerance for the reference comparison (metric is not a proportion); judge it manually")
    else:
        print("      no reference supplied; the float number is accepted on the user's word")
        warnings.append("no reference accuracy: the float number cannot be checked against a published value")

    print("[5/5] user-supplied quantized model and target")
    user_baseline = None
    ub = plan.get("user_baseline") or {}
    if ub.get("quantized_model"):
        scored = _score(user.evaluate, ub["quantized_model"])
        reported = ub.get("reported_metric")
        tol = max(2 * se if se is not None else 0.0, float(ub.get("tolerance", 0.0) or 0.0)) or 1e-6
        reproduced = None if reported is None else abs(scored["metric"] - float(reported)) <= tol
        user_baseline = {
            "model": ub["quantized_model"],
            "metric": scored["metric"],
            "seconds": scored["seconds"],
            "reported": reported,
            "reproduced": reproduced,
            "drop": drop(scored["metric"], float_metric, hib),
        }
        print(f"      user model {scored['metric']} (reported {reported}); drop {user_baseline['drop']:+.4g}")
        if reproduced is False:
            failures.append(
                f"user's quantized model scores {scored['metric']} here but {reported} was reported: "
                "the two evaluation harnesses differ"
            )

    thr = threshold(plan.get("target"), float_metric, hib)
    if thr is not None:
        print(f"      target threshold {thr}")
        margin = abs(float_metric - thr)
        if se is not None and margin < 2 * se:
            warnings.append(f"target tolerance {margin:.4g} is below 2·SE ({2 * se:.4g}); a pass or fail may be noise")
        if user_baseline and target_met(user_baseline["metric"], thr, hib):
            warnings.append("the user's existing quantized model already meets the target")

    baseline = {
        "generated_at": now(),
        "model_path": model_path,
        "model_sha256": sha256_file(model_path),
        "float_metric": float_metric,
        "float_runs": runs,
        "deterministic": deterministic,
        "standard_error": se,
        "reference": reference,
        "user_baseline": user_baseline,
        "target_threshold": thr,
        "reader_check": reader_check,
        "sample_overlap": overlap,
        "eval_seconds": round(sum(r["seconds"] for r in runs) / len(runs), 2),
        "versions": package_versions(),
        "providers": ort_providers(),
        "trusted": not failures,
        "failures": failures,
        "warnings": warnings,
    }
    write_json(workdir.baseline, baseline)
    print(f"wrote {workdir.baseline}")
    print("TRUSTED" if not failures else "NOT TRUSTED:\n  - " + "\n  - ".join(failures))
    for w in warnings:
        print(f"  warning: {w}")
    return 0 if not failures else 2


if __name__ == "__main__":
    sys.exit(main())
