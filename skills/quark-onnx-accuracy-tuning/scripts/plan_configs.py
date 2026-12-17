#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Step 3: enumerate, validate, order and de-duplicate the stage-1 configs.

Nothing is quantized. The fine-tune block (``algorithms`` / ``adaround_params`` /
``adaquant_params``) is split off for stage 2, and the rest of the space is expanded
with ``quark.onnx.generate_all_configs``. Each config is built into a ``QConfig`` and
replayed through Quark's own mapping: invalid configs are named with their reason,
and configs that would produce the same model are reduced to the first one in run
order. Writes configs.json and prints the table shown at the execution checkpoint.

Usage:
    python3 plan_configs.py --plan <workdir>/tuning_plan.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from tuning_lib.common import load_plan, now, package_versions, read_json, split_space, write_json  # noqa: E402
from tuning_lib.dedupe import Internals, classify, diff_params, quiet_quark, suggest_key, unknown_keys  # noqa: E402
from tuning_lib.ordering import apply_manual, order_key  # noqa: E402
from tuning_lib.qconfig_builder import config_label, dtype_label  # noqa: E402
from tuning_lib.stage2 import _has_ranges, gpu_devices_requested  # noqa: E402


def axes(space: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for key, value in space.items():
        if isinstance(value, list) and len(value) > 1:
            out.append({"key": key, "values": value, "multiplier": len(value)})
        elif isinstance(value, dict):
            for sub, sv in value.items():
                if sub != "only_if" and isinstance(sv, list) and len(sv) > 1:
                    cond = value.get("only_if")
                    out.append({"key": f"{key}.{sub}", "values": sv, "multiplier": len(sv), "only_if": cond})
    return out


def plan_configs(plan: dict[str, Any], baseline: dict[str, Any] | None) -> dict[str, Any]:
    from quark.onnx import generate_all_configs

    model_path = plan["model"]["path"]
    space = plan["search_space"]
    stage1_space, finetune_space = split_space(space)
    internals = Internals()
    if internals.allowed_keys is not None:
        # Escape hatch for an option Quark reads in a way the source probe does not see.
        internals.allowed_keys |= set((plan.get("run") or {}).get("allow_options", []))

    bad = unknown_keys(stage1_space, internals)
    if bad:
        hints = {k: suggest_key(k, internals) for k in bad}
        raise SystemExit(
            "search_space has keys nothing in the installed Quark reads: "
            + ", ".join(f"{k} (did you mean {h}?)" if h else k for k, h in hints.items())
            + ". Fix the names (see references/search-space.md)."
        )
    unlisted = {k: internals.read_but_unlisted[k] for k in stage1_space if k in internals.read_but_unlisted}

    raw = generate_all_configs(stage1_space)
    target = plan.get("deployment_target")
    order_cfg = plan.get("order") or {}
    entries = []
    for index, params in enumerate(raw):
        entry: dict[str, Any] = {
            "id": f"c{index:03d}",
            "index": index,
            "params": params,
            "label": config_label(params),
            "dtype": dtype_label(params),
        }
        with quiet_quark():
            entry.update(classify(params, model_path, internals))
        entry["_sort"] = order_key(params, index, stage1_space, target, order_cfg.get("dtype_rank"))
        entries.append(entry)

    ordered_ids = [e["id"] for e in sorted(entries, key=lambda e: e["_sort"])]
    try:
        ordered_ids = apply_manual(ordered_ids, order_cfg.get("manual"))
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    by_id = {e["id"]: e for e in entries}

    first_with_key: dict[str, dict[str, Any]] = {}
    position = 0
    for cid in ordered_ids:
        e = by_id[cid]
        if not e.pop("valid"):
            e["status"] = "invalid"
            continue
        owner = first_with_key.get(e["key"])
        if owner is None:
            first_with_key[e["key"]] = e
            position += 1
            e["status"] = "run"
            e["order"] = position
        else:
            e["status"] = "duplicate"
            e["duplicate_of"] = owner["id"]
            e["differs_in"] = diff_params(owner["params"], e["params"])
    configs = []
    for cid in ordered_ids:
        e = by_id[cid]
        e.pop("_sort", None)
        e.pop("key", None)
        configs.append(e)

    to_run = [c for c in configs if c["status"] == "run"]
    finetune: dict[str, Any] = {"enabled": bool(finetune_space.get("algorithms"))}
    if finetune["enabled"]:
        finetune.update(
            {
                "space": finetune_space,
                "n_trials": int((plan.get("finetune") or {}).get("n_trials", 0)),
                "continuous_ranges": _has_ranges(finetune_space),
                "gpu_devices": gpu_devices_requested(finetune_space),
            }
        )

    eval_s = (baseline or {}).get("eval_seconds")
    size_mb = Path(model_path).stat().st_size / 1e6
    keep = (plan.get("run") or {}).get("keep_models", "best")
    estimate = {
        "eval_seconds_per_config": eval_s,
        "lower_bound_minutes": round(eval_s * len(to_run) / 60, 1) if eval_s else None,
        "note": "float-model evaluation only: quantized QDQ models often evaluate several times slower, "
        "and quantization time is measured after the first config",
        "disk_mb": round(size_mb * (2 if keep == "best" else len(to_run) + finetune.get("n_trials", 0)), 1),
    }
    return {
        "generated_at": now(),
        "model_path": model_path,
        "quark_version": package_versions().get("amd-quark"),
        "summary": {
            "enumerated": len(configs),
            "invalid": sum(c["status"] == "invalid" for c in configs),
            "duplicates": sum(c["status"] == "duplicate" for c in configs),
            "to_run": len(to_run),
            "dedupe_mode": internals.mode,
            "dedupe_missing_internals": internals.missing,
            "read_but_unlisted_options": unlisted,
        },
        "axes": axes(stage1_space),
        "estimate": estimate,
        "finetune": finetune,
        "configs": configs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", required=True)
    args = parser.parse_args()
    plan, workdir = load_plan(args.plan)
    baseline = read_json(workdir.baseline) if workdir.baseline.exists() else None
    result = plan_configs(plan, baseline)
    write_json(workdir.configs, result)

    s = result["summary"]
    print(f"wrote {workdir.configs}")
    print(
        f"{s['enumerated']} enumerated -> {s['invalid']} invalid -> {s['duplicates']} duplicates -> "
        f"{s['to_run']} to run   (dedupe mode: {s['dedupe_mode']})"
    )
    if s["dedupe_mode"] != "effective":
        print(f"  WARNING: Quark internals moved ({s['dedupe_missing_internals']}); only exact repeats were merged")
    for key, where in s["read_but_unlisted_options"].items():
        print(f"  note: Quark logs '{key} is an invalid parameter' but does apply it (read at {where})")
    if result["axes"]:
        print("axes: " + " x ".join(f"{a['key']}({a['multiplier']})" for a in result["axes"]))
    print("\nrun order:")
    for c in result["configs"]:
        if c["status"] == "run":
            print(f"  {c['order']:>3}. {c['id']}  {c['label']}")
    for c in result["configs"]:
        if c["status"] == "invalid":
            print(f"  invalid   {c['id']}  {c['label']}\n            -> {c['reason']}")
    for c in result["configs"]:
        if c["status"] == "duplicate":
            print(f"  duplicate {c['id']} = {c['duplicate_of']} (differs only in {', '.join(c['differs_in'])})")
    est = result["estimate"]
    if est["lower_bound_minutes"] is not None:
        print(f"\nestimate: >= {est['lower_bound_minutes']} min ({est['note']}); disk ~{est['disk_mb']} MB")
    ft = result["finetune"]
    if ft["enabled"]:
        print(
            f"stage 2: {ft['n_trials']} AutoSearchPro trials over {list(ft['space'])}; "
            f"devices {ft['gpu_devices'] or ['cpu']}; continuous ranges: {ft['continuous_ranges']}"
        )
    return 0 if s["to_run"] else 2


if __name__ == "__main__":
    sys.exit(main())
