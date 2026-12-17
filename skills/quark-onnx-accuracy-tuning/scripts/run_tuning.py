#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Step 4: run stage 1, optionally stage 2, then deliver the best config.

Stage 1 quantizes and scores every config in configs.json, in run order. Each
result is appended to results.jsonl and tuning_log.md is re-rendered after it.
A failing config is recorded and the run continues. When
``run.max_identical_failures`` configs fail with the same error, the settings they
all share are found: the remaining configs with those settings are skipped (they
would fail the same way), or, if the failing configs share nothing, the problem is
systemic (a broken reader, model or environment) and the run stops. The run also
stops at the first config that meets the target.

Stage 2 runs when the space has a fine-tune block, ``finetune.n_trials`` > 0, and
no recorded config or trial already meets the target. It pins the stage-1 winner and
runs AutoSearchPro's fine-tune search (tuning_lib/stage2.py).

The target is read from the plan at run time, so a target changed after the
baseline step applies, including to records from an earlier attempt. ``--resume``
re-runs every stage-1 config without a score: failed and skipped configs are retried.

Delivery: the config with the smallest drop is copied to best/, together with
best_config.json and a standalone reproduce script.

Usage:
    python3 run_tuning.py --plan <workdir>/tuning_plan.json [--resume] [--skip-stage2]
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from render_repro import render_repro  # noqa: E402
from tuning_lib.common import (  # noqa: E402
    FINETUNE_KEYS,
    as_metric,
    load_plan,
    now,
    read_json,
    write_json,
    write_text,
)
from tuning_lib.markdown_log import render  # noqa: E402
from tuning_lib.qconfig_builder import build_qconfig  # noqa: E402
from tuning_lib.records import (  # noqa: E402
    Records,
    best_record,
    drop,
    error_key,
    matches,
    shared_signature,
    target_met,
    threshold,
)
from tuning_lib.user_modules import UserCode, calibration_reader_factory  # noqa: E402


class Run:
    def __init__(self, plan_path: str, resume: bool):
        self.plan, self.workdir = load_plan(plan_path)
        if self.plan.get("requires_confirmation", True):
            raise SystemExit(
                "tuning_plan.json still has requires_confirmation=true: approve the plan first (Checkpoint 3)."
            )
        if not self.workdir.baseline.exists() or not self.workdir.configs.exists():
            raise SystemExit("run check_baseline.py and plan_configs.py first.")
        self.baseline = read_json(self.workdir.baseline)
        if not (self.baseline.get("trusted") or self.plan.get("baseline_accepted")):
            raise SystemExit("the float baseline is not trusted and was not accepted (Checkpoint 2).")
        self.configs = read_json(self.workdir.configs)
        self.records = Records(self.workdir.results)
        if self.records.repair():
            print(f"dropped an incomplete final record from {self.workdir.results} (interrupted write)", flush=True)
        if self.records.all() and not resume:
            raise SystemExit(f"{self.workdir.results} already has results; pass --resume or use a fresh workdir.")
        self.model = self.plan["model"]["path"]
        self.hib = bool(self.plan["metric"].get("higher_is_better", True))
        self.float_metric = float(self.baseline["float_metric"])
        # The plan's current target wins over the threshold check_baseline.py stored, so a
        # target changed at Checkpoint 3 applies without re-running the baseline.
        self.thr = threshold(self.plan.get("target"), self.float_metric, self.hib)
        if self.thr != self.baseline.get("target_threshold"):
            print(
                f"target threshold {self.thr} (from the plan) replaces {self.baseline.get('target_threshold')} "
                "(from baseline.json)",
                flush=True,
            )
        self.baseline = {**self.baseline, "target_threshold": self.thr}
        for r in self.records.all():
            if r.get("status") == "ok" and r.get("metric") is not None and r.get("drop") is not None:
                implied = r["metric"] + r["drop"] if self.hib else r["metric"] - r["drop"]
                if not math.isclose(implied, self.float_metric, rel_tol=1e-9, abs_tol=1e-9):
                    raise SystemExit(
                        f"{self.workdir.results} was measured against a float metric of {implied:g}, but "
                        f"baseline.json now says {self.float_metric:g}. The results are not comparable: "
                        "use a fresh workdir."
                    )
        self.run_cfg = self.plan.get("run") or {}
        self.keep = self.run_cfg.get("keep_models", "best")
        self.stop: dict[str, Any] = {}
        self.user = UserCode(self.plan)

    # -------------------------------------------------------------- records
    def current(self) -> list[dict[str, Any]]:
        """All records, with target_met re-derived from the current threshold."""
        out = []
        for r in self.records.all():
            if r.get("status") in ("ok", "duplicate") and r.get("metric") is not None:
                r = {**r, "target_met": target_met(r["metric"], self.thr, self.hib)}
            out.append(r)
        return out

    # ------------------------------------------------------------------ log
    def log(self, status: str, best_config: dict[str, Any] | None = None) -> None:
        text = render(self.plan, self.baseline, self.configs, self.current(), status, self.stop, best_config)
        write_text(self.workdir.log, text)

    def sink(self, record: dict[str, Any]) -> None:
        self.records.append(record)
        if record["status"] == "ok":
            print(
                f"    {record['id']}: {record['metric']} (drop {record['drop']:+.4g})"
                + (" TARGET MET" if record.get("target_met") else ""),
                flush=True,
            )
        else:
            detail = record.get("error") or record.get("reason") or f"same as {record.get('duplicate_of')}"
            print(f"    {record['id']}: {record['status']} {detail[:200]}", flush=True)
        self.log("running")

    # -------------------------------------------------------------- stage 1
    def stage1(self) -> dict[str, Any]:
        from quark.onnx import ModelQuantizer

        to_run = sorted((c for c in self.configs["configs"] if c["status"] == "run"), key=lambda c: c["order"])
        existing = self.current()
        if any(r.get("stage") == 1 and r.get("status") == "ok" and r.get("target_met") for r in existing):
            return {"stop_reason": "target_met", "resumed": True}
        done = self.records.scored_ids(1)
        pending = [c for c in to_run if c["id"] not in done]
        retried = {r["id"] for r in existing if r.get("stage") == 1 and r.get("status") in ("failed", "skipped")}
        retried &= {c["id"] for c in pending}
        print(
            f"stage 1: {len(to_run)} configs, {len(done)} already scored, {len(pending)} to run"
            + (f" ({len(retried)} failed or skipped before, retried)" if retried else ""),
            flush=True,
        )
        if not pending:
            return {"stop_reason": "exhausted"}

        self.workdir.stage1_models.mkdir(parents=True, exist_ok=True)
        fresh_reader = calibration_reader_factory(self.user.make_calib_reader)
        limit = int(self.run_cfg.get("max_identical_failures", 3))
        population = [c["params"] for c in to_run]
        # Failure groups cover this attempt only: a resume usually follows a fix.
        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        skip: dict[str, str] = {}
        durations: list[float] = []
        seq = len(existing)
        for i, c in enumerate(pending, 1):
            seq += 1
            record: dict[str, Any] = {
                "stage": 1,
                "id": c["id"],
                "order": c["order"],
                "seq": seq,
                "label": c["label"],
                "params": c["params"],
                "timestamp": now(),
            }
            if c["id"] in skip:
                record.update(status="skipped", reason=skip[c["id"]], model_path=None)
                self.sink(record)
                continue
            eta = ""
            if durations:
                mean = sum(durations) / len(durations)
                eta = f", ~{mean:.0f} s/config, ETA {mean * (len(pending) - i + 1) / 60:.1f} min"
            print(f"[stage 1 {len(done) + i}/{len(to_run)}] {c['id']}  {c['label']}{eta}", flush=True)
            out = self.workdir.stage1_models / f"{c['id']}.onnx"
            # A file left by an interrupted attempt would pass the exists() check below.
            for stale in out.parent.glob(out.name + "*"):
                stale.unlink()
            t0 = time.time()
            try:
                ModelQuantizer(build_qconfig(c["params"])).quantize_model(
                    model_input=self.model, model_output=str(out), calibration_data_reader=fresh_reader()
                )
                if not out.exists():
                    raise RuntimeError("quantize_model returned without writing a model")
                record["quantize_seconds"] = round(time.time() - t0, 2)
                t1 = time.time()
                metric = as_metric(self.user.evaluate(str(out)))
                record.update(
                    status="ok",
                    metric=metric,
                    drop=drop(metric, self.float_metric, self.hib),
                    target_met=target_met(metric, self.thr, self.hib),
                    eval_seconds=round(time.time() - t1, 2),
                    model_path=str(out),
                )
            except Exception as exc:
                record.update(
                    status="failed",
                    phase="quantize" if "quantize_seconds" not in record else "evaluate",
                    error=f"{type(exc).__name__}: {exc}",
                    error_type=type(exc).__name__,
                    traceback=traceback.format_exc(limit=8),
                    model_path=None,
                )
            durations.append(time.time() - t0)
            self.sink(record)
            self._prune_stage1(record, out)

            if record["status"] == "ok":
                if record.get("target_met"):
                    return {"stop_reason": "target_met", "config": c["id"]}
                continue
            group = groups.setdefault(error_key(record), [])
            group.append(record)
            if len(group) < limit:
                continue
            signature = shared_signature([g["params"] for g in group], population)
            ids = [g["id"] for g in group]
            if not signature:
                return {"stop_reason": "systemic_failure", "error": record["error"][:300], "configs": ids}
            text = ", ".join(f"{k}={v}" for k, v in signature.items())
            for later in pending[i:]:
                if later["id"] not in skip and matches(later["params"], signature):
                    skip[later["id"]] = (
                        f"would fail like {', '.join(ids)} ({record['error_type']}); they all share {text}"
                    )
            print(
                f"    {len(group)} identical failures share {text}: skipping the remaining configs with it", flush=True
            )
            # The rule covers this group. A later failure with the same message has a
            # different cause (its config did not match the rule), so it starts a new group.
            group.clear()
        return {"stop_reason": "exhausted"}

    def _prune_stage1(self, record: dict[str, Any], out: Path) -> None:
        """keep_models=best: keep only the current best stage-1 model on disk."""
        if self.keep != "best":
            return
        best = best_record([r for r in self.current() if r.get("stage") == 1])
        keep_path = best.get("model_path") if best else None
        for path in self.workdir.stage1_models.glob("c*.onnx*"):
            if keep_path is None or not str(path).startswith(keep_path):
                path.unlink(missing_ok=True)

    # -------------------------------------------------------------- stage 2
    def stage2(self, skip: bool) -> dict[str, Any] | None:
        ft = self.configs.get("finetune") or {}
        if not ft.get("enabled"):
            return None
        if skip:
            return {"stop_reason": "skipped_by_user"}
        if self.stop.get("stage1", {}).get("stop_reason") == "target_met":
            return {"stop_reason": "skipped_target_met"}
        records = self.current()
        hit = next((r for r in records if r.get("stage") == 2 and r.get("target_met")), None)
        if hit is not None:  # a resumed run whose fine-tune stage already met the target
            return {"stop_reason": "target_met", "trial": hit["id"], "resumed": True}
        s1 = [r for r in records if r.get("stage") == 1]
        winner = best_record(s1)
        if winner is None:
            return {"stop_reason": "no_valid_config"}
        prior = [r for r in records if r.get("stage") == 2]
        # Failed trials do not use up the budget: a resume usually follows a fix.
        done = sum(1 for r in prior if r.get("status") in ("ok", "duplicate"))
        remaining = int(ft.get("n_trials", 0)) - done
        if remaining <= 0:
            return {"stop_reason": "budget_exhausted", "pinned_from": winner["id"]}
        if ft.get("gpu_devices"):
            import torch

            if not torch.cuda.is_available():
                return {
                    "stop_reason": "error",
                    "error": f"fine-tune devices {ft['gpu_devices']} requested but torch sees no GPU; "
                    "re-plan with cpu devices explicitly (never switched silently)",
                }
        from tuning_lib.stage2 import run_stage2

        pinned = {k: v for k, v in winner["params"].items() if k not in FINETUNE_KEYS}
        print(f"stage 2: {remaining} AutoSearchPro trials, pinned stage-1 winner {winner['id']}", flush=True)
        self.stop["stage2"] = {"stop_reason": "running", "pinned_from": winner["id"]}
        result = run_stage2(
            float_model=self.model,
            float_metric=self.float_metric,
            higher_is_better=self.hib,
            thr=self.thr,
            pinned=pinned,
            finetune_space=ft["space"],
            n_trials=remaining,
            out_dir=self.workdir.stage2_dir,
            make_calib_reader=self.user.make_calib_reader,
            evaluate=self.user.evaluate,
            record_sink=self.sink,
            seq_start=len(self.records.all()),
            prior=[r for r in prior if r.get("status") == "ok"],
        )
        result["pinned_from"] = winner["id"]
        return result

    # ------------------------------------------------------------- delivery
    def deliver(self) -> dict[str, Any] | None:
        best = best_record(self.current())
        if best is None:
            return None
        src = Path(best["model_path"])
        self.workdir.best_dir.mkdir(parents=True, exist_ok=True)
        siblings = [p for p in src.parent.glob(src.name + "*") if p != src]
        if siblings:  # external data references the original file name: keep names intact
            dest = self.workdir.best_dir / src.name
            for p in [src, *siblings]:
                shutil.copy2(p, self.workdir.best_dir / p.name)
        else:
            dest = self.workdir.best_dir / f"{Path(self.model).stem}_quantized.onnx"
            shutil.copy2(src, dest)
        script = self.workdir.best_dir / f"reproduce_{Path(self.model).stem}.py"
        best_config = {
            "generated_at": now(),
            "id": best["id"],
            "stage": best["stage"],
            "label": best.get("label"),
            "params": best["params"],
            "metric": best["metric"],
            "float_metric": self.float_metric,
            "drop": best["drop"],
            "target": self.plan.get("target") or {"type": "none"},
            "target_threshold": self.thr,
            "target_met": best.get("target_met"),
            "stop": self.stop,
            "model_path": str(dest),
            "source_model_path": str(src),
            "reproduce_script": str(script),
            "log": str(self.workdir.log),
        }
        write_json(self.workdir.best_config, best_config)
        render_repro(self.plan, best_config, script)
        if self.keep == "best":
            for path in self.workdir.stage2_dir.glob("quantized_model_*.onnx*"):
                if not str(path).startswith(str(src)):
                    path.unlink(missing_ok=True)
        return best_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--resume", action="store_true", help="continue a run, skipping finished configs")
    parser.add_argument("--skip-stage2", action="store_true", help="do not run the fine-tune stage")
    args = parser.parse_args()

    run = Run(args.plan, args.resume)
    run.log("running")
    run.stop["stage1"] = run.stage1()
    print(f"stage 1 stopped: {run.stop['stage1']['stop_reason']}", flush=True)
    try:
        stage2 = run.stage2(args.skip_stage2)
    except Exception as exc:  # e.g. optuna/torch missing, AutoSearchPro hook changed: still deliver stage 1
        stage2 = {"stop_reason": "error", "error": f"{type(exc).__name__}: {exc}"}
    if stage2 is not None:
        run.stop["stage2"] = stage2
        print(f"stage 2 stopped: {stage2['stop_reason']}" + (f" ({stage2['error']})" if stage2.get("error") else ""))
    best = run.deliver()
    if best is None:
        run.log("finished: no config produced a score")
        print("no config produced a score; see tuning_log.md", file=sys.stderr)
        return 2
    run.log("finished", best)
    print(
        f"\nbest: {best['id']} (stage {best['stage']}) {best['metric']} vs float {best['float_metric']}, drop {best['drop']:+.4g}"
    )
    print(f"  model:     {best['model_path']}")
    print(f"  reproduce: python3 {best['reproduce_script']}")
    print(f"  log:       {run.workdir.log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
