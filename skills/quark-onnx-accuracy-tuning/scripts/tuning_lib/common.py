#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""File layout, JSON I/O and environment facts shared by every script."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import platform
import sys
from pathlib import Path
from typing import Any

WORKFLOW = "quark-onnx-accuracy-tuning"
FINETUNE_KEYS = ("algorithms", "adaround_params", "adaquant_params")


def now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, data: Any) -> None:
    """Write atomically so an interrupted run never leaves a truncated artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
        f.write("\n")
    os.replace(tmp, path)


def write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def is_finite_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def as_metric(value: Any) -> float:
    """Coerce an evaluator result to a finite float; numpy scalars are accepted, bools are not."""
    if isinstance(value, bool):
        raise ValueError(f"evaluator returned a bool ({value!r}); the contract requires a finite float")
    try:
        metric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"evaluator returned {value!r}; the contract requires a finite float") from exc
    if not math.isfinite(metric):
        raise ValueError(f"evaluator returned non-finite value {metric!r}")
    return metric


class Workdir:
    """Every artifact lives under the plan's ``run.workdir``."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()

    @property
    def plan(self) -> Path:
        return self.root / "tuning_plan.json"

    @property
    def model_facts(self) -> Path:
        return self.root / "model_facts.json"

    @property
    def baseline(self) -> Path:
        return self.root / "baseline.json"

    @property
    def configs(self) -> Path:
        return self.root / "configs.json"

    @property
    def results(self) -> Path:
        return self.root / "results.jsonl"

    @property
    def log(self) -> Path:
        return self.root / "tuning_log.md"

    @property
    def stage1_models(self) -> Path:
        return self.root / "models" / "stage1"

    @property
    def stage2_dir(self) -> Path:
        return self.root / "models" / "stage2"

    @property
    def best_dir(self) -> Path:
        return self.root / "best"

    @property
    def best_config(self) -> Path:
        return self.best_dir / "best_config.json"


def load_plan(plan_path: str | Path) -> tuple[dict[str, Any], Workdir]:
    plan = read_json(plan_path)
    if plan.get("workflow") != WORKFLOW:
        raise SystemExit(f"{plan_path} is not a {WORKFLOW} plan (workflow={plan.get('workflow')!r}).")
    workdir = Workdir(plan["run"]["workdir"])
    return plan, workdir


def split_space(space: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split an AutoSearchPro-format space into the stage-1 part and the fine-tune part."""
    stage1 = {k: v for k, v in space.items() if k not in FINETUNE_KEYS}
    finetune = {k: v for k, v in space.items() if k in FINETUNE_KEYS}
    return stage1, finetune


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name, module in (
        ("amd-quark", "quark"),
        ("onnx", "onnx"),
        ("onnxruntime", "onnxruntime"),
        ("numpy", "numpy"),
        ("optuna", "optuna"),
        ("torch", "torch"),
    ):
        try:
            mod = __import__(module)
            versions[name] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            versions[name] = None
    return versions


def ort_providers() -> list[str]:
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:
        return []


def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr, flush=True)
