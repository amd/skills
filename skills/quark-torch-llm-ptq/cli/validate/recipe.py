#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""``quark-cli skill quark-torch-ptq-validate``: the quark-torch-ptq skill's result validation as one command.

It runs the four checks of the skill's ``references/result-validation.md`` with its own
``scripts/quant_validation.py``, unchanged and still runnable alone through ``scripts/run_validation.py``.
Each check's report is written to the run directory as JSON and registered as an artifact; ``<check>_ok``
metrics are 1.0 or 0.0. Every verdict is the script's: the command picks the inputs, skips a check whose
inputs are missing (never passing it) and records the reports. The exclude rules of
the byte-identity check are ``--exclude``, else the ``quantization_config.exclude`` the quantized
checkpoint's ``config.json`` lists; they are never guessed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from quark.experimental.cli.core.errors import RecipeRunError, ValidationError
from quark.experimental.cli.core.params import Params
from quark.experimental.cli.core.recipe import Recipe, RecipeResult, RunContext
from quark.experimental.cli.core.support_matrix import SupportMatrix
from quark.experimental.cli.core.validation import ExistingDir, PositiveInt

CHECKS = ("fuzzy", "auxiliary", "config", "md5")
"""Cheapest first, as the skill runs them."""
README_IGNORE = "*[Rr][Ee][Aa][Dd][Mm][Ee]*.[Mm][Dd]"
"""README Markdown files, which neither quantization flow copies (``references/result-validation.md``)."""


class ValidateParams(Params):
    step: Literal["all", "fuzzy", "auxiliary", "config", "md5", "self-test"] = Field(
        default="all", description="which check to run; 'all' runs the four, cheapest first"
    )
    quantized_model_dir: ExistingDir | None = Field(default=None, description="the quantized checkpoint directory")
    source_model_dir: ExistingDir | None = Field(
        default=None, description="the checkpoint it was quantized from (auxiliary, config and md5)"
    )
    exclude: list[str] | None = Field(
        default=None,
        description="tensor name patterns that must stay byte-identical (md5); default: the exclusions the "
        "quantized config.json lists",
    )
    max_samples: PositiveInt = Field(default=200, description="most tensors the md5 check reads")
    seed: int | None = Field(default=None, description="sampling seed of the md5 check")
    ignore: list[str] | None = Field(
        default=None, description="more auxiliary file patterns not to compare; README Markdown files never are"
    )


def exclude_rules(params: ValidateParams) -> list[str]:
    """``--exclude``, else the modules the quantized checkpoint's ``config.json`` lists as excluded."""
    if params.exclude:
        return params.exclude
    config = (params.quantized_model_dir or Path(".")) / "config.json"
    try:
        exported = json.loads(config.read_text(encoding="utf-8")).get("quantization_config")
    except (OSError, ValueError, AttributeError):
        return []
    rules = exported.get("exclude") if isinstance(exported, dict) else None
    if isinstance(rules, str):  # one pattern, as the script reads it
        return [rules]
    return [str(rule) for rule in rules] if isinstance(rules, list) else []


def has_safetensors(qv: Any, model_dir: Path) -> bool:
    """Whether the skill's script finds shards to read in ``model_dir``: the ones its index lists, else
    its ``*.safetensors`` files. A malformed index counts: the check reads it and fails, it is not skipped."""
    try:
        return bool(qv.resolve_safetensors_shards(model_dir))
    except FileNotFoundError:
        return False
    except (ValueError, TypeError, AttributeError):
        return True


def validate(params: ValidateParams) -> None:
    if params.step == "self-test":
        return
    if params.quantized_model_dir is None:
        raise ValidationError(f"--step {params.step} needs --quantized-model-dir.")
    if params.step in ("auxiliary", "config", "md5") and params.source_model_dir is None:
        raise ValidationError(f"--step {params.step} needs --source-model-dir.")
    if params.step == "md5" and not exclude_rules(params):
        raise ValidationError(
            "--step md5 needs exclude rules: the quantized config.json lists none, so give --exclude."
        )


def _skipped(qv: Any, params: ValidateParams, check: str) -> str | None:
    """Why ``check`` cannot run on these inputs; a malformed file is not a reason, it fails the check."""
    if check in ("fuzzy", "md5") and not has_safetensors(qv, Path(params.quantized_model_dir or ".")):
        return "no safetensors in --quantized-model-dir"
    if check == "fuzzy":
        return None
    if params.source_model_dir is None:
        return "no --source-model-dir"
    if check == "md5" and not has_safetensors(qv, params.source_model_dir):
        return "no safetensors in --source-model-dir"
    if check == "md5" and not exclude_rules(params):
        return "no exclude rules: no --exclude, and the quantized config.json lists none"
    return None


def _report(qv: Any, params: ValidateParams, check: str) -> Any:
    quantized, source = params.quantized_model_dir, params.source_model_dir
    assert quantized is not None  # validate() and _skipped() saw to both
    if check == "fuzzy":
        return qv.get_fuzzy_tensor_names(quantized)
    assert source is not None
    if check == "auxiliary":
        return qv.check_auxiliary_files_copied(source, quantized, ignore=[README_IGNORE, *(params.ignore or [])])
    if check == "config":
        return qv.check_config_json_equal_except_quantization(source / "config.json", quantized / "config.json")
    quant_config: dict[str, Any] = {"exclude": exclude_rules(params), "max_samples": params.max_samples}
    if params.seed is not None:
        quant_config["seed"] = params.seed
    return qv.check_non_quantized_tensors_md5_unchanged(source, quantized, quant_config)


def run(params: ValidateParams, ctx: RunContext) -> RecipeResult:
    from ...scripts import quant_validation as qv

    if params.step == "self-test":
        if qv.run_selftest() != 0:
            raise RecipeRunError("The skill's self-test failed: its scripts are not intact.")
        return RecipeResult(metrics={"self_test_ok": 1.0})
    for check in CHECKS if params.step == "all" else (params.step,):
        if reason := _skipped(qv, params, check):
            ctx.progress("skipped", check=check, reason=reason)
            continue
        ctx.progress("checking", check=check)
        report = _report(qv, params, check)
        path = ctx.run_dir / f"{check}.json"
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        ctx.artifact(check, path)
        if isinstance(report, dict) and "ok" in report:
            ctx.metric(f"{check}_ok", 1.0 if report["ok"] else 0.0)
        else:
            ctx.metric(f"{check}_patterns", float(len(report)))
    return RecipeResult()


recipe = Recipe(
    name="quark-torch-ptq-validate",
    summary="Validate a quantized Hugging Face checkpoint against its source with the quark-torch-ptq skill's checks",
    params=ValidateParams,
    support=SupportMatrix.product(step=["all", "fuzzy", "auxiliary", "config", "md5", "self-test"]),
    run=run,
    validate=validate,
    examples=(
        "quark-cli skill quark-torch-ptq-validate --quantized-model-dir llama-fp8 --source-model-dir Llama-3.2-1B",
        "quark-cli skill quark-torch-ptq-validate --step md5 --quantized-model-dir llama-fp8 "
        "--source-model-dir Llama-3.2-1B --exclude '*lm_head*'",
        "quark-cli skill quark-torch-ptq-validate --step self-test",
    ),
)
