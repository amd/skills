#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Step 4: write the standalone end-to-end reproduce script for the selected config.

The generated script depends only on ``quark.onnx`` and the user's own reader and
evaluator files, not on this skill. It spells the config out as explicit
``QConfig(...)`` code, quantizes the float model, and scores both models with the
user's evaluator.

Usage:
    python3 render_repro.py --plan <workdir>/tuning_plan.json
"""

from __future__ import annotations

import argparse
import enum
import sys
from pathlib import Path
from typing import Any

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from tuning_lib.common import load_plan, now, read_json, write_text  # noqa: E402
from tuning_lib.qconfig_builder import _joint_numiter_lr, _maps, convert_exclude  # noqa: E402


class _Code:
    """Render Python source for config values and collect the imports they need."""

    def __init__(self) -> None:
        self.imports: dict[str, set[str]] = {}

    def need(self, obj: type[Any]) -> str:
        import quark.onnx

        # Prefer the public re-export over the defining module.
        module = "quark.onnx" if getattr(quark.onnx, obj.__name__, None) is obj else obj.__module__
        self.imports.setdefault(module, set()).add(obj.__name__)
        return obj.__name__

    def value(self, v: Any, indent: int = 0) -> str:
        if isinstance(v, enum.Enum):
            return f"{self.need(type(v))}.{v.name}"
        if isinstance(v, type):
            return self.need(v)
        if isinstance(v, dict):
            if not v:
                return "{}"
            pad = " " * (indent + 4)
            body = "".join(f"{pad}{k!r}: {self.value(x, indent + 4)},\n" for k, x in v.items())
            return "{\n" + body + " " * indent + "}"
        if isinstance(v, tuple):
            return "(" + ", ".join(self.value(x, indent) for x in v) + ("," if len(v) == 1 else "") + ")"
        if isinstance(v, list):
            return "[" + ", ".join(self.value(x, indent) for x in v) + "]"
        return repr(v)

    def call(self, cls: Any, kwargs: dict[str, Any], indent: int) -> str:
        name = self.need(cls)
        if not kwargs:
            return f"{name}()"
        pad = " " * (indent + 4)
        body = "".join(f"{pad}{k}={self.value(x, indent + 4)},\n" for k, x in kwargs.items())
        return f"{name}(\n{body}{' ' * indent})"

    def import_block(self) -> str:
        return "\n".join(f"from {mod} import {', '.join(sorted(names))}" for mod, names in sorted(self.imports.items()))


def _spec_kwargs(spec_params: dict[str, Any] | None, maps: dict[str, Any]) -> dict[str, Any]:
    kwargs = {k: v for k, v in (spec_params or {}).items() if k != "only_if"}
    for field in ("calibration_method", "scale_type", "quant_granularity", "data_type"):
        if isinstance(kwargs.get(field), str):
            kwargs[field] = maps[field][kwargs[field]]
    return kwargs


def config_source(params: dict[str, Any]) -> tuple[str, str]:
    """Return (import block, body of build_config()) for one params dict."""
    from quark.onnx import QConfig, QLayerConfig

    maps = _maps()
    code = _Code()
    p = dict(params)
    act = code.call(maps["spec"][p.pop("activation")], _spec_kwargs(p.pop("activation_params", None), maps), 12)
    wgt = code.call(maps["spec"][p.pop("weight")], _spec_kwargs(p.pop("weight_params", None), maps), 12)

    algos = []
    algorithm = p.pop("algorithms", None)
    blocks = {"adaround": p.pop("adaround_params", None), "adaquant": p.pop("adaquant_params", None)}
    if algorithm is not None:
        algos.append(code.call(maps["algorithm"][algorithm], _joint_numiter_lr(blocks[algorithm] or {}), 12))
    cle_algo = p.pop("cle_algo", None)
    cle_params = {k: v for k, v in (p.pop("cle_params", None) or {}).items() if k != "only_if"}
    if cle_algo == "cle":
        algos.append(code.call(maps["algorithm"]["cle"], cle_params, 12))

    exclude = convert_exclude(p.pop("exclude", None))
    specific = p.pop("specific_layer_config", None)
    layer_type = p.pop("layer_type_config", None)
    use_ext = bool(p.pop("use_external_data_format", False))
    extra = dict(p.pop("extra_options", None) or {})
    extra.update(p)

    lines = [
        f"    return {code.need(QConfig)}(",
        f"        global_config={code.need(QLayerConfig)}(",
        f"            activation={act},",
        f"            weight={wgt},",
        "        ),",
    ]
    if specific:
        lines.append(f"        specific_layer_config={code.value(specific, 8)},")
    if layer_type:
        lines.append(f"        layer_type_config={code.value(layer_type, 8)},")
    if exclude:
        lines.append(f"        exclude={code.value(exclude, 8)},")
    if use_ext:
        lines.append("        use_external_data_format=True,")
    lines.append(
        "        algo_config=["
        + (("\n            " + ",\n            ".join(algos) + ",\n        ") if algos else "")
        + "],"
    )
    lines.append(f"        extra_options={code.value(extra, 8)},")
    lines.append("    )")
    code.need(__import__("quark.onnx", fromlist=["ModelQuantizer"]).ModelQuantizer)
    return code.import_block(), "\n".join(lines)


TEMPLATE = '''#
# Generated by quark-onnx-accuracy-tuning on {generated}.
#
"""Reproduce the tuned AMD Quark ONNX quantization of {model_name}.

Selected config {cid} (stage {stage}):
    {label}
Logged result: {metric_name} = {metric} (float {float_metric}, drop {drop}); target met: {target_met}

Run:
    python3 {script_name}                  # quantize, then score the float and quantized models
    python3 {script_name} --skip-eval      # quantize only
    python3 {script_name} --skip-quantize  # score an existing --output model
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

{imports}

FLOAT_MODEL = {float_model!r}
DEFAULT_OUTPUT = str(Path(__file__).resolve().parent / {output_name!r})
READER_FILE = {reader_file!r}
READER_FACTORY = {reader_factory!r}
EVALUATOR_FILE = {evaluator_file!r}
EVALUATOR_FUNCTION = {evaluator_function!r}
HIGHER_IS_BETTER = {hib!r}
LOGGED_METRIC = {metric!r}
LOGGED_FLOAT_METRIC = {float_metric!r}


def build_config():
{body}


_LOADED = {{}}


def _load(path, attr):
    path = Path(path).resolve()
    if path not in _LOADED:
        sys.path.insert(0, str(path.parent))
        name = f"{{path.stem}}_repro"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses and pickle look the module up by name
        spec.loader.exec_module(module)
        _LOADED[path] = module
    return getattr(_LOADED[path], attr)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="where to write the quantized model")
    parser.add_argument("--skip-quantize", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    if not args.skip_quantize:
        reader = _load(READER_FILE, READER_FACTORY)()
        t0 = time.time()
        ModelQuantizer(build_config()).quantize_model(
            model_input=FLOAT_MODEL, model_output=args.output, calibration_data_reader=reader
        )
        print(f"quantized model: {{args.output}} ({{time.time() - t0:.1f}} s)")

    if not args.skip_eval:
        evaluate = _load(EVALUATOR_FILE, EVALUATOR_FUNCTION)
        float_metric = float(evaluate(FLOAT_MODEL))
        quant_metric = float(evaluate(args.output))
        drop = float_metric - quant_metric if HIGHER_IS_BETTER else quant_metric - float_metric
        print(f"float     {{float_metric}}   (logged {{LOGGED_FLOAT_METRIC}})")
        print(f"quantized {{quant_metric}}   (logged {{LOGGED_METRIC}})")
        print(f"drop      {{drop}}")
        print(f"difference from the logged result: {{quant_metric - LOGGED_METRIC:+.6g}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def render_repro(plan: dict[str, Any], best: dict[str, Any], script_path: Path) -> Path:
    imports, body = config_source(best["params"])
    stem = Path(plan["model"]["path"]).stem
    uc = plan["user_code"]
    text = TEMPLATE.format(
        generated=now(),
        model_name=Path(plan["model"]["path"]).name,
        cid=best["id"],
        stage=best["stage"],
        label=best.get("label", ""),
        metric_name=plan["metric"].get("name", "metric"),
        metric=best["metric"],
        float_metric=best["float_metric"],
        drop=best["drop"],
        target_met=best.get("target_met"),
        script_name=script_path.name,
        imports=imports,
        float_model=plan["model"]["path"],
        output_name=f"{stem}_reproduced.onnx",
        reader_file=uc["reader_file"],
        reader_factory=uc.get("reader_factory", "make_calib_reader"),
        evaluator_file=uc["evaluator_file"],
        evaluator_function=uc.get("evaluator_function", "evaluate"),
        hib=bool(plan["metric"].get("higher_is_better", True)),
        body=body,
    )
    compile(text, str(script_path), "exec")  # never hand the user a script that does not parse
    write_text(script_path, text)
    return script_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", required=True)
    args = parser.parse_args()
    plan, workdir = load_plan(args.plan)
    best = read_json(workdir.best_config)
    path = render_repro(plan, best, Path(best["reproduce_script"]))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
