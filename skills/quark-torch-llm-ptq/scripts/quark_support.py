#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""What the installed Quark supports for a quantization plan, asked from the package itself.

    python3 quark_support.py list
    python3 quark_support.py template <MODEL_TYPE>
    python3 quark_support.py converters <MODEL_TYPE>
    python3 quark_support.py calibration <MODEL_TYPE> --scheme <SCHEME> [--kv-cache-scheme <SCHEME>]
        [--layer-scheme <PATTERN> <SCHEME>]... [--exclude-layers [<PATTERN> ...]]

- ``list`` prints the registered schemes, algorithms, and model templates.
- ``template`` prints the registered template of a model type as the JSON object that
  ``quark-cli torch-llm-ptq --template_file`` reads: its layer name patterns and exclusions, and the starting
  point of a ``custom_template.json``.
- ``converters`` prints the weight converters that the template gives the file2file flow, one per line as
  ``<source> -> <targets> (<operations>)``, or ``none``. A converter turns a tensor that is not named ``weight``,
  such as a fused expert tensor, into the ``weight`` tensors that file2file quantizes.
- ``calibration`` builds the configuration of a plan and prints its activation quantizers in two lines. A static
  one has scales that must be observed from calibration data; ``none`` there means the schemes of the plan need no
  calibration. A dynamic one needs no calibration, and tells that the scheme quantizes activations as well as
  weights. An algorithm that learns from data needs calibration whatever this prints.

Needs ``amd-quark`` and ``torch``. It uses no accelerator and loads no model. Quark writes its own logging to stderr,
so stdout holds only the answer. Exits 2 when Quark rejects the request, with Quark's own message.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

TEMPLATE_FIELDS = ("model_type", "kv_layers_name", "q_layer_name", "gate_up_layers_name", "exclude_layers_name")


def _template(model_type: str) -> Any:
    # Imported on use: `--help` then answers at once, without the start-up of Quark.
    from quark.torch import LLMTemplate

    return LLMTemplate.get(model_type)


def supported() -> dict[str, list[str]]:
    from quark.torch import LLMTemplate
    from quark.torch.quantization.config.algo_configs import get_supported_algorithm_types

    return {
        "schemes": sorted(LLMTemplate.get_supported_schemes()),
        "algorithms": sorted(get_supported_algorithm_types()),
        "templates": sorted(LLMTemplate.list_available()),
    }


def template_fields(model_type: str) -> dict[str, Any]:
    """The fields of a registered template that a template JSON file may carry, without the unset ones."""
    template = _template(model_type)
    fields = {name: getattr(template, name, None) for name in TEMPLATE_FIELDS}
    return {name: value for name, value in fields.items() if value is not None}


def weight_converters(model_type: str) -> list[str]:
    """The file2file weight converters of a registered template, one description per converter."""
    converters = getattr(_template(model_type), "f2f_weight_converters", None) or []
    return [
        f"{', '.join(converter.source_patterns)} -> {', '.join(converter.target_patterns)} "
        f"({', '.join(type(operation).__name__ for operation in converter.operations)})"
        for converter in converters
    ]


def activation_quantizers(
    model_type: str,
    scheme: str,
    kv_cache_scheme: str | None = None,
    layer_config: dict[str, str] | None = None,
    exclude_layers: list[str] | None = None,
) -> dict[str, list[str]]:
    """Where the configuration of a plan declares an activation quantizer, by whether it is static or dynamic."""
    config = _template(model_type).get_config(
        scheme=scheme,
        kv_cache_scheme=kv_cache_scheme,
        layer_config=layer_config or {},
        exclude_layers=exclude_layers,  # None keeps the template defaults
    )
    layers = {"global": config.global_quant_config, **config.layer_quant_config}
    layers.update({f"kv_cache {name}": layer for name, layer in config.kv_cache_quant_config.items()})
    found: dict[str, list[str]] = {"static": [], "dynamic": []}
    for where, layer in layers.items():
        for tensors in ("input_tensors", "output_tensors"):
            spec = getattr(layer, tensors, None)
            stages = [stage for stage in (spec if isinstance(spec, list) else [spec]) if stage is not None]
            if any(not stage.is_dynamic for stage in stages):
                found["static"].append(f"{where}.{tensors}")
            elif stages:
                found["dynamic"].append(f"{where}.{tensors}")
    return found


def static_activation_quantizers(model_type: str, scheme: str, **plan: Any) -> list[str]:
    """The activation quantizers of a plan whose scales must be observed from calibration data."""
    return activation_quantizers(model_type, scheme, **plan)["static"]


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="Registered schemes, algorithms, and model templates.")
    template = commands.add_parser("template", help="A registered template as template-file JSON.")
    template.add_argument("model_type")
    converters = commands.add_parser("converters", help="The file2file weight converters of a registered template.")
    converters.add_argument("model_type")
    calibration = commands.add_parser("calibration", help="The static and dynamic activation quantizers of a plan.")
    calibration.add_argument("model_type")
    calibration.add_argument("--scheme", required=True, help="The global scheme of the plan.")
    calibration.add_argument("--kv-cache-scheme", default=None, help="The planned KV-cache scheme, if any.")
    calibration.add_argument(
        "--layer-scheme",
        nargs=2,
        action="append",
        default=[],
        metavar=("PATTERN", "SCHEME"),
        help="One per-layer override of the plan; repeat for each.",
    )
    calibration.add_argument(
        "--exclude-layers",
        nargs="*",
        default=None,
        help="The planned exclusions when they replace the template defaults; omit to keep the defaults.",
    )
    args = parser.parse_args()

    try:
        if args.command == "list":
            for name, values in supported().items():
                print(f"{name}:", values)
        elif args.command == "template":
            print(json.dumps(template_fields(args.model_type), indent=2))
        elif args.command == "converters":
            lines = weight_converters(args.model_type)
            print(f"file2file weight converters of {args.model_type}:", len(lines) or "none")
            for line in lines:
                print(f"  {line}")
        else:
            found = activation_quantizers(
                args.model_type, args.scheme, args.kv_cache_scheme, dict(args.layer_scheme), args.exclude_layers
            )
            print("static activation quantizers:", found["static"] or "none")
            print("dynamic activation quantizers:", found["dynamic"] or "none")
    except Exception as error:  # noqa: BLE001 -- Quark raises several types for an unknown name or a refused plan
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
