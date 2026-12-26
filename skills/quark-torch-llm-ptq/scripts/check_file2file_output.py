#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Structural checks that only a file2file output needs, from safetensors headers and the exported ``config.json``.

    python3 check_file2file_output.py <OUTPUT_DIR>

It prints one line per check: ``PASS``, or ``FAIL (<count>)`` with up to five offending names.

- the index lists every tensor in its shard;
- every weight scale sits beside its weight;
- every Linear weight is quantized or excluded;
- no floating-point matrix sits outside the weights;
- a static activation quantizer has its scales.

Exits 0 when every check passes, 1 when one fails, and 2 when the directory cannot be checked. No tensor payload is
read. Standard library only.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

INDEX = "model.safetensors.index.json"
FLOAT_DTYPES = {"F16", "BF16", "F32", "F64"}
ACTIVATION_SCALES = {"input_scale", "output_scale"}


def read_tensors(root: Path) -> dict[str, tuple[str, str, list[int]]]:
    """Every tensor below ``root`` as name -> (shard, dtype, shape)."""
    tensors: dict[str, tuple[str, str, list[int]]] = {}
    for shard in sorted(root.rglob("*.safetensors")):
        with shard.open("rb") as handle:
            header = json.loads(handle.read(struct.unpack("<Q", handle.read(8))[0]))
        for name, entry in header.items():
            if name != "__metadata__":
                tensors[name] = (shard.relative_to(root).as_posix(), entry["dtype"], entry["shape"])
    return tensors


def has_static_activation(layer: dict[str, Any] | None) -> bool:
    """Whether a layer configuration declares an activation quantizer whose scale is observed from data."""
    for key in ("input_tensors", "output_tensors"):
        spec = (layer or {}).get(key)
        if any(stage and not stage.get("is_dynamic") for stage in (spec if isinstance(spec, list) else [spec])):
            return True
    return False


def run_checks(root: Path) -> dict[str, list[str]]:
    """Each check with the names that fail it. Raises ``ValueError`` when the directory cannot be checked."""
    config_path = root / "config.json"
    if not config_path.is_file():
        raise ValueError(f"no config.json in {root}")
    quant = json.loads(config_path.read_text(encoding="utf-8")).get("quantization_config")
    if not isinstance(quant, dict):
        raise ValueError(f"{config_path} carries no quantization_config: this is not a quantized output")
    tensors = read_tensors(root)
    if not tensors:
        raise ValueError(f"no safetensors file in {root}")
    exclude = quant.get("exclude") or []
    index = root / INDEX
    weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"] if index.is_file() else None

    def excluded(module: str) -> bool:
        return any(fnmatch.fnmatch(module, pattern) for pattern in exclude)

    homes: dict[str, set[str]] = defaultdict(set)  # module -> shards holding its weight and weight scales
    scaled = set()  # modules whose weight has a scale, that is, quantized modules
    for name, (shard, _, _) in tensors.items():
        module, _, leaf = name.rpartition(".")
        if leaf == "weight" or leaf.startswith("weight_scale"):
            homes[module].add(shard)
        if leaf.startswith("weight_scale"):
            scaled.add(module)
    # A weight_scale_groups scale belongs to the "<module>.shard_<i>.weight" members, not to "<module>.weight".
    shared = scaled & {name.split(".shard_")[0] for name in tensors if ".shard_" in name}

    layers = [quant.get("global_quant_config"), *(quant.get("layer_quant_config") or {}).values()]
    return {
        "the index lists every tensor in its shard": [f"{INDEX} is missing"]
        if weight_map is None
        else sorted(
            name
            for name in set(tensors) | set(weight_map)
            if name not in tensors or weight_map.get(name) != tensors[name][0]
        ),
        "every weight scale sits beside its weight": sorted(
            module for module in scaled - shared if f"{module}.weight" not in tensors or len(homes[module]) > 1
        ),
        "every Linear weight is quantized or excluded": sorted(
            name
            for name, (_, _, shape) in tensors.items()
            if name.endswith(".weight")
            and len(shape) >= 2
            and not name[: -len(".weight")].endswith("norm")
            and "embed" not in name
            and name[: -len(".weight")] not in scaled
            and name[: -len(".weight")].split(".shard_")[0] not in shared
            and not excluded(name[: -len(".weight")])
        ),
        "no floating-point matrix sits outside the weights": sorted(
            name
            for name, (_, dtype, shape) in tensors.items()
            if len(shape) >= 2
            and dtype in FLOAT_DTYPES
            and not name.endswith(".weight")
            and not name.rpartition(".")[2].startswith("weight_scale")
            and not excluded(name)
            and not excluded(name.rpartition(".")[0])
        ),
        "a static activation quantizer has its scales": []
        if not any(map(has_static_activation, layers))
        or any(name.rpartition(".")[2] in ACTIVATION_SCALES for name in tensors)
        else ["no input_scale or output_scale tensor in any shard"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("output_dir", help="The directory a file2file run wrote.")
    args = parser.parse_args()
    try:
        checks = run_checks(Path(args.output_dir))
    except (ValueError, OSError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(2) from error
    for name, failures in checks.items():
        print("PASS" if not failures else f"FAIL ({len(failures)})", name, *failures[:5], sep="  ")
    raise SystemExit(1 if any(checks.values()) else 0)


if __name__ == "__main__":
    main()
