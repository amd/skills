#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Checkpoint facts for model intake, read from safetensors headers without loading a tensor.

A safetensors header holds tensor names, dtypes, and shapes, so this needs only the Python standard library.

    python3 inspect_checkpoint.py <MODEL_DIR>

It prints, in this order:

- the shard count, their size, and the tensor count;
- how many tensors are stored in more than one file;
- how the index agrees with the shards;
- the files beside the shards, such as the tokenizer files;
- the model type and the ``quant_method`` of a source that is already quantized;
- the architecture facts of ``config.json``, read at the top level and in its sub-configs such as ``text_config``,
  and whether it declares custom code;
- each subdirectory, with its unreadable files and the safetensors files inside it;
- the modules with numbered children, such as decoder layers and experts, with their ranges;
- every tensor name pattern, where a number in a name counts as ``*``, with its count, dtypes, and first shape;
- how many weights sit in another shard than their companion tensors;
- the smallest shard set that holds every tensor name pattern.

The walk is recursive, as the walk of file2file is, so a stray safetensors file below the model directory is counted.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

INDEX = "model.safetensors.index.json"
# A path segment that is only a number: `layers.12.` and `experts.3`, but not the digit in `norm1`.
NUMBERED = re.compile(r"(?:(?<=^)|(?<=\.))\d+(?=\.|$)")
# Tensors that belong to a weight without carrying `.weight` in their name.
COMPANION_LEAVES = {"scale", "input_global_scale", "input_scale_2"}
# What the analysis records about the architecture; a multimodal model keeps most of it in a sub-config.
CONFIG_KEYS = (
    "architectures",
    "num_hidden_layers",
    "hidden_size",
    "intermediate_size",
    "moe_intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
    "num_experts",
    "num_local_experts",
    "n_routed_experts",
    "num_experts_per_tok",
    "transformers_version",
    "torch_dtype",
    "dtype",
)


def read_header(shard: Path) -> dict[str, Any]:
    """The tensor entries of one safetensors file: name -> {dtype, shape, data_offsets}."""
    with shard.open("rb") as handle:
        header: dict[str, Any] = json.loads(handle.read(struct.unpack("<Q", handle.read(8))[0]))
    header.pop("__metadata__", None)
    return header


def read_tensors(root: Path) -> tuple[dict[str, tuple[str, str, list[int]]], Counter[str], list[Path]]:
    """Every tensor below ``root`` as name -> (shard, dtype, shape), with how many files store each name."""
    tensors: dict[str, tuple[str, str, list[int]]] = {}
    copies: Counter[str] = Counter()
    shards = sorted(root.rglob("*.safetensors"))
    for shard in shards:
        for name, entry in read_header(shard).items():
            copies[name] += 1
            tensors[name] = (shard.relative_to(root).as_posix(), entry["dtype"], entry["shape"])
    return tensors, copies, shards


def source_quant_method(config: dict[str, Any]) -> Any:
    """The ``quant_method`` of a quantized source, from the top level of the config or from a sub-config."""
    nested = (
        value["quantization_config"]
        for value in config.values()
        if isinstance(value, dict) and "quantization_config" in value
    )
    return (config.get("quantization_config") or next(nested, None) or {}).get("quant_method")


def config_facts(config: dict[str, Any]) -> list[str]:
    """The architecture facts of a config, as ``<path>: <value>`` lines, then the names of its sub-configs."""
    sub_configs = {
        name: value
        for name, value in config.items()
        if isinstance(value, dict) and name.endswith("_config") and name != "quantization_config"
    }
    lines = [f"config {key}: {config[key]}" for key in CONFIG_KEYS if config.get(key) is not None]
    for name, sub_config in sub_configs.items():
        lines += [f"config {name}.{key}: {sub_config[key]}" for key in CONFIG_KEYS if sub_config.get(key) is not None]
    custom_code = "declared: loading the model executes code from its repository" if config.get("auto_map") else "none"
    return [*lines, f"config auto_map: {custom_code}", f"config sub-configs: {', '.join(sub_configs) or 'none'}"]


def numbered_trees(names: list[str]) -> dict[str, set[int]]:
    """Modules with numbered children -> the numbers, such as `model.layers` -> 0..39."""
    trees: dict[str, set[int]] = defaultdict(set)
    for name in names:
        for match in NUMBERED.finditer(name):
            trees[NUMBERED.sub("*", name[: match.start()]).rstrip(".")].add(int(match.group()))
    return trees


def name_patterns(tensors: dict[str, tuple[str, str, list[int]]]) -> list[str]:
    """Each tensor name pattern as ``<pattern> | <count> | <dtypes> | <first shape>``, sorted by pattern."""
    groups: dict[str, list[tuple[str, list[int]]]] = defaultdict(list)
    for name, (_, dtype, shape) in tensors.items():
        groups[NUMBERED.sub("*", name)].append((dtype, shape))
    return [
        f"{pattern} | {len(entries)} | {'/'.join(sorted({dtype for dtype, _ in entries}))} | {entries[0][1]}"
        for pattern, entries in sorted(groups.items())
    ]


def smallest_cover(tensors: dict[str, tuple[str, str, list[int]]]) -> tuple[int, list[str]]:
    """The weights split from their companions, and the shards that hold every tensor name pattern.

    The cover is greedy, then closed over companion tensors: a weight is not recovered without its scale.
    """
    patterns: dict[str, set[str]] = defaultdict(set)  # shard -> the tensor name patterns it holds
    homes: dict[str, set[str]] = defaultdict(set)  # a weight and its companion tensors -> the shards holding them
    for name, (shard, _, _) in tensors.items():
        patterns[shard].add(NUMBERED.sub("*", name))
        cut = name.find(".weight")
        module, _, leaf = name.rpartition(".")
        if cut != -1:
            homes[name[: cut + len(".weight")]].add(shard)
        elif leaf in COMPANION_LEAVES:
            homes[f"{module}.weight"].add(shard)
    todo = set().union(*patterns.values())
    cover: set[str] = set()
    while todo:
        best = max(sorted(patterns), key=lambda shard: len(patterns[shard] & todo))
        cover.add(best)
        todo -= patterns[best]
    while any(shards & cover and not shards <= cover for shards in homes.values()):
        cover |= set().union(*(shards for shards in homes.values() if shards & cover))
    return sum(len(shards) > 1 for shards in homes.values()), sorted(cover)


def describe(root: Path) -> None:
    tensors, copies, shards = read_tensors(root)
    size = sum(path.stat().st_size for path in shards)
    print("shards:", len(shards), f"| {size / 2**30:.2f} GiB | tensors:", len(tensors))
    print("tensors stored in more than one file:", sum(count > 1 for count in copies.values()))

    index = root / INDEX
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        wrong = sum(tensors.get(name, ("",))[0] != shard for name, shard in weight_map.items())
        unlisted = len(set(tensors) - set(weight_map))
        named = len(set(weight_map.values()))
        print(
            f"index: {len(weight_map)} entries in {named} shards | {wrong} not in the shard named | "
            f"{unlisted} tensors unlisted"
        )
    else:
        print("index: missing")
    others = sorted(path.name for path in root.iterdir() if path.is_file() and path.suffix != ".safetensors")
    print("files beside the shards:", ", ".join(others) or "none")

    config_path = root / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        print("model_type:", config.get("model_type"), "| source quant_method:", source_quant_method(config))
        print(*config_facts(config), sep="\n")
    else:
        print("config.json: missing")

    for sub in sorted(path for path in root.iterdir() if path.is_dir()):
        errors: list[OSError] = []
        files: list[str] = []
        for folder, _, names in os.walk(sub, onerror=errors.append):
            files += [os.path.join(folder, name) for name in names]
        unreadable = [str(error.filename) for error in errors] + [n for n in files if not os.access(n, os.R_OK)]
        held = sum(name.endswith(".safetensors") for name in files)
        first = f" | first unreadable: {os.path.relpath(unreadable[0], root)}" if unreadable else ""
        print(f"subdirectory {sub.name}: {len(files)} files | {len(unreadable)} unreadable | {held} safetensors{first}")

    for tree, numbers in sorted(numbered_trees(list(tensors)).items()):
        print(f"numbered children of {tree}: {min(numbers)}..{max(numbers)}")

    patterns = name_patterns(tensors)
    print("tensor name patterns:", len(patterns), "(pattern | tensors | dtypes | first shape)")
    for line in patterns:
        print(f"  {line}")
    split, cover = smallest_cover(tensors)
    print("weights split from their companion tensors across shards:", split)
    print("smallest shard set holding every tensor name pattern:", cover)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("model_dir", help="Local model directory: config.json beside the safetensors shards.")
    args = parser.parse_args()
    root = Path(args.model_dir)
    if not root.is_dir():
        print(f"not a directory: {root}", file=sys.stderr)
        raise SystemExit(2)
    describe(root)


if __name__ == "__main__":
    main()
