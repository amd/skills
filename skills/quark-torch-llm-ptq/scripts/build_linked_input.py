#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Build a linked input directory for a file2file run: shards as symbolic links beside the top-level files.

    python3 build_linked_input.py <SOURCE_DIR> <LINKED_INPUT_DIR> [<SHARD> ...]

Name the shards of the minimum-scale experiment, or name none to link every shard: the shards the index lists, or
every top-level safetensors file when the source has no index. A shard is named by its path relative to the source,
as the index and the checkpoint inspection give it.

The new directory gets a copy of each top-level file of the source that is not a shard, a link to each selected
shard at the same relative path, and an index filtered to those shards. Everything else below the source is left out
on purpose: file2file copies every subdirectory to its output and fails on one unreadable file in it. A subdirectory
appears in the linked input only where a selected shard lies in it, and then holds nothing but that link.

The directory must not exist yet, and it must not lie below the source directory, which file2file walks recursively.
When writing fails, the directory is removed again, so the same command can be repeated. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

INDEX = "model.safetensors.index.json"


def _checked(shards: list[str]) -> list[str]:
    """The shard names without repeats, each a relative path that stays inside the source."""
    names = list(dict.fromkeys(shards))
    outside = [name for name in names if Path(name).is_absolute() or ".." in Path(name).parts]
    if outside:
        raise ValueError(f"a shard is named by a relative path inside the source, not: {', '.join(outside)}")
    return names


def build(source: Path, target: Path, shards: list[str]) -> list[str]:
    """Create ``target`` and return the files it holds, as relative paths.

    Raises ``ValueError``: before anything is written when the request is wrong, and after removing ``target`` again
    when writing fails.
    """
    source, target = source.resolve(), target.resolve()
    if not source.is_dir():
        raise ValueError(f"the source is not a directory: {source}")
    if target.exists():
        raise ValueError(f"the linked input already exists: {target}")
    if source == target or source in target.parents:
        raise ValueError(f"the linked input lies below the source directory, which file2file walks: {target}")

    index = source / INDEX
    weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"] if index.is_file() else {}
    # No shard named: every shard of the index, or every top-level shard when there is no index.
    shards = _checked(
        shards or sorted(set(weight_map.values())) or sorted(path.name for path in source.glob("*.safetensors"))
    )
    missing = [name for name in shards if not (source / name).is_file()]
    if missing:
        raise ValueError(f"not in the source directory: {', '.join(missing)}")
    if not shards:
        raise ValueError(f"the source holds no safetensors shard: {source}")

    target.mkdir(parents=True)
    try:
        for path in source.iterdir():
            if path.is_file() and path.suffix != ".safetensors" and path.name != INDEX:
                shutil.copy2(path, target / path.name)
        for name in shards:
            link = target / name
            # The index may name a shard in a subdirectory. The link keeps that place, so the index stays valid.
            link.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(source / name, link)
        if weight_map:
            kept = {name: shard for name, shard in weight_map.items() if shard in shards}
            (target / INDEX).write_text(json.dumps({"metadata": {}, "weight_map": kept}, indent=2), encoding="utf-8")
    except OSError as error:
        # A directory built halfway would block the next attempt: it "already exists".
        shutil.rmtree(target, ignore_errors=True)
        raise ValueError(f"could not build the linked input, and removed it again: {error}") from error
    return sorted(path.relative_to(target).as_posix() for path in target.rglob("*") if not path.is_dir())


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("source_dir", help="The local model directory.")
    parser.add_argument("linked_input_dir", help="The directory to create; it must not exist.")
    parser.add_argument(
        "shards", nargs="*", help="Shards to link, as paths relative to the source; none links every shard."
    )
    args = parser.parse_args()
    try:
        names = build(Path(args.source_dir), Path(args.linked_input_dir), args.shards)
    except ValueError as error:
        print(error, file=sys.stderr)
        raise SystemExit(2) from error
    print("linked input:", names)


if __name__ == "__main__":
    main()
