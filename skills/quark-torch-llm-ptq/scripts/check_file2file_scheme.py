#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Does file2file write the same export as the standard flow for a scheme, and does Quark reload it?

file2file never calls the exporter: it has its own writer. For some schemes that writer produces exactly what
``export_safetensors`` produces; for others it does not, and Quark cannot load the result. This script settles the
question for the installed Quark and one or more schemes. On a tiny random model it quantizes the same weights
through both flows, compares every tensor, loads both outputs with Quark's importer, and compares their logits.

It needs ``torch``, ``transformers`` and ``amd-quark``, no accelerator, and a few seconds per scheme. Everything is
written to a temporary directory that is removed afterwards.

    python3 check_file2file_scheme.py mxfp4 [more schemes ...] [--device cpu]

For each scheme one line goes to stdout: ``RESULT`` followed by a JSON object whose ``verdict`` is one of

- ``identical``: every tensor of the two outputs is byte-identical. file2file may be used.
- ``reloads``: tensors differ, but Quark loads and runs the file2file output. ``differences`` names what differs and
  ``relative_output_difference`` says how far the logits are from those of the standard export. file2file may be
  used, with that difference stated in the plan.
- ``not_reloadable``: Quark cannot load or run the file2file output. Use the standard flow.
- ``file2file_failed``: file2file itself raised. Use the standard flow.
- ``standard_failed``: the standard flow raised on the tiny model, so there is nothing to compare with.

Other output on stdout and stderr is Quark's own logging.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from quark.torch import LLMTemplate, ModelQuantizer, export_safetensors, import_model_from_safetensors

VOCAB_SIZE = 128
# Sizes divisible by every group size the built-in schemes use, up to 128.
HIDDEN_SIZE = 256
INTERMEDIATE_SIZE = 512


def build_tiny_checkpoint(directory: Path) -> None:
    """A random two-layer Llama in bf16: the formats under test do not depend on the architecture."""
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=INTERMEDIATE_SIZE,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
    )
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(str(directory))


def inventory(directory: Path) -> dict[str, tuple[str, tuple[int, ...], str]]:
    """Tensor name -> (dtype, shape, md5 of the stored bytes), read straight from the safetensors files."""
    found = {}
    for shard in sorted(directory.glob("*.safetensors")):
        with shard.open("rb") as handle:
            length = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(length))
            for name, entry in header.items():
                if name == "__metadata__":
                    continue
                begin, end = entry["data_offsets"]
                handle.seek(8 + length + begin)
                found[name] = (entry["dtype"], tuple(entry["shape"]), hashlib.md5(handle.read(end - begin)).hexdigest())
    return found


def describe(error: Exception) -> str:
    return f"{type(error).__name__}: {str(error)[:200]}"


def check_scheme(scheme: str, source: Path, work: Path, device: str) -> dict[str, Any]:
    result: dict[str, Any] = {"scheme": scheme}
    file2file_dir, standard_dir = work / f"{scheme}-file2file", work / f"{scheme}-standard"
    input_ids = torch.randint(0, VOCAB_SIZE, (1, 8), generator=torch.Generator().manual_seed(0)).to(device)

    def logits(directory: Path) -> torch.Tensor:
        loaded = import_model_from_safetensors(None, str(directory), device=device)
        with torch.no_grad():
            return loaded(input_ids=input_ids).logits.float().cpu()

    # The standard flow: the calls `quark-cli torch-llm-ptq` makes, with one random batch for calibration.
    try:
        model = AutoModelForCausalLM.from_pretrained(str(source), dtype="auto").to(device)
        quantizer = ModelQuantizer(LLMTemplate.get("llama").get_config(scheme=scheme))
        model = quantizer.quantize_model(model, DataLoader([{"input_ids": input_ids[0]}], batch_size=1))
        model = quantizer.freeze(model)
        with torch.no_grad():
            export_safetensors(
                model=model,
                output_dir=str(standard_dir),
                custom_mode="quark",
                weight_format="real_quantized",
                pack_method="reorder",
            )
        reference = logits(standard_dir)
    except Exception as error:  # noqa: BLE001 -- whatever the flow raises is the finding
        return result | {"verdict": "standard_failed", "error": describe(error)}

    try:
        config = LLMTemplate.get("llama").get_config(scheme=scheme)
        ModelQuantizer(config).direct_quantize_checkpoint(
            pretrained_model_path=str(source), save_path=str(file2file_dir), device=device
        )
        if not any(file2file_dir.glob("*.safetensors")):
            raise RuntimeError("file2file returned without writing a shard")
    except Exception as error:  # noqa: BLE001
        return result | {"verdict": "file2file_failed", "error": describe(error)}

    standard, file2file = inventory(standard_dir), inventory(file2file_dir)
    differing = sorted(name for name in set(standard) & set(file2file) if standard[name] != file2file[name])
    differences = [
        f"{name.rsplit('.', 1)[-1]}: {standard[name][0]} {list(standard[name][1])} in the standard export, "
        f"{file2file[name][0]} {list(file2file[name][1])} from file2file"
        for name in differing
    ]
    differences += [
        f"{name.rsplit('.', 1)[-1]}: only in the standard export" for name in set(standard) - set(file2file)
    ]
    differences += [f"{name.rsplit('.', 1)[-1]}: only from file2file" for name in set(file2file) - set(standard)]
    result["tensors_compared"] = len(set(standard) | set(file2file))
    result["tensors_differing"] = len(differing) + len(set(standard) ^ set(file2file))
    result["differences"] = sorted(set(differences))[:8]

    try:
        difference = float((logits(file2file_dir) - reference).abs().max() / reference.abs().max())
    except Exception as error:  # noqa: BLE001
        return result | {"verdict": "not_reloadable", "error": describe(error)}
    result["relative_output_difference"] = round(difference, 6)
    return result | {"verdict": "identical" if not result["tensors_differing"] else "reloads"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("schemes", nargs="+", help="Scheme names as LLMTemplate.get_supported_schemes() lists them.")
    parser.add_argument("--device", default="cpu", help="Device for both flows; the tiny model does not need a GPU.")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="quark-file2file-scheme-") as scratch:
        source = Path(scratch) / "tiny-llama"
        build_tiny_checkpoint(source)
        for scheme in args.schemes:
            print("RESULT", json.dumps(check_scheme(scheme, source, Path(scratch), args.device)), flush=True)


if __name__ == "__main__":
    main()
