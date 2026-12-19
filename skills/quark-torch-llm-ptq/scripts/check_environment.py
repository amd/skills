#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Report the environment a Quark PTQ run would use: interpreter, packages, accelerator, and what each flow needs.

    python3 check_environment.py

Read-only. It never stops at a missing or broken package: it prints ``MISSING`` or ``IMPORT FAILED`` and goes on, so
one run shows everything. It prints

- the interpreter, the installed version of each package a flow may need, and where ``quark-cli`` is;
- the Transformers range that the installed ``amd-quark[cli]`` declares;
- whether ``torch``, ``transformers``, and ``quark`` import, with the error when one does not;
- the host kernel, the accelerator driver when the system exposes it, and whether this is a container;
- the accelerator: availability, runtimes, and each visible device with its memory and, on AMD, its architecture;
- whether the installed Quark version has the file2file interface that the script template of this skill calls,
  which says nothing about one model: ``quark_support.py converters`` lists what a model's template carries;
- the variables that change device visibility, architecture, memory allocation, or what Quark accepts.

Only the standard library is required; everything else is imported when it is there.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as metadata
import inspect
import os
import platform
import shutil
import sys
from pathlib import Path

PACKAGES = (
    "torch",
    "amd-quark",
    "safetensors",
    "transformers",
    "datasets",
    "accelerate",
    "huggingface_hub",
    "triton",
    "compressed-tensors",
)
VARIABLES = (
    "HIP_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "HSA_OVERRIDE_GFX_VERSION",
    "PYTORCH_ROCM_ARCH",
    "PYTORCH_HIP_ALLOC_CONF",
    "QUARK_UNFUSED_MOE_ALGO",
)


def declared_transformers_range() -> str:
    """The Transformers requirement of ``amd-quark[cli]``, read from the package metadata."""
    try:
        lines = metadata.requires("amd-quark") or []
    except metadata.PackageNotFoundError:
        return "unknown: amd-quark has no installed metadata"
    try:
        from packaging.requirements import Requirement
    except ImportError:
        return "; ".join(line for line in lines if line.lower().startswith("transformers")) or "not declared"
    found = []
    for line in lines:
        requirement = Requirement(line)
        if requirement.name == "transformers" and (
            requirement.marker is None or requirement.marker.evaluate({"extra": "cli"})
        ):
            found.append(f"transformers{requirement.specifier}")
    return "; ".join(found) or "not declared"


def report_packages() -> None:
    print("Python:", sys.version.split()[0], "|", sys.executable)
    for name in PACKAGES:
        try:
            print(f"{name}: {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            print(f"{name}: MISSING")
    print("quark-cli:", shutil.which("quark-cli") or "MISSING")
    print("Transformers range declared by amd-quark[cli]:", declared_transformers_range())
    for name in ("torch", "transformers", "quark"):
        try:
            module = importlib.import_module(name)
        except Exception as error:  # noqa: BLE001 -- a broken package raises anything
            print(f"import {name}: IMPORT FAILED: {error!r}")
        else:
            where = os.path.dirname(getattr(module, "__file__", None) or "")
            print(f"import {name}: ok | {getattr(module, '__version__', 'unknown')} | {where}")


def report_host() -> None:
    print("kernel:", platform.release())
    for label, path in (
        ("amdgpu driver", "/sys/module/amdgpu/version"),
        ("nvidia driver", "/proc/driver/nvidia/version"),
    ):
        try:
            print(f"{label}:", Path(path).read_text(encoding="utf-8").strip().splitlines()[0])
        except (OSError, IndexError):
            continue
    in_container = os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv")
    print("container:", "yes; its image name is visible only from the host" if in_container else "not detected")


def report_accelerator() -> None:
    try:
        import torch
    except Exception:  # noqa: BLE001 -- already reported by report_packages
        print("accelerator available: unknown, torch does not import")
        return
    try:
        print("accelerator available:", torch.cuda.is_available())
        print("CUDA runtime:", torch.version.cuda, "| HIP runtime:", getattr(torch.version, "hip", None))
        print("device count:", torch.cuda.device_count())
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            free, total = torch.cuda.mem_get_info(index)
            print(
                f"device {index}: {torch.cuda.get_device_name(index)} | {total / 2**30:.0f} GiB total | "
                f"{free / 2**30:.0f} GiB free | architecture {getattr(properties, 'gcnArchName', 'not reported')}"
            )
    except Exception as error:  # noqa: BLE001 -- a mismatched build fails in the driver, with any type
        print(f"accelerator check failed: {error!r}")


def report_file2file_interface() -> None:
    try:
        from quark.torch import LLMTemplate, ModelQuantizer
    except Exception:  # noqa: BLE001 -- already reported by report_packages
        print("file2file interface: unknown, quark does not import")
        return
    parameters = inspect.signature(ModelQuantizer.direct_quantize_checkpoint).parameters
    template = LLMTemplate.get(LLMTemplate.list_available()[0])
    accepted = {"device", "weight_converters"} <= set(parameters)
    print("file2file interface: direct_quantize_checkpoint accepts device and weight_converters:", accepted)
    print(
        "file2file interface: templates have an f2f_weight_converters field:",
        hasattr(template, "f2f_weight_converters"),
    )


def report_variables() -> None:
    for name in VARIABLES:
        print(f"{name}:", os.environ.get(name, "not set"))


def main() -> None:
    argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0]).parse_args()
    report_packages()
    report_host()
    report_accelerator()
    report_file2file_interface()
    report_variables()


if __name__ == "__main__":
    main()
