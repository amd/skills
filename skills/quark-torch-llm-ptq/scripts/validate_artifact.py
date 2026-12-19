#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Validate workflow artifacts against the contracts of this skill.

    python3 validate_artifact.py <ARTIFACT> [<ARTIFACT> ...]

The contract is chosen by the file name: ``model_analysis.json``, ``quant_plan.json``, ``run_manifest.yaml``, or
``validation_report.json``. For each file it prints ``ok``, or every violation with the path of the value at fault.
Exits 0 when every file is valid, 1 when one violates its contract, and 2 when a file cannot be read or is not one of
the four artifacts.

The contracts are JSON Schema files under ``references/contracts/``. This checks the keywords they use and refuses a
contract that uses another one, so it needs no ``jsonschema`` package. Standard library only, plus PyYAML to read
``run_manifest.yaml``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

CONTRACTS_DIR = Path(__file__).resolve().parents[1] / "references" / "contracts"
ARTIFACT_SCHEMAS = {
    "model_analysis.json": "model_analysis.schema.json",
    "quant_plan.json": "quant_plan.schema.json",
    "run_manifest.yaml": "run_manifest.schema.json",
    "validation_report.json": "validation_report.schema.json",
}
CHECKED_KEYWORDS = {"type", "enum", "minimum", "required", "properties", "additionalProperties", "items"}
ANNOTATIONS = {"$schema", "$id", "title", "description"}

_JSON_TYPES: dict[str, type | tuple[type, ...]] = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "null": type(None),
}


def _has_type(value: Any, name: str) -> bool:
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    return isinstance(value, _JSON_TYPES[name])


def schema_errors(value: Any, schema: dict[str, Any], where: str = "$") -> list[str]:
    """Violations of the JSON Schema keywords the contracts use.

    Covers ``type``, ``enum``, ``minimum``, ``required``, ``properties``, ``additionalProperties``, and ``items``.
    Raises ``ValueError`` for a schema that uses any other keyword, rather than passing what it cannot check.
    """
    unknown = set(schema) - CHECKED_KEYWORDS - ANNOTATIONS
    if unknown:
        raise ValueError(f"{where}: the contract uses keywords this validator does not check: {sorted(unknown)}")
    types = schema.get("type")
    if types is not None:
        names = [types] if isinstance(types, str) else list(types)
        if not any(_has_type(value, name) for name in names):
            return [f"{where}: expected {' or '.join(names)}, found {type(value).__name__}"]

    errors: list[str] = []
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{where}: {value!r} is not one of {schema['enum']}")
    if "minimum" in schema and value < schema["minimum"]:
        errors.append(f"{where}: {value!r} is below the minimum {schema['minimum']}")
    if isinstance(value, dict):
        errors += [f"{where}: missing required '{key}'" for key in schema.get("required", []) if key not in value]
        properties = schema.get("properties", {})
        additional = schema.get("additionalProperties", True)
        for key, item in value.items():
            item_schema = properties.get(key, additional)
            if isinstance(item_schema, dict):
                errors += schema_errors(item, item_schema, f"{where}.{key}")
            elif item_schema is False:
                errors.append(f"{where}: unexpected property '{key}'")
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            errors += schema_errors(item, schema["items"], f"{where}[{index}]")
    return errors


def load_schema(artifact_name: str) -> dict[str, Any]:
    """The contract of an artifact, by its file name. Raises ``ValueError`` for another name."""
    if artifact_name not in ARTIFACT_SCHEMAS:
        raise ValueError(f"not a workflow artifact, expected one of {', '.join(ARTIFACT_SCHEMAS)}")
    schema: dict[str, Any] = json.loads((CONTRACTS_DIR / ARTIFACT_SCHEMAS[artifact_name]).read_text(encoding="utf-8"))
    return schema


def parse(path: Path) -> Any:
    """The content of a JSON or YAML artifact. Raises ``ValueError`` when it cannot be parsed."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        try:
            return json.loads(text)
        except ValueError as error:
            raise ValueError(f"does not parse as JSON: {error}") from error
    try:
        import yaml
    except ImportError as error:
        raise ValueError("PyYAML is not installed, so this YAML file cannot be read") from error
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ValueError(f"does not parse as YAML: {' '.join(str(error).split())}") from error


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("artifacts", nargs="+", help="Paths of workflow artifacts; the file name selects the contract.")
    args = parser.parse_args()
    status = 0
    for name in args.artifacts:
        path = Path(name)
        try:
            errors = schema_errors(parse(path), load_schema(path.name))
        except (OSError, ValueError) as error:
            print(f"{path}: cannot be validated: {error}")
            status = 2
            continue
        if errors:
            print(f"{path}: {len(errors)} violation(s) of {ARTIFACT_SCHEMAS[path.name]}")
            for error in errors:
                print(f"  {error}")
            status = max(status, 1)
        else:
            print(f"{path}: ok")
    raise SystemExit(status)


if __name__ == "__main__":
    main()
