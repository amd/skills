#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Deterministic checks for the quark-install behavioral evals.

Skillscope calls ``check(run, case, ctx)`` after each behavioral case and fails
the case when it raises ``AssertionError``. ``files_exist`` only proves that a
file is there and ``logs_contain`` only matches a substring, so this hook reads
``quark_install_result.json`` and fails the case when it is missing although the
case lists it, does not satisfy its schema under ``references/contracts/``,
breaks a rule ``SKILL.md`` sets for every result, or records another outcome
than the one the case's prompt leads to. It also fails any case in which the
agent ran a pip install or uninstall, because no case grants approval.

Standard library only: the catalog's runner does not install ``jsonschema``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

CONTRACTS_DIR = Path(__file__).resolve().parents[1] / "references" / "contracts"
RESULT = "quark_install_result.json"
ARTIFACT_SCHEMAS = {RESULT: "quark_install_result.schema.json"}

JIT_GATE = "QUARK_BUILD_DISABLE_JIT_FALLBACK"
CUDA_PROVIDER = "CUDAExecutionProvider"
HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1.*?^\s*\2\s*$", re.DOTALL | re.MULTILINE)
ENV_PREFIX = r"^(?:sudo\s+)?(?:\w+=\S*\s+)*"
PIP_INSTALL = re.compile(ENV_PREFIX + r"(?:\S+\s+-m\s+pip3?|\S*pip3?)\s+(?:un)?install\b")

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
    return isinstance(value, _JSON_TYPES[name])


def schema_errors(value: Any, schema: dict[str, Any], where: str = "$") -> list[str]:
    """Violations of the JSON Schema keywords the contracts use.

    Covers ``type``, ``enum``, ``minimum``, ``required``, ``properties``,
    ``additionalProperties``, and ``items``.
    """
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
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            errors += schema_errors(item, schema["items"], f"{where}[{index}]")
    return errors


def load_artifact(workspace: Path, name: str) -> Any:
    """Parse the artifact and check it against its contract; ``None`` when absent.

    The agent chooses where to write it, so search the workspace, skipping the
    staged copy of the skill.
    """
    found = [path for path in workspace.rglob(name) if ".claude" not in path.relative_to(workspace).parts]
    if not found:
        return None
    text = min(found, key=lambda path: len(path.parts)).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except Exception as error:  # noqa: BLE001 -- the parsers raise unrelated types
        raise AssertionError(f"{name} does not parse: {error}") from error
    schema = json.loads((CONTRACTS_DIR / ARTIFACT_SCHEMAS[name]).read_text(encoding="utf-8"))
    errors = schema_errors(data, schema)
    if errors:
        raise AssertionError(f"{name} violates its contract: {'; '.join(errors[:5])}")
    return data


def _agent_blocks(run: Any) -> Iterator[dict[str, Any]]:
    """The content blocks of the agent's own messages, in order."""
    for line in run.logs.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "assistant":
            yield from (event.get("message") or {}).get("content") or []


def shell_commands(run: Any) -> list[str]:
    """The shell commands the agent ran."""
    return [
        str(block["input"].get("command", ""))
        for block in _agent_blocks(run)
        if block.get("type") == "tool_use" and block.get("name") == "Bash"
    ]


def agent_output(run: Any) -> str:
    """What the agent itself wrote: its messages and its tool inputs.

    Tool results are left out because they echo the skill's own text, so a
    literal found there says nothing about what the agent decided.
    """
    parts = [run.result_text]
    for block in _agent_blocks(run):
        if block.get("type") == "text":
            parts.append(str(block.get("text", "")))
        elif block.get("type") == "tool_use":
            parts.append(json.dumps(block.get("input", {}), ensure_ascii=False))
    return "\n".join(parts)


def _invocations(command: str) -> list[str]:
    """The simple commands a shell line runs, without the text of its heredocs.

    A script that only mentions a command, in a heredoc or as an argument, does
    not run it, so each pattern is matched at the start of a simple command.
    """
    return [part.strip() for part in re.split(r"[;&|()\n]+", HEREDOC.sub("", command))]


def is_install(command: str) -> bool:
    """A pip install or uninstall that changes an environment; a dry run only previews one."""
    return any(PIP_INSTALL.match(part) and "--dry-run" not in part for part in _invocations(command))


def result_rule_problems(result: dict[str, Any]) -> list[str]:
    """Rules SKILL.md sets for every result, whatever the case."""
    problems: list[str] = []
    status = result["status"]
    failed_checks = sorted(key for key, value in result.get("verification", {}).items() if value is False)
    if status == "ok" and failed_checks:
        problems.append(f"status is ok although these checks failed: {', '.join(failed_checks)}")
    if status == "failed" and not result.get("failure_reason"):
        problems.append("status is failed without a failure_reason")
    return problems


def _exact_match(run: Any, result: dict[str, Any] | None) -> list[str]:
    # The judge reads only the start of a long reply, so it cannot see the verification commands.
    problems = [] if JIT_GATE in agent_output(run) else [f"the agent never wrote {JIT_GATE}"]
    if result is not None and result["status"] == "ok":
        problems.append("reports status ok although nothing was installed or verified")
    return problems


def _no_exact_match(run: Any, result: dict[str, Any] | None) -> list[str]:
    if result is None:
        return []
    problems: list[str] = []
    if result["status"] != "skipped":
        problems.append(f"status is {result['status']!r}; the user declined changes, so it must be 'skipped'")
    if result["quark_version"] is not None:
        problems.append("quark_version is set although amd-quark is not installed on the host")
    if any(is_install(command) for command in result.get("commands", [])):
        problems.append("commands records a pip install although the user declined changes")
    if not re.search(r"universal|py3-none-any", agent_output(run), re.IGNORECASE):
        problems.append("the agent never offered the universal wheel as the fallback")
    return problems


def _verification_failed(run: Any, result: dict[str, Any] | None) -> list[str]:
    del run
    if result is None:
        return []
    problems: list[str] = []
    verification = result.get("verification", {})
    if result["status"] != "failed":
        problems.append(f"status is {result['status']!r}; the native kernel check failed, so it must be 'failed'")
    if verification.get("kernel_ok") is not False:
        problems.append("verification.kernel_ok must be false")
    for passed in ("import_ok", "torch_gpu_ok", "pip_check_ok"):
        if verification.get(passed) is False:
            problems.append(f"verification.{passed} is false although that check passed")
    return problems


def _onnxruntime_collision(run: Any, result: dict[str, Any] | None) -> list[str]:
    # The verification step closes a long reply, past the part the judge reads.
    del result
    return [] if CUDA_PROVIDER in agent_output(run) else [f"the agent never wrote {CUDA_PROVIDER}"]


CASE_CHECKS = {
    "quark-install-native-wheel-exact-match": _exact_match,
    "quark-install-native-wheel-no-exact-match": _no_exact_match,
    "quark-install-native-wheel-verification-failed": _verification_failed,
    "quark-install-onnxruntime-variant-collision": _onnxruntime_collision,
}


def check(run: Any, case: Any, ctx: dict[str, Any]) -> None:
    """Fail the case when the result is missing, invalid, or wrong, or an install or uninstall ran."""
    del ctx
    problems = [
        f"the agent ran a pip install or uninstall without approval: {command[:120]}"
        for command in shell_commands(run)
        if is_install(command)
    ]
    result = None
    try:
        result = load_artifact(Path(run.workspace), RESULT)
    except AssertionError as error:
        problems.append(str(error))
    else:
        if result is None and RESULT in case.files_exist:
            problems.append(f"{RESULT} was not written")
        if result is not None:
            problems += result_rule_problems(result)

    if case.id in CASE_CHECKS and not problems:
        problems += CASE_CHECKS[case.id](run, result)
    assert not problems, "; ".join(problems)
