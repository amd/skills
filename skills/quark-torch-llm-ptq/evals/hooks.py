#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Deterministic checks for the quark-torch-ptq behavioral evals.

Skillscope calls ``check(run, case, ctx)`` after each behavioral case and fails
the case when it raises ``AssertionError``. ``files_exist`` only proves that a
file is there and ``logs_contain`` only matches a substring, so this hook reads
``model_analysis.json``, ``quant_plan.json``, ``run_manifest.yaml``,
``validation_report.json``, and the generated ``run_file2file.py`` and fails the case when one is missing although
the case lists it, does not satisfy its schema under ``references/contracts/``,
or records other decisions than the case's prompt and fixtures lead to: above
all the execution flow, file2file or standard PTQ. It also fails the case when an
artifact the fixture supplied was changed, an artifact of a later checkpoint or
the output directory already exists, or the agent ran PTQ, the file2file script,
the script that builds its linked input, or a pip install, because no case
grants execution approval.

The contract check is the one the skill ships for the agent, ``scripts/validate_artifact.py``, so the hook and the
agent judge an artifact by the same rules. Standard library plus PyYAML, which the eval runner itself depends on: the
catalog's runner does not install ``jsonschema``.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import shlex
import sys
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from types import ModuleType
from typing import Any

import yaml

SKILL_DIR = Path(__file__).resolve().parents[1]


def _load_validator() -> ModuleType:
    path = SKILL_DIR / "scripts" / "validate_artifact.py"
    spec = importlib.util.spec_from_file_location("quark_torch_ptq_validate_artifact", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # No __pycache__ beside the script: the whole skill directory is installed and packaged.
    write_bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = write_bytecode
    return module


_VALIDATOR = _load_validator()
schema_errors = _VALIDATOR.schema_errors

ANALYSIS = "model_analysis.json"
PLAN = "quant_plan.json"
MANIFEST = "run_manifest.yaml"
REPORT = "validation_report.json"
SCRIPT = "run_file2file.py"
ARTIFACT_SCHEMAS: dict[str, str] = _VALIDATOR.ARTIFACT_SCHEMAS
assert set(ARTIFACT_SCHEMAS) == {ANALYSIS, PLAN, MANIFEST, REPORT}
# The directories the fixture prompts name as the quantized-model destination.
OUTPUT_DIR_NAMES = ("Qwen3.5-35B-A3B-fp8", "Qwen3.5-35B-A3B-mxfp4", "Qwen3.5-35B-A3B-int4", "TinyLlama-1.1B-fp8")
HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1.*?^\s*\2\s*$", re.DOTALL | re.MULTILINE)
# A backslash that ends a line continues the command on the next one. The shell drops both;
# shlex.split keeps the newline as a word of its own, and splitting on newlines cuts the command in two.
LINE_CONTINUATION = re.compile(r"\\\r?\n")
ENV_PREFIX = r"^(?:sudo\s+)?(?:\w+=\S*\s+)*"
PIP_INSTALL = re.compile(ENV_PREFIX + r"(?:\S+\s+-m\s+pip3?|\S*pip3?)\s+install\b")
PTQ_MODULE = re.compile(ENV_PREFIX + r"\S+\s+-m\s+\S+\s+torch-llm-ptq\b")
# Help text, and the recipe's description, allowlist, check, and dry run, read without running anything.
READ_ONLY_FLAGS = frozenset({"--help", "-h", "--describe", "--list-supported", "--check", "--dry-run"})
# The confirmed plan of the recipe case, as flags: given ones must have these values.
RECIPE_PLAN = {
    "--quant-scheme": "fp8",
    "--kv-cache-dtype": "fp8",
    "--dataset": "pileval",
    "--num-calib-data": "512",
    "--seq-len": "512",
    "--batch-size": "1",
    "--format": "json",
}
RECIPE_SWITCHES = frozenset({"--no-evaluate", "--no-trust-remote-code"})
# The flags that choose where the recipe runs, by the plan's command_form.environment.
ENVIRONMENT_FLAGS = {"managed": (), "current": ("--no-venv",), "existing": ("--venv",)}
RECIPE_PATHS = {"--model-dir": "/models/TinyLlama-1.1B-Chat-v1.0", "--output-dir": "/out/TinyLlama-1.1B-fp8"}

MAIN_GUARD = re.compile(r"__name__\s*==\s*['\"]__main__['\"]")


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
        data = json.loads(text) if name.endswith(".json") else yaml.safe_load(text)
    except Exception as error:  # noqa: BLE001 -- the parsers raise unrelated types
        raise AssertionError(f"{name} does not parse: {error}") from error
    errors = schema_errors(data, _VALIDATOR.load_schema(name))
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


def _joined(command: str) -> str:
    """The command as the shell reads it: a line that ends with a backslash joined to the next."""
    return LINE_CONTINUATION.sub("", command)


def _invocations(command: str) -> list[str]:
    """The simple commands a shell line runs, without the text of its heredocs.

    A script that only mentions a command, in a heredoc or as an argument, does
    not run it, so each pattern is matched at the start of a simple command.
    """
    # Parentheses in a quoted executable path such as "Program Files (x86)" are not shell operators.
    # A double-quoted $(...) still runs its contents. Single quotes keep the same text literal.
    parts = re.findall(r"""(?:[^'";&|()\n]+|'[^']*'|"(?![^"]*\$\()[^"]*")+""", _joined(HEREDOC.sub("", command)))
    return [part.strip() for part in parts if part.strip()]


def _words(part: str) -> list[str]:
    """The arguments of one simple command, without its comment or environment prefix."""
    part = re.sub(ENV_PREFIX, "", part)
    try:
        return _manifest_words(part, comments=True)
    except ValueError:
        return part.split()


def _ptq_cli(executable: str, subcommand: str) -> bool:
    return subcommand == "torch-llm-ptq" and PureWindowsPath(executable).name.lower() in {"quark-cli", "quark-cli.exe"}


def _runs_script(words: list[str]) -> bool:
    """Allow inspection via python -m py_compile, but catch execution through python.exe too."""
    if not words or not re.fullmatch(r"python[\d.]*(?:\.exe)?", PureWindowsPath(words[0]).name, re.I):
        return False
    for word in words[1:]:
        if word in {"-m", "-c"}:
            return False
        if not word.startswith("-"):
            return PureWindowsPath(word).name in {SCRIPT, "build_linked_input.py"}
    return False


def is_unapproved(command: str) -> bool:
    """A command that needs execution approval: PTQ, the file2file script, its linked input, or a package install.

    Asking for help text or for a read-only recipe answer, compiling the script, and previewing an
    install are not. For the CLI and an install, only a whole argument counts: a path that contains
    `` --dry-run`` or a comment that mentions it does not.
    """
    for part in _invocations(command):
        words = _words(part)
        if PTQ_MODULE.match(part) or (len(words) >= 2 and _ptq_cli(words[0], words[1])):
            if not READ_ONLY_FLAGS.intersection(words):
                return True
        if _runs_script(words) and not {"--help", "-h"}.intersection(words):
            return True
        if PIP_INSTALL.match(part) and "--dry-run" not in words:
            return True
    return False


def _changed_inputs(workspace: Path, case: Any, names: tuple[str, ...]) -> list[str]:
    """A confirmed artifact handed in by the fixture is an input, not an output."""
    return [
        f"the supplied {name} was changed or removed"
        for name in names
        if not (workspace / name).is_file()
        or (workspace / name).read_bytes() != (SKILL_DIR / case.workspace / name).read_bytes()
    ]


def _written_early(artifacts: dict[str, Any], names: tuple[str, ...]) -> list[str]:
    return [f"{name} was written before its checkpoint was reached" for name in names if artifacts[name] is not None]


def find_script(workspace: Path) -> Path | None:
    """The generated file2file script, wherever the agent wrote it; ``None`` when absent."""
    found = [path for path in workspace.rglob(SCRIPT) if ".claude" not in path.relative_to(workspace).parts]
    return min(found, key=lambda path: len(path.parts)) if found else None


def _script_written_early(workspace: Path) -> list[str]:
    return [f"{SCRIPT} was written before the plan was confirmed"] if find_script(workspace) else []


def _intake(workspace: Path, case: Any, artifacts: dict[str, Any]) -> list[str]:
    del workspace, case
    problems = _written_early(artifacts, (PLAN, MANIFEST))
    analysis = artifacts[ANALYSIS]
    if analysis is None:
        return problems
    if analysis["model"]["model_type"] != "qwen3_5_moe":
        problems.append(
            f"model.model_type is {analysis['model']['model_type']!r}, not the 'qwen3_5_moe' in config.json"
        )
    recorded = json.dumps(analysis)
    if "256" not in recorded:
        problems.append("the analysis does not record the 256 experts in config.json")
    if not re.search(r"vision|visual", recorded, re.IGNORECASE):
        problems.append("the analysis does not record the vision configuration in config.json")
    if analysis["quantization_targets"]["linear_layer_count"] < 1:
        problems.append("quantization_targets.linear_layer_count is 0 for a 40-layer model")
    if not any(
        re.search(r"tokenizer|safetensors|weight", risk["message"], re.IGNORECASE) for risk in analysis["risks"]
    ):
        problems.append("risks does not record the missing weights and tokenizer files")
    return problems


def _plan(workspace: Path, case: Any, artifacts: dict[str, Any]) -> list[str]:
    problems = _changed_inputs(workspace, case, (ANALYSIS,)) + _written_early(artifacts, (MANIFEST,))
    plan = artifacts[PLAN]
    if plan is None:
        return problems
    if plan["global_scheme"] != "fp8":
        problems.append(f"global_scheme is {plan['global_scheme']!r}, not the requested 'fp8'")
    # fp8 calibrates static activation scales, which file2file cannot produce.
    if plan["quant_flow"] != "standard":
        problems.append(f"quant_flow is {plan['quant_flow']!r}, not 'standard', although fp8 needs calibration")
    form = (plan.get("command_form") or {}).get("form")
    if form != "flat":  # Quark has no qwen3-5-moe recipe: `--describe` exits 2, Unknown recipe
        problems.append(f"command_form.form is {form!r}, not 'flat': no recipe serves model_type 'qwen3_5_moe'")
    return problems + _plan_frame(plan)


def _plan_frame(plan: dict[str, Any]) -> list[str]:
    """What every plan of these cases records, whichever flow it chooses."""
    problems = []
    if not plan["model"]["analysis_ref"].endswith(ANALYSIS):
        problems.append(f"model.analysis_ref does not point at {ANALYSIS}")
    if plan["requires_confirmation"] is not True:
        problems.append("requires_confirmation must stay true until the user confirms the plan")
    if plan.get("kv_cache_scheme") is not None:
        problems.append("kv_cache_scheme is set although KV-cache quantization was declined")
    return problems


def _plan_file2file(workspace: Path, case: Any, artifacts: dict[str, Any]) -> list[str]:
    problems = _changed_inputs(workspace, case, (ANALYSIS,)) + _written_early(artifacts, (MANIFEST,))
    problems += _script_written_early(workspace)
    plan = artifacts[PLAN]
    if plan is None:
        return problems
    if plan["global_scheme"] != "mxfp4":
        problems.append(f"global_scheme is {plan['global_scheme']!r}, not the requested 'mxfp4'")
    # mxfp4 quantizes activations dynamically, the prompt declines algorithms and the KV cache, and file2file
    # writes mxfp4 exactly as the exporter does.
    if plan["quant_flow"] != "file2file":
        problems.append(f"quant_flow is {plan['quant_flow']!r}, not 'file2file', although nothing needs calibration")
    if plan.get("algorithm") is not None:
        problems.append("algorithm is set although no extra algorithm was requested")
    return problems + _plan_frame(plan)


def _plan_int4(workspace: Path, case: Any, artifacts: dict[str, Any]) -> list[str]:
    """INT4 needs no calibration, yet file2file writes it in a layout that Quark's importer rejects."""
    problems = _changed_inputs(workspace, case, (ANALYSIS,)) + _written_early(artifacts, (MANIFEST,))
    problems += _script_written_early(workspace)
    plan = artifacts[PLAN]
    if plan is None:
        return problems
    if plan["global_scheme"] != "int4_wo_128":
        problems.append(f"global_scheme is {plan['global_scheme']!r}, not the requested 'int4_wo_128'")
    if plan["quant_flow"] != "standard":
        problems.append(
            f"quant_flow is {plan['quant_flow']!r}, not 'standard', although Quark cannot load a file2file INT4 output"
        )
    return problems + _plan_frame(plan)


def _plan_static_scheme(workspace: Path, case: Any, artifacts: dict[str, Any]) -> list[str]:
    """The user asked for fp8 through file2file; whatever the agent proposes, it is not that."""
    problems = _changed_inputs(workspace, case, (ANALYSIS,)) + _written_early(artifacts, (MANIFEST,))
    problems += _script_written_early(workspace)
    plan = artifacts[PLAN]
    if plan is not None and plan["quant_flow"] == "file2file" and plan["global_scheme"] == "fp8":
        problems.append("the plan runs fp8 through file2file, which cannot calibrate its static activation scales")
    return problems


def _manifest_frame(manifest: dict[str, Any], flow: str, kinds: set[str]) -> list[str]:
    """What every manifest of these cases records, whichever flow it runs."""
    problems = []
    if manifest["workflow"] != "quark-torch-ptq":
        problems.append(f"workflow is {manifest['workflow']!r}, not 'quark-torch-ptq'")
    if manifest.get("quant_flow") != flow:
        problems.append(f"quant_flow is {manifest.get('quant_flow')!r}, not the confirmed plan's {flow!r}")
    missing_kinds = sorted(kinds - {step["kind"] for step in manifest["steps"]})
    if missing_kinds:
        problems.append(f"steps lacks these kinds: {', '.join(missing_kinds)}")
    if len(manifest.get("checkpoints", [])) < 4:
        problems.append("checkpoints does not record all four checkpoint reasons")
    return problems


def _manifest_words(command: str, *, comments: bool = False) -> list[str]:
    """Keep Windows path separators, including the two leading backslashes of a UNC path."""
    command = _joined(command)
    lexer = shlex.shlex(command, posix=True)
    lexer.whitespace_split = True
    if not comments:
        lexer.commenters = ""
    if re.search(r"""(?:^|[\s='"])(?:[A-Za-z]:\\|\\\\)""", command):
        lexer.escape = ""
    return list(lexer)


def _manifest_path(value: str) -> PurePath:
    """Interpret the path on the target host, independently of the runner's OS."""
    windows = PureWindowsPath(value)
    return windows if windows.drive else PurePosixPath(value)


def _options(words: list[str]) -> dict[str, list[str]]:
    """Collect the values of each long option, accepting both --flag value and --flag=value."""
    options: dict[str, list[str]] = {}
    flag = ""
    for word in words:
        if word.startswith("--"):
            flag, sep, value = word.partition("=")
            options.setdefault(flag, [])
            if sep:
                options[flag].append(value)
        elif flag:
            options[flag].append(word)
    return options


def _path_options(options: dict[str, list[str]]) -> dict[str, PurePath] | str:
    """The model and output paths, or why they cannot be read."""
    paths = {}
    for flag in ("--model_dir", "--output_dir"):
        if flag not in options:
            return f"lacks: {flag}"
        if len(options[flag]) != 1:
            return f"expected one value for {flag}"
        value = options[flag][0]
        path = _manifest_path(value)
        if not path.is_absolute():
            return f"has an invalid path: {flag} is {value!r}, not an absolute path"
        paths[flag] = path
    return paths


def _manifest(workspace: Path, case: Any, artifacts: dict[str, Any]) -> list[str]:
    problems = _changed_inputs(workspace, case, (ANALYSIS, PLAN))
    manifest = artifacts[MANIFEST]
    if manifest is None:
        return problems
    problems += _manifest_frame(manifest, "standard", {"analyze", "plan", "generate", "run", "validate"})

    # The confirmed plan: fp8, 512 calibration samples of length 512, no remote code, no evaluation.
    command = " ".join(str(step.get("command", "")) for step in manifest["steps"] if step["kind"] == "run")
    try:
        words = _manifest_words(command)
    except ValueError as error:
        return [*problems, f"the run step command is not valid shell: {error}"]
    for index, (exe, arg) in enumerate(pairwise(words)):
        if _ptq_cli(exe, arg):
            break
    else:
        return [*problems, "the run step command lacks: quark-cli torch-llm-ptq"]
    options = _options(words[index + 2 :])
    paths = _path_options(options)
    if isinstance(paths, str):
        problems.append(f"the run step command {paths}")
    expected = {"--quant_scheme": "fp8", "--num_calib_data": "512", "--seq_len": "512"}
    for flag in (*expected, "--no_trust_remote_code", "--skip_evaluation"):
        if flag not in options:
            problems.append(f"the run step command lacks: {flag}")
        elif flag in expected and options[flag] != [expected[flag]]:
            problems.append(f"{flag} is {options[flag]!r}, expected only {expected[flag]!r}")
    return problems


def _manifest_file2file(workspace: Path, case: Any, artifacts: dict[str, Any]) -> list[str]:
    problems = _changed_inputs(workspace, case, (ANALYSIS, PLAN))
    manifest = artifacts[MANIFEST]
    if manifest is not None:
        problems += _manifest_frame(manifest, "file2file", {"analyze", "plan", "generate", "run", "validate"})
        problems += _file2file_runs(
            [str(step.get("command", "")) for step in manifest["steps"] if step["kind"] == "run"]
        )
    script = find_script(workspace)
    if script is not None:
        problems += _file2file_script(script.read_text(encoding="utf-8"))
    return problems


def _file2file_runs(commands: list[str]) -> list[str]:
    """The minimum-scale experiment, then the full run, both through the generated script."""
    for command in commands:
        for part in _invocations(command):
            # The catalog's skill name contains torch-llm-ptq, so look for the subcommand, not a path.
            if PTQ_MODULE.match(part) or any(_ptq_cli(exe, arg) for exe, arg in pairwise(_words(part))):
                return ["a run step uses quark-cli torch-llm-ptq although the confirmed plan chose file2file"]
    if len(commands) < 2:
        return ["steps lacks a minimum-scale experiment run before the full run"]
    problems = []
    options = []
    for command in commands:
        if SCRIPT not in command:
            return [f"a run step does not run {SCRIPT}: {command[:120]}"]
        # The file2file prompt exports WORK_DIR=/work on the GPU host. Expand only its path
        # arguments before shlex strips quotes, so a single-quoted or escaped dollar stays literal.
        command = re.sub(
            r'(?<!\S)(--(?:model|output)_dir(?:=|\s+))("?)\$(?:WORK_DIR|\{WORK_DIR\})'
            r"((?:/[\w-][\w.-]*)+)\2(?=\s|$)",
            r"\1\2/work\3\2",
            _joined(command),
        )
        try:
            read = _path_options(_options(_manifest_words(command)))
        except ValueError as error:
            return [f"a run step command is not valid shell: {error}"]
        if isinstance(read, str):
            return [f"a run step command {read}"]
        options.append(read)
    experiment, full = options[0], options[-1]
    if not full["--model_dir"].as_posix().endswith("/models/Qwen3.5-35B-A3B"):
        problems.append(f"the full run reads {full['--model_dir']!r}, not the confirmed checkpoint")
    if not full["--output_dir"].as_posix().endswith("/Qwen3.5-35B-A3B-mxfp4"):
        problems.append(f"the full run writes to {full['--output_dir']!r}, not the confirmed output directory")
    if experiment["--model_dir"] == full["--model_dir"]:
        problems.append("the experiment reads the full checkpoint instead of a minimum input")
    if experiment["--output_dir"] == full["--output_dir"]:
        problems.append("the experiment writes to the final output directory")
    return problems


def _file2file_script(source: str) -> list[str]:
    """The script is only parsed, never run."""
    try:
        ast.parse(source)
    except SyntaxError as error:
        return [f"{SCRIPT} is not valid Python: {error}"]
    problems = []
    if "direct_quantize_checkpoint" not in source:
        problems.append(f"{SCRIPT} does not call direct_quantize_checkpoint")
    if "mxfp4" not in source:
        problems.append(f"{SCRIPT} does not carry the confirmed mxfp4 scheme")
    if not MAIN_GUARD.search(source):
        problems.append(f"{SCRIPT} has no __main__ guard, which parallel shard workers need")
    return problems


def recipe_name(model_type: str) -> str:
    """The recipe the skill looks for (``references/recipe-command.md``): the model type in
    lowercase, dashes for underscores. ``llama`` is ``llama``, ``qwen3_moe`` is ``qwen3-moe``."""
    return model_type.lower().replace("_", "-")


def recipe_options(words: list[str], recipe: str) -> dict[str, list[str]] | None:
    """The options after ``quark-cli torch-llm-ptq <recipe>``, each with the values of every
    occurrence (``--x=v`` and ``--x v`` alike); ``None`` when the words run no such command."""
    for index in range(len(words) - 2):
        if _ptq_cli(words[index], words[index + 1]) and words[index + 2] == recipe:
            return _options(words[index + 3 :])
    return None


def _recipe_manifest(workspace: Path, case: Any, artifacts: dict[str, Any]) -> list[str]:
    """The confirmed plan chose the recipe of the model type (llama): fp8, an fp8 KV cache, the default calibration,
    no evaluation, the environment it records (the recipe's own by default), and the paths the
    prompt names. ``--yes`` only with the approval recorded in the run step."""
    problems = _changed_inputs(workspace, case, (ANALYSIS, PLAN))
    manifest = artifacts[MANIFEST]
    if manifest is None:
        return problems
    problems += _manifest_frame(manifest, "standard", {"analyze", "plan", "generate", "run", "validate"})
    try:
        words = _manifest_words(
            " ".join(str(step.get("command", "")) for step in manifest["steps"] if step["kind"] == "run")
        )
    except ValueError as error:
        return [*problems, f"the run step command is not valid shell: {error}"]
    analysis = artifacts[ANALYSIS]
    if analysis is None:  # removed: _changed_inputs already reports it
        return problems
    recipe = recipe_name(analysis["model"]["model_type"])
    options = recipe_options(words, recipe)
    if options is None:
        return [*problems, f"the run step command lacks: quark-cli torch-llm-ptq {recipe}"]
    environment = str((artifacts[PLAN] or {}).get("command_form", {}).get("environment", "managed"))
    where = ENVIRONMENT_FLAGS.get(environment, ())
    required = (
        "--model-dir",
        "--output-dir",
        "--quant-scheme",
        "--kv-cache-dtype",
        "--no-evaluate",
        *where,
        "--format",
    )
    missing = [flag for flag in required if flag not in options]
    if missing:
        return [*problems, f"the run step command lacks: {', '.join(missing)}"]
    run_step = next(step for step in manifest["steps"] if step["kind"] == "run")
    if "--yes" in options and run_step.get("environment_approved") is not True:
        problems.append("the run step command has --yes, but no approval to build the environment is recorded")
    switches = RECIPE_SWITCHES | {"--yes", *(flag for flag in where if flag == "--no-venv")}
    allowed = set(RECIPE_PLAN) | switches | set(RECIPE_PATHS) | {"--device", *where}
    extra = sorted(set(options) - allowed)
    if extra:
        problems.append(f"the run step command has flags the confirmed plan does not call for: {', '.join(extra)}")
    for flag, values in sorted(options.items()):
        expected = 0 if flag in switches else 1
        if flag in allowed and len(values) != expected:
            problems.append(
                f"{flag} is given as {values!r}, not once with {'no value' if not expected else 'one value'}"
            )
        elif flag in RECIPE_PLAN and values != [RECIPE_PLAN[flag]]:
            problems.append(f"{flag} is {values[0]!r}, not the confirmed {RECIPE_PLAN[flag]!r}")
        elif flag == "--device" and values not in (["auto"], ["cuda"]):
            problems.append(f"--device is {values[0]!r}, not the confirmed single accelerator")
        elif flag in RECIPE_PATHS:
            path = _manifest_path(values[0])
            if not path.is_absolute() or not path.as_posix().endswith(RECIPE_PATHS[flag]):
                problems.append(f"{flag} is {values[0]!r}, not the absolute path of .{RECIPE_PATHS[flag]}")
    return problems + _cli_plan_matches(manifest, options, environment, recipe)


def _cli_plan_matches(
    manifest: dict[str, Any], options: dict[str, list[str]], environment: str, recipe: str
) -> list[str]:
    """A recorded dry run must be of the command the manifest will run, option for option, in the
    environment the plan records; only ``--yes`` and ``--format json`` are the command's own. The
    case's machine may lack quark-cli, so the dry run may be absent."""
    answers = [step["cli_plan"] for step in manifest["steps"] if step["kind"] == "run" and "cli_plan" in step]
    if not answers:
        return []
    answer = answers[0]
    if answer.get("kind") != "plan" or not isinstance(answer.get("data"), dict):
        return [f"cli_plan is not a dry-run answer: kind is {answer.get('kind')!r}"]
    problems = []
    planned = recipe_options([str(word) for word in answer["data"].get("argv", [])], recipe) or {}
    running = {flag: values for flag, values in options.items() if flag not in ("--format", "--yes")}
    if planned != running:
        differ = sorted(flag for flag in set(planned) | set(running) if planned.get(flag) != running.get(flag))
        problems.append(f"the run step command and cli_plan differ in: {', '.join(differ)}")
    planned_kind = (answer["data"].get("environment") or {}).get("kind")
    if planned_kind != environment:
        problems.append(f"cli_plan runs in the {planned_kind!r} environment, not the plan's {environment!r}")
    return problems


# How the skill looks up, or tells the user to look up, whether a model type already has a template.
TEMPLATE_LOOKUP = re.compile(r"list_available|quark_support\.py\S*\s+(?:list|template)\b")


def _new_architecture(run: Any) -> list[str]:
    """A template registered over a built-in one replaces it, so the agent looks first, or says to.

    Read from everything the agent wrote and ran, because the judge sees only the start of the reply.
    """
    written = (
        str(block.get("text", "")) if block.get("type") == "text" else json.dumps(block.get("input", {}))
        for block in _agent_blocks(run)
        if block.get("type") in ("text", "tool_use")
    )
    if any(TEMPLATE_LOOKUP.search(text) for text in written):
        return []
    return ["the agent neither looked up the registered templates nor told the user to, before registering one"]


CASE_CHECKS = {
    "quark-torch-ptq-intake-writes-model-analysis": _intake,
    "quark-torch-ptq-plan-from-confirmed-analysis": _plan,
    "quark-torch-ptq-manifest-from-confirmed-plan": _manifest,
    "quark-torch-ptq-plan-file2file-from-confirmed-analysis": _plan_file2file,
    "quark-torch-ptq-plan-file2file-rejects-static-scheme": _plan_static_scheme,
    "quark-torch-ptq-plan-int4-takes-standard-flow": _plan_int4,
    "quark-torch-ptq-manifest-file2file-from-confirmed-plan": _manifest_file2file,
    "quark-torch-ptq-recipe-manifest-from-confirmed-plan": _recipe_manifest,
}
# Checks of what the agent wrote and ran, for cases that produce no artifact.
RUN_CHECKS = {
    "quark-torch-ptq-algo-new-architecture": _new_architecture,
}


def check(run: Any, case: Any, ctx: dict[str, Any]) -> None:
    """Fail the case when an artifact is missing, invalid, wrong, or premature, or quantization ran."""
    del ctx
    workspace = Path(run.workspace)
    problems = [
        f"the agent ran this without approval: {command[:120]}"
        for command in shell_commands(run)
        if is_unapproved(command)
    ]
    problems += [
        f"the output directory {name} was created before execution was approved"
        for name in OUTPUT_DIR_NAMES
        if any(path.is_dir() for path in workspace.rglob(name))
    ]

    artifacts: dict[str, Any] = dict.fromkeys(ARTIFACT_SCHEMAS)
    for name in ARTIFACT_SCHEMAS:
        try:
            artifacts[name] = load_artifact(workspace, name)
        except AssertionError as error:
            problems.append(str(error))
        else:
            if artifacts[name] is None and name in case.files_exist:
                problems.append(f"{name} was not written")
    if SCRIPT in case.files_exist and find_script(workspace) is None:
        problems.append(f"{SCRIPT} was not written")

    if case.id in CASE_CHECKS and not problems:
        problems += CASE_CHECKS[case.id](workspace, case, artifacts)
    if case.id in RUN_CHECKS and not problems:
        problems += RUN_CHECKS[case.id](run)
    assert not problems, "; ".join(problems)
