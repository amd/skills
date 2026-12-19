# Recipe command: `quark-cli torch-llm-ptq <recipe>`

Use this reference when the installed Quark has a recipe of
`quark-cli torch-llm-ptq` for the model's type: `llama` for a Llama model, and
more as models move from the flat command to recipes. The recipe answers in JSON and exit codes,
so every check below reads one JSON object and an exit status instead of help
text or logs, and the workflow's artifacts keep those answers as printed: the
plan holds the support check, and the manifest holds the dry run and the result.

## Provenance

Maintainer source paths in the Quark repository:

- `quark/experimental/cli/subcommands/torch_llm_ptq/<recipe>/recipe.py`, for
  example `llama/recipe.py`
- `quark/experimental/cli/subcommands/torch_llm_ptq/template.py`, which names a
  recipe after the model type it quantizes
- `quark/experimental/cli/subcommands/torch_llm_ptq/params.py`
- `quark/experimental/cli/core/recipe_command.py`
- `quark/experimental/cli/core/errors.py`
- `test/test_for_cli/recipes/test_torch_llm_ptq_skill_contract.py`, which walks
  the steps below against the CLI

These are provenance, not runtime paths. The installed `quark-cli` defines what
the recipe accepts.

## When to use the recipe

A model has one path. Find its recipe from the confirmed analysis:

1. `<recipe>` is the analysis `model_type` in lowercase, with every `_` written
   as `-`: `llama` gives `llama`, `qwen3_moe` gives `qwen3-moe`. A recipe
   quantizes only checkpoints of that model type and refuses every other one
   with exit code 3.
2. Ask the installed Quark whether it has that recipe:
   `quark-cli torch-llm-ptq <recipe> --describe --format json`.
   - Exit 0 with `"kind": "describe"`: use the recipe.
   - Exit 2 with `"kind": "error"`: this Quark has no recipe for the model type
     (`Unknown recipe`, the message lists the recipes it has), or no recipes at
     all. Use the flat command in `SKILL.md`; it quantizes that model type.
   When the command runs on another host and `quark-cli` cannot run here, the
   user's statement that the execution host's Quark has the recipe stands in
   for this check; Step 4 then confirms it with a dry run there before
   anything runs. Without that statement, use the flat command.

Record the outcome and its evidence in the plan, recipe or flat.

When the recipe exists, the flat command may refuse the checkpoint (exit 3,
naming the recipe), so the plan must fit the recipe. A recipe offers what its
`--describe` lists and nothing else: its schemes, algorithms (several run in
the order given, `--algo rotation gptq`) and KV-cache schemes, and an
evaluation that is WikiText-2 perplexity only. The supported combinations
(`--list-supported`) are what was validated; a value `--describe` lists may not
appear in any of them. If the user asks for
something the recipe does not offer, say at Checkpoint 2 that this Quark has no
path for it on this model type and offer the closest plan the recipe supports
(`--check` lists near matches).

`--layer-quant-scheme`, `--multi-device` and `--template-file` carry the flat
command's per-layer schemes, multi-device placement and custom templates. The
allowlist does not cover their effect, so say so at Checkpoint 2 when the plan
uses them. `--multi-device`
runs without an algorithm (exit 3 with `--algo`). `--template-file` takes a
template JSON of the model's own type and applies to that run only.

`--describe`, `--list-supported` and `--check` are read-only: they install,
download, and write nothing. `--dry-run` installs and runs nothing, but it reads
the model's `config.json` to check the model type, so for a Hugging Face
repository ID it downloads that file into the Hugging Face cache. When the user
has not allowed downloads, dry-run only a local checkpoint, or leave the dry run
to Step 4 on the execution host.

## Flag mapping

| Flat command | Recipe |
|---|---|
| `--model_dir` | `--model-dir` |
| `--output_dir` | `--output-dir` |
| `--device` | `--device` |
| `--quant_scheme` | `--quant-scheme` |
| `--kv_cache_dtype` | `--kv-cache-dtype` |
| `--quant_algo a,b` | `--algo a b` (same order) |
| `--layer_quant_scheme PATTERN SCHEME` (each) | `--layer-quant-scheme PATTERN=SCHEME` (each) |
| `--multi_device` | `--multi-device` |
| `--exclude_layers` | `--exclude-layers` (with no pattern: every layer is quantized) |
| `--template_file` | `--template-file` |
| `--dataset` | `--dataset` |
| `--num_calib_data` | `--num-calib-data` |
| `--seq_len` | `--seq-len` |
| `--batch_size` | `--batch-size` |
| `--skip_evaluation` | `--no-evaluate` |
| `--no_trust_remote_code` | `--no-trust-remote-code` (the default) |

The recipe does not run remote model code unless `--trust-remote-code` is
given; pass it only when the user explicitly accepts that. Omitting
`--exclude-layers` keeps the template's exclusions, as with the flat command.

## Step 2: plan within what the recipe supports

1. `quark-cli torch-llm-ptq <recipe> --describe --format json`: `data.params_schema`
   is the JSON Schema of every parameter, with its `enum` choices and defaults.
   Offer only values it lists.
2. `quark-cli torch-llm-ptq <recipe> --list-supported --format json`: `data` lists
   the supported `quant_scheme`, `algo`, and `kv_cache_dtype` combinations.
3. Check the drafted combination before Checkpoint 2:

   ```bash
   quark-cli torch-llm-ptq <recipe> --quant-scheme "<SCHEME>" [--algo "<ALGO>"] \
     [--kv-cache-dtype fp8] --check --format json
   ```

   Exit 0 means supported. Exit 3 means it is not; `data.near_matches` holds
   the closest supported combinations. Show them at Checkpoint 2 and let the
   user choose; never substitute one silently.
4. Record the choice in `quant_plan.json`:

   ```json
   "command_form": {
     "form": "recipe",
     "recipe": "torch-llm-ptq <recipe>",
     "reason": "<why the recipe applies>",
     "environment": "managed",
     "check": {"schema_version": 1, "kind": "check", "data": {"ok": true, "...": "..."}}
   }
   ```

   `check` is the `--check` answer exactly as printed, for the combination the
   plan holds; check again when the user changes it. Write `null` when
   `quark-cli` cannot run on the planning machine. For the flat command, write
   `"form": "flat"` and the reason, without `recipe`, `environment` or `check`.

   `environment` is where the recipe runs. It is `managed`, the recipe's own
   pinned environment, unless the user asks otherwise:

   - `current`: the user asked to run in their own Python environment as it is
     (developer mode); the command gets `--no-venv`. That environment must
     already have `amd-quark`, PyTorch and `datasets`; nothing is installed.
   - `existing`: the user named a virtual environment they prepared; record its
     path as `venv` and the command gets `--venv PATH`. Nothing is installed
     there.

   Never choose `current` or `existing` on your own, not even to avoid the
   download.

## Step 3: dry run, then the command to approve

By default the recipe runs in its own pinned environment. Its first run builds
a virtual environment under the `quark-cli` cache from the recipe family's lock
file, with PyTorch for the detected accelerator and the released `amd-quark`
this `quark-cli` belongs to; later runs reuse it. Building it downloads several
gigabytes and changes the machine, so it needs the user's approval at
Checkpoint 3. Without `--yes`, a run that would build it exits 4 and installs
nothing.

Preview the exact request:

```bash
quark-cli torch-llm-ptq <recipe> \
  --model-dir "<MODEL_OR_ABSOLUTE_LOCAL_PATH>" \
  --output-dir "<ABSOLUTE_OUTPUT_PATH>" \
  --quant-scheme "<SCHEME>" \
  --dry-run --format json
```

Add the plan's other confirmed flags from the mapping table, and `--no-venv` or
`--venv PATH` only when the plan's `command_form.environment` is `current` or
`existing`. In the answer, `data.argv` is the command the CLI will run and
`data.environment` says where:

- `"kind": "managed"`, the default, with `venv_dir`, `extras`, `accelerator`,
  `reuse` (the environment is already built) and `needs_confirmation` (this
  run would build it, and needs `--yes`);
- `"kind": "current"` with `--no-venv`;
- `"kind": "existing"` with `--venv PATH`.

Exit 3 here means the checkpoint is not of the recipe's model type, and exit 2 an invalid
value: return to Checkpoint 2. Exit 1 with an `EnvironmentBuildError` means the
recipe's own environment cannot be built from this installation: it takes
`amd-quark` from an index, so a Quark checkout or local build cannot go in it,
and a nightly needs `UV_INDEX`; its message says why. Report it and ask whether
to run in the current environment instead; if the user agrees, record
`"environment": "current"` in the plan and add `--no-venv`.

In the run step of `run_manifest.yaml`:

- `command` is `data.argv` followed by `--format json`, without `--yes`;
- `cli_plan` is the dry-run answer exactly as printed.

When `quark-cli` cannot run on the planning machine, write the same command by
hand from the mapping table, with `--format json` and the environment flag the
plan calls for, and leave out `cli_plan`.

At Checkpoint 3, show with the command where it runs. For the managed
environment, say whether its first run builds the environment (several
gigabytes, at `venv_dir`) or reuses it; without a `cli_plan`, say that the first
run on the execution host may build it. Approving the command then also
approves building the environment: only after that approval add `--yes` to the
run step's `command` and record `environment_approved: true` in the run step.
Never add `--yes` otherwise.

## Step 4: run, follow, and record

After approval, if the run step has no `cli_plan`, run the dry run first: the
approved command with `--dry-run` added. Stop and return to Checkpoint 3 if it
fails, if its `data.params` or `data.environment.kind` are not what the
confirmed plan holds, or if `data.environment.needs_confirmation` is true and
the user did not approve building the environment; otherwise record it as
`cli_plan`. Its `data.argv` lists the same request in the CLI's own order and
without `--yes` or `--format json`, so compare values, not the text of the
command. Then run the approved command
with its stdout sent to a file, for example `quark_cli_result.json` next to the
manifest. Start it in the background when you can, so you can follow it;
otherwise read the events after it ends.

Follow progress from the run's events, not from its logs. The run directory
appears when the run starts, as the newest `<recipe>-*` directory under
`<output_dir>/.quark-cli/`. Each line of its `events.jsonl` is one JSON event
with `kind` and `time`:

- `progress`, with a `message` such as `loading model`, `calibrating`,
  `no calibration data needed`, `exporting`, or `evaluating`, plus details such
  as `dataset` and `samples`;
- `artifact`, with `name` and `path`;
- `metric`, with `name` and `value`.

Report each new `progress` message to the user. Logs go to stderr; read them
only to diagnose a failure.

When the command exits, its stdout holds a single JSON object. On success it is
`"kind": "result"` with `data.status` `succeeded`. A failure is either
`"kind": "error"` with an `error` object, when the CLI refused the request, or
`"kind": "result"` with `data.status` `failed` and a `data.error` object, when
the recipe failed while running. Both error objects carry `type`, `exit_code`,
and `message`.

| Exit code | Meaning | What to do |
|---|---|---|
| 0 | Succeeded | Verify the output directory |
| 2 | Invalid value | Return to Checkpoint 2 |
| 3 | Unsupported combination or model type | Return to Checkpoint 2 |
| 4 | `ConfirmationRequired`: the recipe's environment needs installing | Return to Checkpoint 3; never add `--yes` on your own |
| 5 | The recipe failed | Read the traceback at `error.log`, then use `troubleshooting.md` |
| 130 | Interrupted | Report it; do not restart on your own |
| 1 | Any other failure | Report `error.message` |

A result also holds `data.artifacts.model` (the output directory),
`data.metrics.perplexity` when evaluation ran, and `data.run_dir`. The run
directory keeps `plan.json`, the plan the run executed, and `result.json`, the
same result. Confirm that `plan.json` is `cli_plan.data`, field for field:
parameters, environment and argv. Report any difference as an unapproved change.

Record in the run step, without changing `command` or `cli_plan`:

- `cli_result`: the answer exactly as printed, a result or an error;
- `run_dir`: `data.run_dir`, when the answer is a result.

The run directory stays inside the output directory, under `.quark-cli/`, with
a lock file beside it. These run records are not part of the model, and
`plan.json` holds local paths: name the directory with the result, and say that
it should be left out when the model is published or copied. Remove it only
when the user asks.

Exit 0 alone is not success: inspect the output directory as `SKILL.md`
Step 4 requires.
