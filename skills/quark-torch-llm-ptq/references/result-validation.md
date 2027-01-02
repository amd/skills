# Result validation

Use this reference in Step 4 to validate the output of either flow, and on its
own when the request is only to validate a quantized checkpoint that already
exists. Four lightweight checks compare the quantized checkpoint with its
source. They read safetensors headers and small metadata files; only the
byte-identity check reads tensor payloads, and only for the tensors the
exclude rules match, up to a sampling cap.

Validation is read-only. It never quantizes, re-exports, repairs, or modifies a
checkpoint, and it never modifies Quark package/source files.

These checks compare an output with its source. None of them loads the model,
so they do not show that a runtime can run it. For file2file, the scheme check
in [`quant-plan.md`](quant-plan.md) covers how the scheme is written, before
the run. When the user relies on a particular runtime, name a load test there
as a next action of the report.

## Provenance

Maintainer source paths in the Quark repository:

- `examples/torch/language_modeling/llm_ptq/quantize_quark.py`
- `quark/torch/export/api.py`
- `quark/torch/quantization/file2file_quantization.py`

These are provenance, not runtime paths.

## Scripts

Both scripts ship with this skill, in its own `scripts/` directory:
[`run_validation.py`](../scripts/run_validation.py) is the command line and
[`quant_validation.py`](../scripts/quant_validation.py) holds the checks. They
use only the Python standard library, so they need no GPU, no `amd-quark`, and
no `safetensors` package. Set `SKILL_DIR` to the directory containing
`SKILL.md`:

```bash
SKILL_DIR=<absolute path to this skill directory>
python3 "$SKILL_DIR/scripts/run_validation.py" self-test
```

Run the self-test first. It exits `0` and prints
`exported symbols self-test (__all__): ok` when the scripts are intact; do not
run a check after a failed self-test. Its stderr shows `FAIL` lines for the
failures it provokes on purpose, so judge it by the exit status.
`run_validation.py` resolves its own imports, so it runs from any working
directory.

`run_validation.py` writes JSON to **stdout**; diagnostics go to **stderr**.
Never treat stderr as structured output. `md5` logs one line per tensor there:
send its stderr to a file.

## Inputs

| Field | Source | Needed by |
|---|---|---|
| `quantized_model_dir` | The confirmed output directory, or the user | All four checks |
| `source_model_dir` | The model source of the run, or the user | Checks 1, 2, and 3 |
| exclude rules | `quantization_config.exclude` in the output `config.json`, else `exclude_layers` of the plan, else the user | Check 2 |

None of the workflow artifacts is required for a request that only validates:
ask for the two directories and the exclude rules when they are not given.
Never invent exclude rules.

For a Hub source, the snapshot the run downloaded is the source directory.
`huggingface_hub.snapshot_download("<REPO_ID>", local_files_only=True)` returns
its path from the local cache without using the network, and raises when the
repository is not cached. Do not download a model only to validate against it;
without a local snapshot, `source_model_dir` is unavailable.

The exclude rules for check 2 are a glob list, matched against the full tensor
name and against its module name. A Quark output lists every excluded module by
name in its `config.json`, often more than a thousand, and `md5` reads them from
there: pass that file as `--quant-config`. For other rules pass a JSON object,
as a string or as a file, with `exclude` and optionally `max_samples`, the
spot-check cap that defaults to `200`, and `seed`.

## The four checks

Run them cheapest first, in the order **4, 1, 3, 2**, so that a header-only
finding shows up before any payload is read:

| Check | Subcommand | What it establishes |
|---|---|---|
| 4 | `fuzzy` | Tensor-name patterns of the output and the dtype counts under each, from headers only |
| 1 | `auxiliary` | The non-weight files of the source, such as tokenizer files, are present and unchanged in the output |
| 3 | `config` | `config.json` is equal on both sides once `quantization_config` is removed |
| 2 | `md5` | Tensors matched by the exclude rules are byte-for-byte identical on both sides |

```bash
# 4. Header patterns and dtype counts
python3 "$SKILL_DIR/scripts/run_validation.py" fuzzy \
  --model-path "<QUANTIZED_MODEL_DIR>"

# 1. Auxiliary files
python3 "$SKILL_DIR/scripts/run_validation.py" auxiliary \
  --source-model-dir "<SOURCE_MODEL_DIR>" --quantized-model-dir "<QUANTIZED_MODEL_DIR>" \
  --ignore '*[Rr][Ee][Aa][Dd][Mm][Ee]*.[Mm][Dd]'

# 3. config.json outside the quantization settings
python3 "$SKILL_DIR/scripts/run_validation.py" config \
  --original-config "<SOURCE_MODEL_DIR>/config.json" \
  --quantized-config "<QUANTIZED_MODEL_DIR>/config.json"

# 2. Byte identity of the excluded tensors
python3 "$SKILL_DIR/scripts/run_validation.py" md5 \
  --source-model-dir "<SOURCE_MODEL_DIR>" --output-model-dir "<QUANTIZED_MODEL_DIR>" \
  --quant-config "<QUANTIZED_MODEL_DIR>/config.json"
```

For rules the user names, give `md5` a JSON object instead, such as
`--quant-config '{"exclude":["lm_head"],"max_samples":50}'`, or a path to one.
`--max-samples <N>` changes the cap with either form.

## Through `quark-cli` (optional)

The skill also ships the four checks as one `quark-cli` command, in its `cli/validate/` directory.
Use it when `quark-cli skill quark-torch-ptq-validate --describe --format json` exits `0`; an
`amd-quark` without that command exits `2`, and the scripts above still work. It runs the same
scripts with the same rules: without `--exclude`, `md5` takes the exclude rules from
`quantization_config.exclude` in the quantized `config.json`, and a check without its inputs is
skipped.

By default the command runs in its own pinned environment: a virtual environment under the
`quark-cli` cache that holds `amd-quark` and its requirements, without PyTorch. The first run builds
it, which downloads several hundred MB and takes under a minute; later runs reuse it. Building it
changes the machine, so it needs the user's approval. Preview the request first:

```bash
quark-cli skill quark-torch-ptq-validate \
  --quantized-model-dir "<QUANTIZED_MODEL_DIR>" --source-model-dir "<SOURCE_MODEL_DIR>" \
  --dry-run --format json
```

`data.environment.needs_confirmation` is `true` when the run would build the environment. Then
show the user the command and say that it builds the environment, and add `--yes` only after they
approve. Without `--yes`, a run that would build it exits `4` and installs nothing.

- Add `--no-venv` only when the user asks to run in their current Python environment: nothing is
  installed, and that environment must have `amd-quark`. Never choose it on your own, not even to
  avoid the download.
- Exit `1` with an `EnvironmentBuildError` means the pinned environment cannot be built from this
  installation: it takes `amd-quark` from a package index, so a Quark checkout or a local build
  cannot go in it, and a nightly needs `UV_INDEX`. Report the message and ask whether to run with
  `--no-venv` instead, or use the scripts above.
- `--step all` (the default) runs the four checks cheapest first; `--step fuzzy`, `auxiliary`,
  `config`, `md5`, or `self-test` runs one. `--exclude`, `--max-samples`, `--seed`, and `--ignore`
  take the values the script commands take.
- Stdout holds one JSON object. In `data.artifacts`, each check that ran maps to its report in the
  run directory, the same JSON the matching script command prints. `data.metrics` holds
  `<check>_ok` (`1.0` or `0.0`) and `fuzzy_patterns`. A skipped check appears as a `skipped` event,
  with its reason, in `<data.run_dir>/events.jsonl`: report it as skipped.
- Exit `0` means the checks ran, not that they passed: read each `<check>_ok`. Exit `2` means a
  required input is missing (the message names it), and exit `5` that a check crashed.

## Reading the results

Each of `auxiliary`, `config`, and `md5` returns an object with `ok`, `errors`,
and its mismatches; `fuzzy` returns the list of patterns. Surface every
`ok: false` with its `errors` and mismatches, and name the affected files or
tensors.

- `fuzzy` collapses pure numeric path segments to `*`, so `layers.12` becomes
  `layers.*` while digits inside a name, as in `norm1` or `w2`, stay. A pattern
  that carries more than one dtype shows mixed precision or a partly
  unquantized result: correct only when the plan asked for it.
- Dtypes are hints, not pass or fail rules: FP8 weights appear as `F8_E4M3`,
  MXFP4 weights are packed into `U8`, and INT4 or UINT4 weights are written as
  `I32`.
- `auxiliary` ignores README Markdown files here, because neither flow copies
  them. It hashes files up to 256 MiB and compares only the size of larger
  ones, which it lists in `hash_skipped_files`. Weights, `config.json`,
  `generation_config.json`, and the safetensors index are outside this check.
  It walks subdirectories too, except tool directories such as `.git`,
  `.cache`, and the `.quark-cli` run records of a recipe, so a subdirectory
  that a linked full input left out shows as missing files.
- `md5` compares payload bytes, not names, shapes, or dtypes. With more
  candidates than `max_samples` it checks a random sample and says so in
  `sampled`; raise `--max-samples` to the candidate count to compare every
  one. Only tensors that the exclude rules match are candidates: tensors that
  are neither excluded nor quantized, such as norms, biases, and embeddings,
  are outside this check unless a rule names them.
- A difference is evidence for the user, not always a defect. Say what
  differs, and say when the plan explains it:
  - the standard flow saves the tokenizer again with the installed
    Transformers, so `auxiliary` may report tokenizer files as mismatched and
    a new file such as `chat_template.jinja` as extra: newer versions keep the
    chat template there instead of in `tokenizer_config.json`;
  - the standard flow saves `config.json` again as well, so `config` may
    report another `transformers_version`, keys that this version renames,
    such as `torch_dtype` to `dtype`, defaults it adds, and values it rewrites,
    such as the `model_type` of a sub-config. A renamed key with the same value
    is serialization, not a change to the model; show a rewritten value with
    both sides;
  - for a source that is already quantized, file2file recovers the excluded
    weights to floating point unless the run kept them in their source format,
    so `md5` reports them as changed.

A check that cannot run is reported as **skipped**, never as passed and never
dropped:

| Situation | Result |
|---|---|
| The self-test exits non-zero | Report the script integrity failure; run no check |
| `source_model_dir` is unavailable | Checks 1, 2, and 3 are skipped; run check 4 on the output alone |
| No safetensors files in the output | Checks 2 and 4 are skipped |
| No exclude rules | Check 2 is skipped |

## Report

Write both files into the user's working directory:

- `validation_report.md`, from the template below, with one entry per check;
- `validation_report.json`, validated against
  [`contracts/validation_report.schema.json`](contracts/validation_report.schema.json):
  `status` (`success`, `partial`, or `failed`), a one-line `summary`, an
  `evidence` array naming each check and its result, and a `next_actions` array.
  `status` is `failed` when a check failed for a reason the plan does not
  explain, otherwise `partial` when a check was skipped. A difference the plan
  explains goes into `evidence` with its explanation and does not fail the
  report.

```text
## Validation Report

**Check 4 — tensor patterns**: ok / FAIL / skipped
  - patterns: <count>, mixed-dtype patterns: <count>
  - Notable: <pattern> → <dtype_counts>

**Check 1 — auxiliary files**: ok / FAIL / skipped
  - missing: <count>, mismatched: <count>, extra: <count>

**Check 3 — config.json**: ok / FAIL / skipped
  - mismatches: <count>
  - <key>: <source_value> / <quantized_value>

**Check 2 — excluded tensors**: ok / FAIL / skipped
  - candidates: <count>, checked: <count>, sampled: true/false
  - mismatches: <count>
```

A file2file output also gets the five structural checks in
[`file2file.md`](file2file.md); add their results to both files.
