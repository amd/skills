# ROCm Doctor — reference

The closed failure-mode catalog and the CLI fields the skill reads. The catalog is
authoritative in the `rocm` CLI; where this file and what the CLI prints
disagree, the CLI is right. What to do with a diagnosis is in
[SKILL.md](SKILL.md); this file carries the shapes, and the few directives that
belong to one field.

## Contents

- CLI commands — `rocm examine`, `rocm diagnose` (its fields and the `model`
  object), `rocm fix`
- Closed catalog — every failure mode, the platforms it applies to, and what
  `rocm fix` does with it
- A fix the CLI already named — entries no checker scores, because the engine
  that met the failure prints the id itself
- Framework routing — what `route_when_no_match` returns

## CLI commands

### `rocm examine [--verbose | --json]`

Inspect the host. Plain `rocm examine` prints a short result: whether a GPU and a
ROCm install were found, the driver state, and whether ROCm supports the GPU.
`--verbose` prints the full text report instead. `--json` emits the
**Examination** document, which is what this skill reads: it carries the GPU +
gfx target, driver, ROCm install, render/video groups, `/dev/kfd` + render
devices, kernel modules, framework introspection and recent amdgpu kernel-log
evidence, and the groups and the framework are in it only. `--verbose` and
`--json` cannot be combined.

- It reports the host and does not judge it, so a finding such as no GPU still
  exits 0. The verdict is the `status` field: `ok` · `no-amd-gpu` · `wsl` · `unsupported-os` · `degraded`.
  A non-zero exit means the command could not examine the host at all.

### `rocm diagnose [--symptom TEXT] [--top N] [--json] [--distro [NAME] | --report [--send]]`

Match the host + symptom against the closed catalog. It exits 0 whether it
matched, found nothing or is out of scope, so read the result from `--json`. A
non-zero exit is an error from the command itself, such as a usage error, or
`--model` together with `--distro`, which is refused because the model verdict is
about the machine running the command and not the one `--distro` names.

`rocm diagnose --model REF [--context-size N] [--kv-cache-type f16|q8_0|q4_0] [--json]`
adds the `model` object below.

`--top N` limits the text report to N matches; the JSON is not limited by it.
`--python PATH` (an interpreter, or the environment folder holding one) points
the framework checks at a Python environment an app brings with it rather than
the managed runtime's or the one on `PATH`. An activated environment
(`VIRTUAL_ENV`) is never read that way: a note on stderr names the `--python`
command for it. `--python` cannot be combined with `--distro` or `--report`.
`--distro [NAME]` diagnoses a WSL distribution from the Windows host: its result
describes the distribution, and its fixes are not run from the host
([SKILL.md](SKILL.md), step 3). It examines the distribution's WSL facts only:
checks that read its own framework, ROCm version, environment, `/dev/shm` or
library selection do not run, so `has_match` false there is weaker than it reads;
for a full diagnosis run `rocm diagnose` inside the distribution. `--report`
prints the report this machine would contribute and sends nothing, and `--send`
(which needs `--report` and cannot be combined with `--json`) adds a prefilled
mail the user sends from their own account. With `--report` the model is not
assessed at all and nothing is fetched; a note on stderr names the model flags
that were ignored.

- `matched[]` — ranked `{ id, title, score, evidence[], symptom_matched, fix }`; scores run 0 to 100.
  The `fix` fields SKILL.md acts on are named in its step 1. `class`
  is what `rocm fix <id>` does on the machine the diagnosis describes
  ([SKILL.md](SKILL.md), step 3; the classes are listed under Marker in the
  catalog). `needs` is present only when the entry has one: the argument a
  `needs-argument` entry waits for. A `diagnose-only` entry carries an `info-` id
  rather than a `fix-N` / `fix-wsl-N` one because it has no fix to offer;
  `rocm fix` still takes that id and answers for it.
- `has_match` — whether any entry cleared `min_score_for_match`; the gate for acting
  on `matched` ([SKILL.md](SKILL.md), step 1).
- `min_score_for_match` (50), `high_confidence_threshold` (75).
- `out_of_scope` — set when the host's platform family has no catalog entries at all,
  and then `matched` is empty. Linux, Windows and WSL2 each have entries, so it does
  not fire on them.
- `python_environment` — JSON null unless the framework checks read a project
  environment (`--python`): `{ interpreter, source, torch_version,
  torch_build, directml, hip_library }`. `torch_build` is `hip=<version>`,
  `cuda=<version>`, or empty for a CPU-only torch, and `torch_version` and
  `torch_build` are both empty when no torch could be read there; `hip_library`
  is the HIP runtime library that torch loaded, empty when none was found. Run any `pip`
  step a fix prints as that `interpreter`.
- `route_when_no_match` — `{ target, url }`, the upstream tracker for when
  `has_match` is false. [Framework routing](#framework-routing) lists what it returns.
- `model` — set only when `--model <ref>` was passed; otherwise not set. Answers
  "will this model run here", without downloading the weights: for a curated
  model from the recipe catalog and this host's GPU/RAM, for one GGUF file
  outside the catalog with an `estimate` from that file's header, and for a
  whole GGUF repository with a `quantizations` object carrying a row per
  quantization it publishes (both below). Its fields include
  `verdict`, `evidence[]`, `alternatives[]`, `undetermined_reason`, `warnings[]`,
  `fix` and `route`; `warnings[]` carries the caveat that the figures are
  estimates wherever any were worked out, the standing note on which options
  `rocm serve` does not take, and — on a repository answer — the note that a
  device-visibility mask leaves unverified which card the rows were compared
  with (for one file that last note sits in `estimate.notes` instead).
  `verdict` is one of `ready`, `degraded`, `blocked`,
  `undetermined` — treat `undetermined` as "the CLI could not find out", never as
  evidence the model is incompatible. `alternatives[]` are curated models, each with the `model_ref` to pass to `rocm serve`. `model.fix` has
  the shape of a diagnosis `fix` with an empty `fix_id`: no catalog entry stands
  behind it, so `rocm fix` would reject one, and its steps are relayed rather than
  applied.
  `route` says where to report a model the CLI cannot answer for.
  For one GGUF file outside the catalog (a local `.gguf` path, or
  `owner/repo:QUANT`) the verdict stays `undetermined` and an `estimate` object
  is added, sized from the file's header (the weights are never downloaded).
  Its fields, by group:
  where it came from (`source`, `architecture`, `layers`); the outcome
  (`outcome` is `fits`, `does_not_fit` or `cannot_estimate`, and with
  `cannot_estimate` the `cannot_estimate_reason` and `detail` say why; the
  figures are still given when the reason is about the host (`no_gpu`,
  `accelerator_memory_unknown`, `unified_memory_unreadable`: what the model would
  need, with nothing to compare it to) and are null when it is about the file
  (`header_unreadable`, `not_a_model` for a multimodal projector named in place
  of a model, `split_file`, `latent_attention`, `no_attention_layers`,
  `missing_metadata`), and are given with no verdict for `unmeasured_layout` (a
  state-space, hybrid or mixture-of-experts model, part of whose memory is not
  counted or not measured, so the total can be too low) and for a
  `missing_metadata` header that lacks only the feed-forward or embedding width
  (the compute buffer is then understated)); what was asked for (`context_size`, `context_size_defaulted`,
  `kv_cache_type`); the memory figures (`weights_gib`, `kv_cache_gib`,
  `compute_buffer_gib`, `runtime_reserve_gib`, `total_gib`, the same in bytes as
  `weights_bytes`, `kv_cache_bytes`, `compute_buffer_bytes`,
  `runtime_reserve_bytes` and `total_bytes`, and `kv_cache_bytes_per_token`, the
  cache's cost of one token); the comparison (`available_gib` is the memory the
  estimate was compared against, not what is free: the total dedicated VRAM of
  the GPU with the most of it that ROCm can see, or -- on an integrated GPU --
  the ceiling on the pool it shares with the operating system.
  `available_is_shared_pool` says which of the two it is, and is the only way
  to tell them apart from the number alone; `max_context` is the largest context that fits, capped at
  `training_context`, and is null when GPU memory was not measured, when no
  verdict is given (`unmeasured_layout`, or `missing_metadata` with figures),
  and when not even one 256-token step fits; it can sit below `context_size` for an
  outcome of `fits`); and what the figures leave out
  (`conservative_ceiling` says the ceiling is known to be conservative,
  `suggestions[]` what would make it fit, `notes[]` the caveats).
  It is an estimate, not a tested minimum: report it as one.
  The CPU-fallback rule and what to do with a suggestion are in
  [SKILL.md](SKILL.md), Rules.
  A bare `owner/repo` names a repository rather than one file: the verdict
  stays `undetermined`, no `estimate` is set, and the figures arrive in
  `quantizations` instead — `repository` (as the user wrote it),
  `quantizations[]` (a row per quantization the repository publishes, smallest
  first), `projectors` (how many of its GGUF files are multimodal projectors,
  which are not language models and are not sized) and `context_size` (what
  every row was sized for). A row is flat, and `answer` says which kind of row
  it is: `estimated` carries the `estimate` fields above, and `not_estimated`
  carries `reason` — `budget_spent` (the budget the whole repository read
  shares ran out first), `too_many_quantizations` (the repository publishes
  more than one command reads) or `header_unreadable` — with a `detail` saying
  which in words. Every row carries `file` (the name in the repository),
  `quantization` (the label read off that name, null when the name carries
  none) and `size_bytes`. A row the command did not reach says so and is never
  filled in from another quantization's header, so treat a `not_estimated` row
  as unknown rather than as one that does not fit. An `estimated` row carries
  the whole breakdown in `--json`, the same `estimate` fields a single named
  file gets, so do not re-run the command for parts this answer already holds.
  It is the *text* report that prints only each row's total; `model.fix` points
  at `owner/repo:QUANT` for a reader of that table, not because the JSON is
  missing anything.

### `rocm fix [<id>] [--yes] [--dry-run] [--device-index N] [--json]`

Apply a fix by id (run with no id to list). `rocm fix --json` with no id prints
the catalog manifest instead: `contract_version`, one entry per fix, and the
`exit_codes` map from each exit's name to its number, and, when present,
`exit_code_descriptions`, what each exit means. It applies no fix and exits 0.
The skill reads `contract_version` before it diagnoses (Phase 0 in
[SKILL.md](SKILL.md)). `--json` with an id is refused. What to do with an outcome
is in SKILL.md, step 3.

Three ids are ever `auto`, and which of the three depends on the **host**, because
`rocm fix`'s listing marks each entry for the machine you run it on, never for
every machine the id applies to:

- **linux** — auto-applicable: `fix-4-render-group`, `fix-6-path`.
- **windows** — auto-applicable: `fix-2-unset-override`, `fix-6-path`.
- **wsl** — auto-applicable: `fix-6-path`.

"Auto-applicable" is the `auto` class on that host, the same as the
`fix.auto_applicable` flag in a diagnosis. An entry whose class is `print-only`
prints its plan for the user to run.

## Closed catalog (34 failure modes)

The OS column is the platform family the CLI scopes an entry to, and WSL2 is a
family of its own — not a flavour of `linux`. An entry reaches a WSL host only
by naming `wsl`, so the bare-metal Linux entries (the `amdgpu` module,
`/dev/kfd`, the render group) stop applying there automatically rather than
reporting confident nonsense.

**Marker** is the class `rocm fix`'s listing reports **on bare-metal Linux**, in
the listing's spelling, lower-cased here: `auto`, `needs-arg`, `print-only` or
`diagnose-only`. `fix.class` in a diagnosis carries the same classes, with
`needs-arg` spelled `needs-argument` ([SKILL.md](SKILL.md), step 3, explains
each). A class can differ by platform, which the cell says where it does
(`fix-2-unset-override`).

**Typical signal** is a short handle for what the check looks for, not a rule for
when it fires: the CLI's score and the entry's `evidence` decide, so read
`has_match` and `evidence`.

| id | OS | Failure mode | Typical signal | Marker (bare-metal Linux) |
| --- | --- | --- | --- | --- |
| `fix-1-arch` | linux/windows/wsl | GPU gfx target not in the framework's build arch list | `hipErrorNoBinaryForGpu`, `HSA_STATUS_ERROR_INVALID_ISA`, "invalid device function", `hipErrorInvalidKernelFile`, "device kernel image is invalid", a missing `TensileLibrary` file | print-only |
| `fix-2-unset-override` | linux/windows/wsl | `HSA_OVERRIDE_GFX_VERSION` set on a GPU that now has a native wheel | page faults / `OUT_OF_REGISTERS`, override set in env | print-only (auto on windows) |
| `fix-3-rocm-kernel` | linux | ROCm + distro/kernel form an unsupported triple | ROCm installed but `amdgpu` not loaded; DKMS build failure | print-only |
| `fix-4-render-group` | linux | User not in `render`/`video` group (or `/dev/kfd` owned by the other group) | cannot open `/dev/kfd`, permission denied | auto |
| `fix-5-amdgpu-load` | linux | `amdgpu` module not loaded (or blacklisted) | "ROCk module is NOT loaded", blacklist entry, Secure Boot | print-only |
| `fix-6-path` | linux/windows/wsl | ROCm/HIP binaries not on PATH after install | `rocminfo: command not found`, `hipInfo` missing from PATH | auto |
| `fix-7-stale-repos` | linux | Stale/conflicting APT/DNF/zypper repos from prior installer runs | apt 404 `repo.radeon.com`, unmet deps, ≥2 ROCm repo files | print-only |
| `fix-8-wheel-rocm` | linux/windows/wsl | Framework wheel not built for the system's ROCm X.Y release | `libamdhip64.so.X` / `amdhip64_X.dll` load failure; with `--python`, a CPU-only, DirectML or CUDA torch beside an AMD GPU | print-only |
| `fix-9-igpu-dgpu` | linux/windows | iGPU enumerated alongside dGPU, destabilising the runtime | APU + discrete AMD present, no `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` (Linux only) or `CUDA_VISIBLE_DEVICES` set, crash/segfault, an ISA error where torch covers only the discrete GPU | needs-arg |
| `fix-10-container` | linux | Container can't see `/dev/kfd` or `/dev/dri/renderD*` | running in docker/podman, kfd/render devices missing | print-only |
| `fix-11-iommu` | linux | Multi-GPU hang with IOMMU enabled | ≥2 AMD GPUs, `iommu=` not `pt`, hang/deadlock/timeout | print-only |
| `fix-12-installer` | linux | Repo-native package-manager install left a broken DKMS / repo state | dpkg half-configured, DKMS build failure, dpkg/apt error | print-only |
| `fix-13-hip-sdk-missing` | windows | HIP SDK not installed | no HIP SDK under Program Files (or `hipInfo.exe` missing from its `bin`) while something on the host calls into HIP; `amdhip64` not found, `HIP_PATH` not set. A Vulkan-backed engine (the Lemonade default), a managed-runtime wheel, or a torch from `--python` that loads a HIP library of its own needs no system SDK, so its absence is not evidence there | print-only |
| `fix-14-adrenalin-too-old` | windows | Adrenalin / kernel-mode driver too old for the HIP SDK | `hipInfo` can't enumerate, "driver too old", HSA "no agents found" | print-only |
| `fix-15-msvc-redist` | windows | MSVC runtime missing (programs that link it, such as the HIP SDK DLLs and the llama.cpp server, can't load) | `vcruntime140.dll` / `vcruntime140_1.dll` missing | print-only |
| `fix-16-vllm-oom` | linux/wsl | vLLM ran out of GPU memory at startup. Its own default reserves ~90% of the GPU's TOTAL VRAM for its KV cache, and on a GPU that shares system memory (an APU) `rocm serve` already reserves 0.3 when no value was chosen, so there the reservation to lower is that 0.3 | vLLM engine start fails with an out-of-memory error; the GPU is shared/busy, or the model does not fit | print-only |
| `fix-17-torch-dlpack` | linux/wsl | `torch-c-dlpack-ext` loads its CUDA prebuilt on a ROCm torch, aborting vLLM's engine start at import time | vLLM engine start fails on import (`libtorch_cuda.so`) | print-only |
| `fix-18-comgr-conflict` | linux/wsl | The code object manager library (`libamd_comgr`) that would load belongs to a different installation than the HIP runtime that would load, so device code compilation fails with an error naming neither | a compilation error naming neither library; `comgr_selected` and `hip_selected` in `rocm examine --json` come from different installations | print-only |
| `fix-19-shm-too-small` | linux/wsl | `/dev/shm` too small for a serving workload, which needs gigabytes; fires wherever `/dev/shm` is under 1 GiB, and a container defaults to 64 MB | `/dev/shm` reported small; a data-loader worker killed by a bus error | print-only |
| `info-20-gpu-no-rocm-support` | linux/windows | Every AMD GPU on the host is a part ROCm has never shipped a runtime build for (gfx90c, the Vega iGPU in Renoir / Lucienne / Cezanne / Barcelo, is one). Vulkan-based engines still work | every detected AMD GPU identifies as an unsupported target | diagnose-only |
| `fix-21-msvc-redist-outdated` | windows | MSVC runtime present but older than 14.40, so programs built with a recent toolset (such as the llama.cpp server that Lemonade installs) crash | `msvc_redist_version` below 14.40 in `rocm examine --json`; an access violation (`0xC0000005`, `-1073741819`) in `msvcp140.dll` | print-only |
| `fix-22-display-driver-old` | windows | The AMD display driver is dated before the first HIP SDK for Windows (27 July 2023). Advice only: AMD publishes no minimum driver version for the HIP SDK or the Lemonade Vulkan backend, so the minimum is not established and the entry never claims the driver is broken. The date is only a floor and cannot judge newer GPUs such as gfx120X, gfx1150 and gfx1151, which may need newer drivers | `rocm examine --verbose` shows `driver_age: older than the first HIP SDK for Windows` | print-only |
| `fix-23-vllm-extension-load` | linux/wsl | One of vLLM's compiled extensions (`vllm/_*.abi3.so`) failed to load, for example because it was built against a newer glibc than the host has, so an op it registers is missing and the engine fails at startup | `AttributeError: '_OpNamespace' '_C' object has no attribute '...'` — enough on its own, but only when the pasted text also identifies vLLM (the word `vllm`, the `EngineCore` process prefix, or a vLLM extension name such as `_rocm_C`/`_moe_C`/`_C_cache_ops`/`_C_stable_libtorch`), since every PyTorch-ecosystem library with a `_C` extension raises the identical line; `Failed to import from vllm._...`; `GLIBC_2.NN' not found` naming a vllm `.abi3.so` | print-only |
| `fix-24-vllm-gpu-memory-fault` | linux/wsl | vLLM faulted on the GPU while filling its KV cache, as reported for the large default reservation on a unified-memory APU under WSL2. A smaller `--gpu-memory-utilization` is offered as a workaround, which on that APU means below the 0.3 `rocm serve` already applies when no value was chosen; the fault itself lies below vLLM, in the GPU runtime, driver stack or torch build | `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` — enough on its own, but only when the pasted text also identifies vLLM (the word `vllm`, the `EngineCore` process prefix, or `create_kv_cache_views`), since any ROCm program prints it when it faults, or when `rocm diagnose --engine vllm` names the engine, which stands in for that text on this entry as it does on `fix-16-vllm-oom`; `possible device memory fault` and `illegal memory access` are weaker and count together | print-only |
| `fix-25-apu-unified-memory` | linux | An integrated GPU's share of system memory is capped below what the host meant to give it, by `amdgpu.gttsize` (MiB), by `ttm.pages_limit` (4 KiB pages) or by the BIOS carve-out. The two kernel parameters are in different units, so a `pages_limit` below `gttsize x 256` caps the aperture however large `gttsize` reads | the two parameters on `/proc/cmdline` disagree, or only one is set, or neither is on a machine with an integrated GPU; `amdgpu: SVM mapping failed, exceeds resident system memory limit` in the recent kernel log — the driver's other SVM line, `already allocated by SVM`, is read too but weighted lower, because an address collision with an existing SVM range is a different fault from a refused reservation, so it corroborates and cannot reach a verdict alone. Two qualifications the evidence states rather than hides: a kernel log that could not be read at all (both `journalctl -k` and `dmesg` refused, as under `kernel.dmesg_restrict=1`) is reported as unread, not as clean, so absence there is not evidence; and on a host carrying a discrete AMD GPU as well as the integrated one the evidence says the complaint may have come from the discrete card, because the two parameters are host-wide and the log is matched by text | print-only |
| `fix-26-mixed-vendor-gpus` | linux/windows | On a machine with an AMD GPU and an NVIDIA GPU, a `CUDA_VISIBLE_DEVICES` list reaches ROCm programs. HIP reads it as its own list of AMD GPUs whenever `HIP_VISIBLE_DEVICES` is unset, so a list written for the NVIDIA GPU picks AMD GPUs by index and an empty one hides them all; vLLM refuses to start when the two variables are both non-empty and differ, which `rocm serve` meets by setting `HIP_VISIBLE_DEVICES` for its vLLM engine. Advice only, unless the pasted error is the failure the setting produces on any machine: vLLM's `Inconsistent GPU visibility env vars` on Linux, or a no-device error under an empty CUDA list. The plan keeps `CUDA_VISIBLE_DEVICES` out of the shell ROCm programs start from | `rocm examine --json` lists an AMD and an NVIDIA GPU (`has_nvidia_gpu`) and `env` holds `CUDA_VISIBLE_DEVICES` (even empty) with no `HIP_VISIBLE_DEVICES`, or, on Linux, both non-empty and different | print-only |
| `fix-27-llamacpp-backend-crash` | linux/windows/wsl | Lemonade's installed llama.cpp server exits as soon as it is run, so nothing can be served with it. rocm-cli runs the backend with `--version` and `--list-devices` after an install and before a serve, and refuses here rather than letting the failure surface as a readiness timeout minutes later. On Windows an access violation points at `fix-21-msvc-redist-outdated` | a non-zero exit (reported in hex as well as decimal, e.g. `0xC0000005`, or, when a signal killed the backend and left no exit code, as that signal — `signal: 11 (SIGSEGV)`), a hang, or a binary that cannot be started at all, from the backend test run `rocm serve` and `rocm engines install lemonade` print | print-only |
| `fix-wsl-1-gpu-not-exposed` | wsl | `/dev/dxg` absent, so the distro cannot reach the GPU at all | no `/dev/dxg`; in a container, the device was never passed through | print-only |
| `fix-wsl-2-dxcore-missing` | wsl | `/usr/lib/wsl/lib` DXCore shims missing, so the runtime cannot reach the host driver | `/usr/lib/wsl/lib/libdxcore.so` missing (or the directory absent entirely) | print-only |
| `fix-wsl-3-rocdxg-missing` | wsl | ROCDXG, the ROCm-to-DXCore shim the WSL path runs on, is not installed | `librocdxg.so` not found under any ROCm install | print-only |
| `fix-wsl-4-rocdxg-not-linked` | wsl | `librocdxg` installed but not in the linker cache, so it is unloadable | `librocdxg` installed but not found by the loader | print-only |
| `fix-wsl-5-distro-too-old` | wsl | Distro release below the floor the WSL path requires | an Ubuntu release under the supported floor (e.g. 22.04) | print-only |
| `fix-wsl-6-host-driver-too-old` | wsl | Windows host driver too old or absent | the Windows host reports no AMD display adapter; `rocminfo` enumerates no GPU although the distro side is in place | print-only |
| `fix-wsl-7-wsl1` | wsl | Distro running under WSL 1, which exposes no GPU device at all | the running kernel is a WSL 1 kernel | print-only |

One thing the numbering does not tell you: the `fix-wsl-N` entries are a parallel
series, not a continuation of the numeric one, because they answer for a
different platform family. The numeric series itself runs `fix-1` through
`fix-19`, then `fix-21` through `fix-27`. The ids are stable handles rather than positions, so
the number `fix-20` is simply not used here: slot 20 belongs to
`info-20-gpu-no-rocm-support`, which is in the table above but under an `info-`
prefix because it has no fix to offer. A gap is not an error, and a retired
entry would leave a hole rather than renumber the ones after it.

## A fix the CLI already named

Not every catalog entry is reached through `rocm diagnose`. Some are raised by
the engine that met the failure, which ends its message with the entry to apply:

No release note gates this section on a version, unlike most text tied to a
brand-new fix id: the mechanism below only ever activates on a paste that
already carries an `apply with: rocm fix <fix-id>` line the CLI itself
produced, which can only exist if the user's own installed CLI already has
that id in its catalog. The self-gating closes the risk a version note exists
to prevent -- a user on an older CLI cannot paste a line it never printed.

```
apply with: rocm fix fix-27-llamacpp-backend-crash
```

`fix-27-llamacpp-backend-crash` is the one that works this way today. The
Lemonade backend test run raises it when `rocm serve` or
`rocm engines install lemonade` finds that the installed llama.cpp server exits
as soon as it is run. **No `rocm diagnose` checker scores it**, so it never
appears in `matched[]`, however exactly the refusal is pasted. Usually that
leaves `has_match` false; where some other entry scores from the host's state,
`has_match` is true and the match is about something else, which is
[SKILL.md](SKILL.md) step 2's "no match that plausibly explains it" case. Either
way the diagnosis is not where this cause comes from: it is already in the text
the user is holding.

When a paste carries an `apply with: rocm fix <fix-id>` line the CLI printed:

- **Do not route it upstream, and do not ask for an issue.** In particular it is
  not "a failure of `rocm serve` itself" for this project's tracker: `rocm serve`
  is reporting a broken backend, which is the job it was given. Filing it sends
  the user away from a remedy they already have.
- **Take the `fix_id` from that line** and relay the entry as step 3 relays any
  other: `rocm fix <fix-id> --dry-run` prints the plan and changes nothing.
  Consent still gates applying, and the catalog table above still says which
  platforms the id applies to and what its class is.
- **Still run `rocm diagnose`** with the pasted text, and relay anything it did
  establish about the host as step 2's last case does — worth doing anyway, never
  as the remedy. It is also what tells you the host's platform, which decides
  whether the Windows-only follow-on below applies.
- For `fix-27` the plan is print-only on every platform: say so at the start of
  the reply, as the vLLM section asks for its entries. On Windows an access
  violation (`0xC0000005`) in the exit code points on to
  `fix-21-msvc-redist-outdated`, which the entry names and which is print-only
  too. Do not offer that second step on Linux or WSL, where there is no MSVC
  runtime to update.
- A backend that *started* and listed no GPU device is a different refusal, with
  no fix id in it and nothing here to apply: it points at `rocm examine` and
  `rocm diagnose`, which is step 1 as written.

## Framework routing

`rocm diagnose` diagnoses frameworks built against the **system** ROCm/HIP:
PyTorch and llama.cpp. Apps that ship their own runtime are routed upstream **by
the skill** ([SKILL.md](SKILL.md), Framework routing): the route the CLI returns
has no arm for them.

`route_when_no_match` itself returns one of:

- **pytorch** → https://github.com/pytorch/pytorch/issues (tag with the rocm label)
- **llama-cpp** → https://github.com/ggml-org/llama.cpp/issues
- otherwise **rocm-core** → https://github.com/ROCm/ROCm/issues
