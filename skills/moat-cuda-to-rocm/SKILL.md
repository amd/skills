---
name: moat-cuda-to-rocm
description: Port a CUDA project to ROCm/HIP for AMD GPUs and keep the port working. Covers strategy selection (CMake HIP language or PyTorch extension), the faults where AMD is strict and CUDA is lenient, wave32/wave64 wavefront portability, CUDA library substitutions and their gaps (cuBLAS, cuSOLVER, cuDNN, cuSPARSE, Thrust, NCCL, RAPIDS, nvJPEG, NVDEC), ROCm build and link problems on Linux and Windows (clang-cl, lld-link, DLL loading, the pip-installed ROCm SDK), and the validation bar. Use when planning, implementing, reviewing or validating a CUDA-to-HIP port, when a HIP build fails to compile or link, when it compiles but misbehaves at runtime, when a CUDA library has no obvious ROCm equivalent, or when syncing a ROCm port with upstream changes.
---

# CUDA to ROCm/HIP

Accumulated across about a hundred real ports. This file routes; the knowledge is in
`references/`, one topic per file, loaded only when you need it.

**Most porting bugs are not in symbol names.** Hipify handles the renaming. The bugs are
semantic differences where AMD is strict and CUDA is lenient. Most surface at runtime on a
build that compiled cleanly, but a clean hipify is not a clean build either: hipify leaves
literals and types alone, so some idioms (a 32-bit `*_sync` mask is the common one) hipify
without complaint and then fail to compile under HIP.

## Naming: ROCm or HIP?

- **HIP** is the programming model: the kernel dialect plus the `hipXxx` runtime API, the
  analogue of CUDA C++ and the CUDA runtime.
- **ROCm** is the platform: compiler, runtime, driver and the roc*/hip* libraries, the
  analogue of the CUDA Toolkit.

The CODE port is "to HIP"; the TARGET, build flag and libraries are "ROCm". Never call the
platform "HIP" or the kernel dialect "ROCm". Details: `references/naming.md`.

## ROCm version numbers in this skill

Entries say where they were seen. The numbers compare the ordinary way: 7.2 < 7.13 < 7.14 <
10.0 < 10.1 < 10.2 < 10.3. Three things can mislead:

- **Dates do not order them.** The 7.2.x patch releases (7.2.1 to 7.2.4, March to May 2026)
  came out alongside 7.11, 7.12 and 7.13, so 7.13 (May 2026) is newer code than 7.2.4
  (also May 2026).
- **The major number jumps from 7 to 10.** 7.14 was released in July 2026 (with a 7.14.1
  patch in August), and the next releases are 10.0 (August 2026), 10.1 (October 2026) and
  10.2 (November 2026). Nothing was released in between.
- **A date suffix marks a nightly build, not a different series.** `7.14.0a20260612` is a
  pre-release build of 7.14 and `10.3.0a20261118` one of 10.3; every version has such builds
  before its release. An entry seen on a nightly says so, and may or may not hold on the
  release of the same number.

HIP has its own version number, which stayed on the 7.x line when ROCm's went to 10: ROCm
7.14 carries HIP 7.14, ROCm 10.1 carries HIP 7.16, and the 10.2 and 10.3 builds carry 7.17
and 7.18. So gate code on a feature test or on `HIP_VERSION_*`, never on the ROCm number. A
workaround tagged with a version or a date may have expired: re-check it on a newer ROCm
before carrying it.

## Which strategy

Classify the build first; implementing the wrong strategy correctly is still wrong.

| build | strategy | shape |
|---|---|---|
| pure CMake | **A** (preferred) | one `cuda_to_hip.h` compat header, `enable_language(HIP)`, `set_source_files_properties(... LANGUAGE HIP)`; sources keep CUDA spelling |
| pytorch extension | **B** | rely on torch's build-time hipify; fix only what it cannot |
| anything else | neither | driver-API, runtime PTX, Go/cgo, qmake and codegen builds: `references/platform-limits.md`, "Runtime-compiled kernels" |

**How to tell:** `find_package(Torch)`, `torch.utils.cpp_extension`, `CUDAExtension`, or a
torch dependency in `setup.py`/`pyproject.toml` means a pytorch extension, Strategy B.
Otherwise treat it as Strategy A, whatever the build system: a meson or Makefile project
ports Strategy-A-shaped, writing by hand what `enable_language(HIP)` would have given.

Strategy A is the minimal-footprint model: the compat header is a no-op on NVIDIA, so the
CUDA build is untouched. Where the project includes CUDA headers by name, prefer the
shim-header method (shadow headers on the HIP include path only), which leaves the sources
byte-identical to upstream. Recipes: `references/strategy-a-cmake.md`,
`references/strategy-b-torch.md`.

## Before porting

Check whether an AMD port already exists and whether it is authoritative: an AMD-official
work in progress shifts the value to validating and improving it, while a one-off community
fork is a hint, never code to inherit. `references/assess-existing-support.md`.

Some CUDA has no HIP analogue to translate INTO (CUTLASS, CuTe, TensorRT, raw PTX), so
hipify succeeds at doing nothing and the port looks small. A reimplementation against an
AMD-native target is not the same verdict as "no target exists"; say which.
`references/no-hip-equivalent.md`.

## Where to look

| you have | open |
|---|---|
| wrong results, a hang or a fault on one wavefront width; code with `warpSize`, a literal 32, `__shfl*`, `__ballot`, lane masks | `references/faults-wavefront.md` |
| a crash, a hang, stale or garbage data, an intermittent failure; streams, events, async copies, graph capture, managed memory, several GPUs | `references/faults-memory-streams.md` |
| textures (also `tex*` compile errors on gfx94x), OpenGL or Vulkan interop | `references/faults-textures-interop.md` |
| numbers that differ from CUDA or the CPU: FMA contraction, rounding, `min`/`max`, half-precision GEMM, big-integer arithmetic | `references/faults-numerics.md` |
| a compile error, or code silently skipped: macros HIP does not define, includes, `__CUDA_ARCH__`, `helper_math.h`, C++23 | `references/build-headers-macros.md` (C++23: `assets/HipCxx23Shim.cmake`) |
| CMake, link or load errors: `LANGUAGE HIP`, `-fgpu-rdc`, OpenMP, RUNPATH, LibTorch, installed packages, submodules | `references/build-cmake-link.md` |
| anything on Windows: SDK install, clang drivers, CRT and link errors, DLL loading, Windows-only wrong results, debugging | `references/windows.md` (link wrapper for a clang-cl host with `-fgpu-rdc`: `assets/hip_link_win.py`) |
| a CUDA library to replace, or a missing routine or mode: cuBLAS, cuSOLVER, cuDNN, cuSPARSE, Thrust/CUB, cuRAND, NCCL, RAPIDS, nvJPEG, NVDEC, NVML | `references/libraries.md` |
| a device query that answers differently, `clock64`, occupancy, a grid too large to launch, kernels compiled at run time (PTX, NVRTC, Triton), an integrated APU | `references/platform-limits.md` |
| a failure you cannot place yet, or a suspected ROCm bug | `references/diagnosis.md` |
| correct results but far slower than the CUDA build: profiling, kernel ISA, emulated packed intrinsics | `references/performance.md` |
| what counts as validated; compiling the CUDA path with nvcc | `references/validation.md` |
| a headless Linux GPU host that needs a GL or Vulkan context | `references/linux-host-setup.md` |
| an open PR that upstream has moved under | `references/upstream-sync.md` |

## Reviewing a port

A review is a sweep, not a diagnosis. Finding one fault that explains the reported symptom
does not end it; ported code usually carries several independent faults, and the one nobody
asked about is the one that ships.

1. Walk every file in `references/` except `index.md` against the code: through its group
   in `references/index.md` where the index lists it, otherwise by reading the file. Note a
   hit or a clean pass for each. A clean pass names what was searched and, when part of a
   file did not apply, says why: "no Windows build; checked the entries that apply on Linux".
2. Check what will not compile under HIP separately from what will misbehave at runtime.
   "Hipify ran clean" says nothing about the first.
3. For each fresh device allocation, find its first access. If that is a read-modify-write
   (an `atomicAdd` counter, an accumulator, a histogram bin, `+=`), a memset or an init
   kernel must precede it on the same stream: ROCm does not hand back zeroed memory.
4. Report every hit with its fix, even when it is unrelated to the question asked.

## Portability rule for shared code

Any fix to code that is not arch-guarded must be correct on **both** wavefront sizes. A
per-arch hack that fixes wave32 and regresses wave64 makes the archs ping-pong, and each
"fix" then costs a full re-test on every architecture. Prefer a runtime `warpSize` query on
the host and a compile-time constant in device code.

## Validation bar

A real-GPU test run is the only evidence that counts. Lint is not validation, and a CPU-only
build proves only compilation. Cover both wavefront widths, each OS the project supports,
the current ROCm release, and a problem size past each size-dependent threshold: a wave64
(CDNA) and a wave32 (RDNA) GPU, and Windows when the project builds there. Also compile the
CUDA path with nvcc as a no-regression check: an additive ROCm port must leave the CUDA
build a pure passthrough. `references/validation.md`.

## Keeping an open PR mergeable

Sync with a MERGE of upstream's default branch, never a rebase on a published branch, and
treat the clean auto-merge as the risk: upstream writes new code against the surfaces the
port multiplexed, so it lands the NVIDIA half only. `references/upstream-sync.md`.

## Writing it up

Commit messages, PR bodies and code comments go to upstream maintainers who do not know your
team's vocabulary. Before pushing, check the whole branch, not just the last commit, for
in-house terms: internal stage or state names, tool names, and this skill's own labels such
as "Strategy A" or "fault class". Also grep new comments for the names of OTHER projects you
have ported: "the same fix as in project X" is a dangling reference to an upstream reader.
State the hazard itself. `references/naming.md`.

## Index

`references/index.md` has one group per indexed file, one line per entry, generated from the
entry titles. A reference file with no group in it is read directly. Scan it for your
symptom, then open the file for the cause and the fix.
