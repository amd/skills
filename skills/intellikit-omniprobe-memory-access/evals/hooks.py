# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Install the omniprobe package, and Omniprobe itself, for the `omniprobe-memory-access` cases.

Prompts and expectations live in ``evals.json``; this file holds only the
environment plumbing the dataset format cannot express. The runner calls
``setup_session`` once before the cases run.

The IntelliKit package drives an existing Omniprobe installation and does not
bundle one. If ``omniprobe`` is already on ``PATH`` it is used; otherwise
Omniprobe is built from source at ``OMNIPROBE_COMMIT`` into the cache directory
(needs git, network access, a C++ toolchain, and ROCm with hipcc). CMake, and
Ninja when ``make`` is missing, are installed from PyPI into the venv if the
runner lacks them. Its ``bin`` is put on ``PATH``, which the agent inherits.

Omniprobe builds KernelDB, which compiles against libdwarf and libelf. When the
libdwarf, libelf, or libzstd headers are missing, their Ubuntu packages are
downloaded with a private apt index, unpacked into the cache, and pointed to
through the compiler and loader search paths, as the Accordo and Nexus hooks
do, so nothing on the runner changes and no root is needed.

Inside the IntelliKit repo the checked-out package is always installed into a
throwaway venv, so a pull request is graded against its own code. In a vendored
copy (the amd/skills catalog) a working installation already on the runner is
reused; otherwise IntelliKit ``main`` is installed into the venv.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

PACKAGE = "omniprobe"
GIT_SOURCE = "git+https://github.com/AMDResearch/intellikit.git#subdirectory=omniprobe"
PROBE = "import omniprobe_ik"

OMNIPROBE_REPO = "https://github.com/AMDResearch/omniprobe.git"
# The Omniprobe built when none is on PATH: the newest this package is tested with, which
# writes the run status. The documented minimum stays fb26461 (installing-omniprobe.md).
OMNIPROBE_COMMIT = "9975ca8"
# What Omniprobe's launcher imports (its requirements.txt), for an omniprobe reused from PATH.
LAUNCHER_REQUIREMENTS = ["pyfiglet"]

# Building Omniprobe compiles LLVM pass plugins and device bitcode for one
# architecture; 30 minutes leaves room for a slow runner or mirror.
INSTALL_TIMEOUT_S = 30 * 60

# The development packages KernelDB builds against (docker/Dockerfile installs
# the same set), and the directories its CMake searches for libdwarf.h.
NATIVE_DEV_PACKAGES = ("libdwarf-dev", "libelf-dev", "libzstd-dev")
NATIVE_RUNTIME_PREFIXES = ("libdwarf", "libelf", "libzstd")
LIBDWARF_HEADER_DIRS = (
    "/usr/include",
    "/usr/include/libdwarf",
    "/usr/include/libdwarf-0",
    "/usr/local/include/libdwarf",
    "/usr/local/include/libdwarf-0",
)
NATIVE_HEADERS = {
    "libdwarf.h": LIBDWARF_HEADER_DIRS,
    "libelf.h": ("/usr/include", "/usr/local/include"),
    "zstd.h": ("/usr/include", "/usr/local/include"),
}


def _local_source() -> Path | None:
    """The tool's directory when this file sits in an IntelliKit checkout."""
    # <tool>/skills/<skill>/evals/hooks.py -> <tool>
    tool_dir = Path(__file__).resolve().parents[3]
    if tool_dir.name == PACKAGE and (tool_dir / "pyproject.toml").is_file():
        return tool_dir
    return None


def _prepend_env(name: str, *paths: Path) -> None:
    """Put ``paths`` ahead of whatever ``name`` already holds."""
    parts = [str(p) for p in paths]
    if os.environ.get(name):
        parts.append(os.environ[name])
    os.environ[name] = os.pathsep.join(parts)


def _unpack_native_deps(cache_dir: str) -> None:
    """Unpack KernelDB's Ubuntu build dependencies into the cache, unprivileged."""
    apt_get, apt_cache, dpkg = (shutil.which(tool) for tool in ("apt-get", "apt-cache", "dpkg"))
    if apt_get is None or apt_cache is None or dpkg is None:
        msg = (
            "Omniprobe's build headers are missing and this runner has no apt-get/dpkg to "
            f"fetch them; install {' '.join(NATIVE_DEV_PACKAGES)} on the runner."
        )
        raise RuntimeError(msg)

    root = Path(cache_dir) / "native"
    lists, archives, debs, sysroot = (
        root / "lists",
        root / "archives",
        root / "debs",
        root / "sysroot",
    )
    for d in (lists / "partial", archives / "partial", debs, sysroot):
        d.mkdir(parents=True, exist_ok=True)
    # A private index and cache: `update` and `download` then need no root and
    # leave the runner's own apt state alone.
    apt_opts = [
        "-o",
        f"Dir::State::Lists={lists}",
        "-o",
        f"Dir::Cache={root}",
        "-o",
        f"Dir::Cache::archives={archives}",
        "-o",
        "Debug::NoLocking=1",
    ]
    # Not checked: one unreachable or unsigned third-party source fails the whole
    # update even when the distribution's own indexes arrived. The download
    # below fails clearly if the packages are really unavailable.
    subprocess.run([apt_get, *apt_opts, "-qq", "update"], check=False, timeout=INSTALL_TIMEOUT_S)

    # The -dev packages' .so links point into their runtime packages, whose
    # names change between releases (libdwarf1 vs libdwarf1t64), so read them.
    depends = subprocess.run(
        [
            apt_cache,
            *apt_opts,
            "depends",
            "--no-recommends",
            "--no-suggests",
            *NATIVE_DEV_PACKAGES,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    runtime = {
        name
        for name in re.findall(r"^\s+Depends: (\S+)$", depends, re.MULTILINE)
        if name.startswith(NATIVE_RUNTIME_PREFIXES) and name not in NATIVE_DEV_PACKAGES
    }
    subprocess.run(
        [apt_get, *apt_opts, "-qq", "download", *NATIVE_DEV_PACKAGES, *sorted(runtime)],
        check=True,
        cwd=debs,
        timeout=INSTALL_TIMEOUT_S,
    )
    for deb in sorted(debs.glob("*.deb")):
        subprocess.run([dpkg, "-x", str(deb), str(sysroot)], check=True)

    include = sysroot / "usr" / "include"
    libdir = next(sysroot.glob("usr/lib/*/libdwarf.so")).parent
    # KernelDB finds libdwarf.h through CMAKE_INCLUDE_PATH and the other headers
    # through the compiler's path (libdwarf's own directory included, whichever
    # include style a source uses), links `dwarf elf zstd` by bare name, and the
    # agent's tools load the libraries at run time.
    header_dirs = [d for d in (include / "libdwarf-0", include / "libdwarf", include) if d.is_dir()]
    _prepend_env("CMAKE_INCLUDE_PATH", *header_dirs)
    _prepend_env("CPATH", *header_dirs)
    _prepend_env("LIBRARY_PATH", libdir)
    _prepend_env("LD_LIBRARY_PATH", libdir)


def _rocm_path() -> Path:
    """The ROCm installation hipcc belongs to."""
    if os.environ.get("ROCM_PATH"):
        return Path(os.environ["ROCM_PATH"])
    hipcc = shutil.which("hipcc")
    if hipcc is not None:
        return Path(hipcc).resolve().parents[1]
    return Path("/opt/rocm")


def _gpu_arch(rocm: Path) -> str:
    """The first GPU architecture rocm_agent_enumerator reports, other than the CPU."""
    out = subprocess.run(
        [str(rocm / "bin" / "rocm_agent_enumerator")],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    archs = [a for a in out.split() if a != "gfx000"]
    if not archs:
        msg = "rocm_agent_enumerator reports no GPU; Omniprobe needs one."
        raise RuntimeError(msg)
    return archs[0]


def _venv(cache_dir: str, python: str) -> Path:
    """The hook's throwaway venv in the cache directory, created on first use."""
    venv_dir = Path(cache_dir) / "venv"
    if not (venv_dir / "bin" / "pip").is_file():
        subprocess.run([python, "-m", "venv", str(venv_dir)], check=True)
    return venv_dir


def _build_tools(venv_dir: Path) -> tuple[str, list[str]]:
    """The cmake binary and generator arguments for the Omniprobe build.

    Tools on PATH are used as found. A missing cmake, and a missing ninja when
    make (CMake's default generator) is also missing, are installed from PyPI
    into the venv, as scikit-build-core does for the packages that build with it.
    """
    venv_bin = venv_dir / "bin"
    use_ninja = shutil.which("make") is None
    found = {name: shutil.which(name) for name in ("cmake", "ninja")}
    wanted = ["cmake"] if found["cmake"] is None else []
    if use_ninja and found["ninja"] is None:
        wanted.append("ninja")
    if wanted:
        subprocess.run(
            [str(venv_bin / "pip"), "install", "--quiet", *wanted],
            check=True,
            timeout=INSTALL_TIMEOUT_S,
        )
    cmake = found["cmake"] or str(venv_bin / "cmake")
    if not use_ninja:
        return cmake, []
    ninja = found["ninja"] or str(venv_bin / "ninja")
    return cmake, ["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}"]


def _build_omniprobe(cache_dir: str, venv_dir: Path) -> Path:
    """Build and install Omniprobe at OMNIPROBE_COMMIT; return its bin directory."""
    root = Path(cache_dir) / f"omniprobe-{OMNIPROBE_COMMIT}"
    bin_dir = root / "install" / "omniprobe" / "bin"
    if (bin_dir / "omniprobe").is_file():
        return bin_dir
    src = root / "src"
    if not src.is_dir():
        subprocess.run(["git", "clone", "--quiet", OMNIPROBE_REPO, str(src)], check=True)
    subprocess.run(["git", "-C", str(src), "checkout", "--quiet", OMNIPROBE_COMMIT], check=True)
    subprocess.run(
        ["git", "-C", str(src), "submodule", "update", "--quiet", "--init", "--recursive"],
        check=True,
    )
    rocm = _rocm_path()
    build = root / "build"
    cmake, generator = _build_tools(venv_dir)
    subprocess.run(
        [
            cmake,
            "-S",
            str(src),
            "-B",
            str(build),
            *generator,
            f"-DROCM_PATH={rocm}",
            f"-DCMAKE_HIP_ARCHITECTURES={_gpu_arch(rocm)}",
            f"-DCMAKE_INSTALL_PREFIX={root / 'install'}",
        ],
        check=True,
        timeout=INSTALL_TIMEOUT_S,
        # Omniprobe's CMake takes ROCm from the environment; -DROCM_PATH alone is ignored.
        env={**os.environ, "ROCM_PATH": str(rocm)},
    )
    jobs = str(min(os.cpu_count() or 1, 8))
    subprocess.run(
        [cmake, "--build", str(build), "-j", jobs], check=True, timeout=INSTALL_TIMEOUT_S
    )
    subprocess.run([cmake, "--install", str(build)], check=True, timeout=INSTALL_TIMEOUT_S)
    return bin_dir


def setup_session(cache_dir: str) -> dict[str, str]:
    """Make Omniprobe and the omniprobe package runnable for the agent."""
    python = shutil.which("python3")
    if python is None:
        msg = "python3 is not on PATH; the runner needs Python 3.10 or later."
        raise RuntimeError(msg)

    # Omniprobe's launcher runs under the agent's python3, so its Python
    # requirements go into the venv below, whether built here or reused.
    requirements = None
    if shutil.which("omniprobe") is None:
        headers_present = all(
            any(Path(d, header).is_file() for d in dirs) for header, dirs in NATIVE_HEADERS.items()
        )
        if not headers_present:
            _unpack_native_deps(cache_dir)
        bin_dir = _build_omniprobe(cache_dir, _venv(cache_dir, python))
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"
        requirements = bin_dir.parents[2] / "src" / "omniprobe" / "requirements.txt"

    local = _local_source()
    if local is None and requirements is None:
        # Vendored copy: reuse a working installation if the runner has one.
        # Probe outside any checkout, where a bare tool directory would import
        # as a namespace package and look installed.
        probe = subprocess.run(
            [python, "-c", PROBE],
            check=False,
            capture_output=True,
            cwd=cache_dir,
        )
        if probe.returncode == 0:
            return {}

    venv_dir = _venv(cache_dir, python)
    pip = str(venv_dir / "bin" / "pip")
    source = local or GIT_SOURCE
    subprocess.run([pip, "install", "--quiet", str(source)], check=True, timeout=INSTALL_TIMEOUT_S)
    if requirements is not None:
        subprocess.run(
            [pip, "install", "--quiet", "-r", str(requirements)],
            check=True,
            timeout=INSTALL_TIMEOUT_S,
        )
    else:
        subprocess.run(
            [pip, "install", "--quiet", *LAUNCHER_REQUIREMENTS],
            check=True,
            timeout=INSTALL_TIMEOUT_S,
        )
    os.environ["VIRTUAL_ENV"] = str(venv_dir)
    os.environ["PATH"] = f"{venv_dir / 'bin'}{os.pathsep}{os.environ['PATH']}"
    return {}
