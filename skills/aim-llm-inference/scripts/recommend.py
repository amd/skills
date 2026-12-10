#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT
"""Recommend AIM deployments from the packaged catalog.

Pure, deterministic and offline: filters ``assets/aim_catalog.json`` and returns the response
contract. Uses the Python standard library only.

Request:
  - aim_id / accelerator_model: at least one required
  - accelerator_count: optional, GPUs available; matches profiles that need at most this many
  - metric: optional filter

Response:
  {schema_version, catalog, query (full shape, null for omitted), recommendations[]}
  Recommendations are ordered optimized, preview, unoptimized. Empty recommendations means no
  AIM matches.

  --format list returns {schema_version, catalog, query, aims[]} instead: one row per matching
  AIM with aim_id, image, hf_token_required, best_type, accelerator_models,
  min_accelerator_count and metrics, for overview questions.
"""

import argparse
import functools
import hashlib
import json
import re
import string
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA_VERSION = "1"
CATALOG_SCHEMA_VERSION = "2"

_SKILL_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_CATALOG = _SKILL_DIR / "assets" / "aim_catalog.json"
_TEMPLATES = {
    "docker": _SKILL_DIR / "assets" / "docker-run.sh.tmpl",
    "k8s": _SKILL_DIR / "assets" / "k8s-deployment.yaml.tmpl",
}
# Any brace group is a placeholder, so a mistyped one ({Name}, { name }) is refused rather than
# left in the output.
_PLACEHOLDER = re.compile(r"\{([^{}]*)\}")

_RESPONSE_FIELDS = (
    "aim_id",
    "model_id",
    "accelerator_model",
    "accelerator_count",
    "metric",
    "precision",
    "type",
    "profile_id",
    "image",
    "hf_token_required",
    "command",
    "description",
)

# Mirrors the runtime's own preference (aim_runtime TYPE_PRIORITY): optimized before preview
# before unoptimized. Unknown types sort last.
_TYPE_ORDER = {"optimized": 0, "preview": 1, "unoptimized": 2}

# --- Catalog contract ---------------------------------------------------------
# The single definition of what a catalog may contain. The exporter
# (ci/utils/export_aim_catalog.py) loads this file and validates with it before writing, and
# load_catalog validates with it on every read, so the two cannot drift apart.
#
# Values are interpolated into a shell command and a YAML manifest, so anything outside these
# charsets is refused instead of escaped.
SAFE_TOKEN = re.compile(r"^[A-Za-z0-9._-]+$")
SAFE_MODEL = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
SAFE_IMAGE = re.compile(r"^[a-z0-9][a-z0-9._-]*(/[a-z0-9][a-z0-9._-]*)+:[A-Za-z0-9._-]+$")
SAFE_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")

CATALOG_FIELDS = ("schema_version", "source", "aims")
SOURCE_FIELDS = ("manifest_date", "registry", "skipped")
SKIPPED_FIELDS = ("image", "aim_id", "reason")
AIM_FIELDS = ("aim_id", "image", "digest", "hf_token_required", "profiles")
PROFILE_FIELDS = ("profile_id", "model_id", "accelerator_model", "accelerator_count", "metric", "precision", "type")
_PROFILE_PATTERNS = {
    "profile_id": SAFE_TOKEN,
    "model_id": SAFE_MODEL,
    "accelerator_model": SAFE_TOKEN,
    "metric": SAFE_TOKEN,
    "precision": SAFE_TOKEN,
    "type": SAFE_TOKEN,
}

# Indented to sit inside the container's env: list in the template.
_HF_TOKEN_BLOCK = (
    "            - name: HF_TOKEN\n"
    "              valueFrom:\n"
    "                secretKeyRef:\n"
    "                  name: hf-token\n"
    "                  key: hf-token\n"
)


class RecommendError(ValueError):
    """Raised on an invalid request or an unusable catalog entry."""


def _require_fields(value: Any, fields: tuple, where: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise RecommendError(f"{where}: expected an object, got {type(value).__name__}")
    missing = [f for f in fields if f not in value]
    extra = sorted(set(value) - set(fields))
    if missing or extra:
        raise RecommendError(f"{where}: missing fields {missing}, unexpected fields {extra}")
    return value


def _require_str(value: Any, pattern: "Optional[re.Pattern[str]]", where: str) -> None:
    if not isinstance(value, str) or not value or (pattern is not None and not pattern.fullmatch(value)):
        raise RecommendError(f"{where}: unsafe or missing value {value!r}")


def _require_list(value: Any, where: str, *, non_empty: bool = False) -> List[Any]:
    if not isinstance(value, list) or (non_empty and not value):
        raise RecommendError(f"{where}: expected a{' non-empty' if non_empty else ''} list, got {value!r}")
    return value


def validate_catalog(catalog: Any) -> None:
    """Raise RecommendError, naming the offending field, unless ``catalog`` fits the contract."""
    _require_fields(catalog, CATALOG_FIELDS, "catalog")
    if catalog["schema_version"] != CATALOG_SCHEMA_VERSION:
        raise RecommendError(
            f"catalog has schema_version {catalog['schema_version']!r}; this script reads {CATALOG_SCHEMA_VERSION!r}"
        )

    source = _require_fields(catalog["source"], SOURCE_FIELDS, "source")
    _require_str(source["manifest_date"], None, "source.manifest_date")
    if source["registry"] is not None:
        _require_str(source["registry"], SAFE_TOKEN, "source.registry")
    for i, skipped in enumerate(_require_list(source["skipped"], "source.skipped")):
        where = f"source.skipped[{i}]"
        _require_fields(skipped, SKIPPED_FIELDS, where)
        _require_str(skipped["image"], SAFE_IMAGE, f"{where}.image")
        if skipped["aim_id"] is not None:
            _require_str(skipped["aim_id"], SAFE_MODEL, f"{where}.aim_id")
        _require_str(skipped["reason"], None, f"{where}.reason")

    for i, aim in enumerate(_require_list(catalog["aims"], "aims", non_empty=True)):
        where = f"aims[{i}]"
        _require_fields(aim, AIM_FIELDS, where)
        _require_str(aim["aim_id"], SAFE_MODEL, f"{where}.aim_id")
        _require_str(aim["image"], SAFE_IMAGE, f"{where}.image")
        _require_str(aim["digest"], SAFE_DIGEST, f"{where}.digest")
        if not isinstance(aim["hf_token_required"], bool):
            raise RecommendError(f"{where}.hf_token_required: expected true or false, got {aim['hf_token_required']!r}")
        for j, profile in enumerate(_require_list(aim["profiles"], f"{where}.profiles", non_empty=True)):
            pwhere = f"{where}.profiles[{j}]"
            _require_fields(profile, PROFILE_FIELDS, pwhere)
            for field, pattern in _PROFILE_PATTERNS.items():
                _require_str(profile[field], pattern, f"{pwhere}.{field}")
            count = profile["accelerator_count"]
            if not isinstance(count, int) or isinstance(count, bool) or count < 1:
                raise RecommendError(f"{pwhere}.accelerator_count: expected a positive integer, got {count!r}")


def _eq(a: Optional[str], b: Optional[str]) -> bool:
    """Case-insensitive equality for string fields."""
    return str(a).casefold() == str(b).casefold()


def entries(catalog: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten the per-AIM catalog into one entry per profile."""
    flat: List[Dict[str, Any]] = []
    for aim in catalog.get("aims", []):
        for profile in aim.get("profiles", []):
            flat.append(
                {
                    "aim_id": aim.get("aim_id"),
                    "image": aim.get("image"),
                    "hf_token_required": bool(aim.get("hf_token_required")),
                    **profile,
                }
            )
    return flat


def describe(entry: Dict[str, Any]) -> str:
    """One-line description that says what the profile's type promises."""
    target = f"{entry.get('metric')} on {entry.get('accelerator_model')}, {entry.get('precision')}"
    kind = entry.get("type")
    if kind == "optimized":
        return f"Optimized for {target}"
    if kind == "preview":
        return f"Preview profile for {target}: performance-tuned, but below what an optimized profile reaches"
    if kind == "unoptimized":
        return f"Unoptimized profile for {target}: runs, but is not performance-tuned for this GPU"
    return f"Profile for {target}"


def _sort_key(entry: Dict[str, Any]) -> tuple:
    return (
        _TYPE_ORDER.get(str(entry.get("type")), len(_TYPE_ORDER)),
        str(entry.get("aim_id")).casefold(),
        str(entry.get("accelerator_model")),
        entry.get("accelerator_count") or 0,
        str(entry.get("metric")),
        str(entry.get("profile_id")),
    )


def _matching_entries(
    catalog: Dict[str, Any],
    aim_id: Optional[str],
    accelerator_model: Optional[str],
    accelerator_count: Optional[int],
    metric: Optional[str],
) -> List[Dict[str, Any]]:
    """Catalog entries that pass every supplied filter; nothing is rendered."""
    matched = []
    for entry in entries(catalog):
        if aim_id and not _eq(entry.get("aim_id"), aim_id):
            continue
        if accelerator_model and not _eq(entry.get("accelerator_model"), accelerator_model):
            continue
        if accelerator_count is not None and (entry.get("accelerator_count") or 0) > accelerator_count:
            continue
        if metric and not _eq(entry.get("metric"), metric):
            continue
        matched.append(entry)
    return matched


def recommend(
    catalog: Dict[str, Any],
    aim_id: Optional[str] = None,
    accelerator_model: Optional[str] = None,
    accelerator_count: Optional[int] = None,
    metric: Optional[str] = None,
) -> Dict[str, Any]:
    """Filter the catalog by the supplied params and return the response contract."""
    if not aim_id and not accelerator_model:
        raise RecommendError("at least one of aim_id or accelerator_model is required")

    matched = _matching_entries(catalog, aim_id, accelerator_model, accelerator_count, metric)

    recommendations = []
    for entry in sorted(matched, key=_sort_key):
        rec = {k: entry.get(k) for k in _RESPONSE_FIELDS if k not in ("command", "description")}
        rec["command"] = render("docker", entry)
        rec["description"] = describe(entry)
        recommendations.append(rec)

    return {
        "schema_version": SCHEMA_VERSION,
        "catalog": catalog.get("source", {}),
        "query": {
            "aim_id": aim_id,
            "accelerator_model": accelerator_model,
            "accelerator_count": accelerator_count,
            "metric": metric,
        },
        "recommendations": recommendations,
    }


def list_aims(
    catalog: Dict[str, Any],
    aim_id: Optional[str] = None,
    accelerator_model: Optional[str] = None,
    accelerator_count: Optional[int] = None,
    metric: Optional[str] = None,
) -> Dict[str, Any]:
    """One row per matching AIM, for overview questions such as "which AIMs run on MI325X".

    The full response repeats a command and a description per profile, which for an
    accelerator-only query is about half the catalog; a row summarizes an AIM's matching profiles.
    """
    if not aim_id and not accelerator_model:
        raise RecommendError("at least one of aim_id or accelerator_model is required")
    rows: Dict[str, Dict[str, Any]] = {}
    for entry in sorted(
        _matching_entries(catalog, aim_id, accelerator_model, accelerator_count, metric), key=_sort_key
    ):
        row = rows.setdefault(
            entry["aim_id"],
            {
                "aim_id": entry["aim_id"],
                "image": entry["image"],
                "hf_token_required": entry["hf_token_required"],
                "best_type": entry["type"],
                "accelerator_models": [],
                "min_accelerator_count": entry["accelerator_count"],
                "metrics": [],
            },
        )
        if entry["accelerator_model"] not in row["accelerator_models"]:
            row["accelerator_models"].append(entry["accelerator_model"])
        if entry["metric"] not in row["metrics"]:
            row["metrics"].append(entry["metric"])
        row["min_accelerator_count"] = min(row["min_accelerator_count"], entry["accelerator_count"])
    for row in rows.values():
        row["accelerator_models"].sort()
        row["metrics"].sort()
    return {
        "schema_version": SCHEMA_VERSION,
        "catalog": catalog.get("source", {}),
        "query": {
            "aim_id": aim_id,
            "accelerator_model": accelerator_model,
            "accelerator_count": accelerator_count,
            "metric": metric,
        },
        "aims": list(rows.values()),
    }


def _dumps_one_row_per_line(result: Dict[str, Any], rows_key: str) -> str:
    """Indented JSON with each item of ``result[rows_key]`` on one line, to keep listings short."""
    head = json.dumps({k: v for k, v in result.items() if k != rows_key}, indent=2)
    rows = ",\n".join("    " + json.dumps(row) for row in result[rows_key])
    body = f"[\n{rows}\n  ]" if rows else "[]"
    return f'{head[:-2]},\n  "{rows_key}": {body}\n}}'


def list_values(catalog: Dict[str, Any]) -> Dict[str, Any]:
    """Valid values for each query field, plus where the catalog came from."""
    flat = entries(catalog)
    return {
        "catalog": catalog.get("source", {}),
        "values": {
            "aim_id": sorted({e["aim_id"] for e in flat}, key=str.casefold),
            "accelerator_model": sorted({e["accelerator_model"] for e in flat}),
            "accelerator_count": sorted({e["accelerator_count"] for e in flat}),
            "metric": sorted({e["metric"] for e in flat}),
            "type": sorted({e["type"] for e in flat}, key=lambda t: _TYPE_ORDER.get(t, len(_TYPE_ORDER))),
        },
    }


def _note_unknown(catalog: Dict[str, Any], aim_id: Optional[str], accelerator_model: Optional[str]) -> None:
    values = list_values(catalog)["values"]
    for field, value in (("aim_id", aim_id), ("accelerator_model", accelerator_model)):
        if value and not any(_eq(value, v) for v in values[field]):
            print(
                f"note: no {field} '{value}' in the catalog; run --list-values for valid values",
                file=sys.stderr,
            )
    for skipped in catalog.get("source", {}).get("skipped", []):
        if aim_id and skipped.get("aim_id") and _eq(skipped["aim_id"], aim_id):
            print(
                f"note: an AIM image exists for '{aim_id}' ({skipped.get('image')}), but the catalog skips it: "
                f"{skipped.get('reason')}",
                file=sys.stderr,
            )


def _note_too_few_gpus(catalog: Dict[str, Any], args: argparse.Namespace) -> None:
    without_count = _matching_entries(catalog, args.aim_id, args.accelerator_model, None, args.metric)
    counts = [e["accelerator_count"] for e in without_count if isinstance(e.get("accelerator_count"), int)]
    if counts:
        print(
            f"note: every match needs more than {args.accelerator_count} GPUs; the smallest needs {min(counts)}",
            file=sys.stderr,
        )


# Max length for a k8s resource name. Service names follow RFC-1035 (≤63 chars,
# start with a letter), the strictest of the relevant limits — so target that.
_K8S_NAME_MAX = 63

# Explicit ASCII allow-set for RFC-1035 names (str.isalnum() also matches
# non-ASCII letters/digits, which are not valid here).
_DNS1123_ALLOWED = set(string.ascii_lowercase + string.digits + "-")


def _dns1123(value: str) -> str:
    """Lower-case and replace any non-[a-z0-9-] char with '-'; collapse and trim.

    Restrict to ASCII a-z/0-9 explicitly — str.isalnum() is True for many
    non-ASCII letters/digits, which would leak invalid characters into the
    RFC-1035 k8s name.
    """
    out = "".join(c if c in _DNS1123_ALLOWED else "-" for c in value.lower())
    while "--" in out:
        out = out.replace("--", "-")
    return out.strip("-")


def _k8s_name(image: str, profile_id: str) -> str:
    """Derive a unique, valid k8s resource name from the image repo + profile.

    Including the profile_id (which encodes accelerator/precision/tp/metric)
    keeps names distinct across recommendations of the same model, so applying
    two profiles doesn't overwrite one another's Deployment/Service.

    Must satisfy RFC-1035 (Service names): ≤63 chars, lower alphanumerics and
    '-', start with a letter, end with an alphanumeric. When the full name would
    exceed the limit, truncate the readable prefix and append a short hash of the
    full name so uniqueness is preserved.
    """
    repo = _dns1123(image.split(":", 1)[0].rsplit("/", 1)[-1])
    profile = _dns1123(profile_id)
    full = f"{repo}-{profile}".strip("-") or "aim-app"

    if len(full) > _K8S_NAME_MAX:
        digest = hashlib.sha1(full.encode()).hexdigest()[:8]
        keep = _K8S_NAME_MAX - len(digest) - 1  # room for "-<digest>"
        full = f"{full[:keep].strip('-')}-{digest}"

    # RFC-1035: must start with a letter. Repo names always start with "aim",
    # but guard anyway in case of an unusual image.
    if not full[:1].isalpha():
        full = f"aim-{full}"[:_K8S_NAME_MAX].strip("-")
    return full


# Host-RAM sizing. Host RAM consumed during model load tracks the model's
# on-device footprint, not just the worker count: the bigger the weights (and
# KV), the more host-side staging buffers + mmap page-cache the load pipeline
# touches. A deployment's footprint is well-approximated by the VRAM it spans =
# gpu_count * per-GPU VRAM, so we size host memory as a fraction of that.
#
# Empirically (GLM-4.7 fp8, tp2 on MI300X): 64Gi OOM-killed during load, 256Gi
# loaded cleanly. With MI300X = 192Gi/GPU that's ~0.67x total VRAM. We use a
# round 128Gi/GPU (256Gi at tp2) which matches what worked and is comfortable on
# AIM nodes (~2.2Ti RAM). A flat 16Gi — the original bug — OOMs anything large.
#
# Per-GPU VRAM isn't in the catalog, so we use a conservative constant that
# covers the largest current AIM accelerators.
_MEM_GI_PER_GPU = 128
# /dev/shm (tmpfs) backs NCCL/IPC across tensor-parallel workers and counts
# against the memory limit; scale it with GPU count.
_DSHM_GI_PER_GPU = 16


def deployment_spec(entry: Dict[str, Any]) -> Dict[str, str]:
    """Every value a deployment template may use, validated once for all targets.

    Host memory is sized as a per-GPU multiple that approximates a fraction of
    the deployment's total VRAM footprint (where load-time host RAM lives) —
    see the constants above for the empirical calibration.
    """
    image, profile_id = entry.get("image"), entry.get("profile_id")
    if not isinstance(image, str) or not SAFE_IMAGE.fullmatch(image):
        raise RecommendError(f"unsafe or missing image: {image!r}")
    if not isinstance(profile_id, str) or not SAFE_TOKEN.fullmatch(profile_id):
        raise RecommendError(f"unsafe or missing profile_id: {profile_id!r}")
    gpu_count = entry.get("accelerator_count")
    if not isinstance(gpu_count, int) or isinstance(gpu_count, bool) or gpu_count < 1:
        raise RecommendError(f"invalid accelerator_count: {gpu_count!r}")

    memory_gi = _MEM_GI_PER_GPU * gpu_count
    shm_gi = _DSHM_GI_PER_GPU * gpu_count
    hf_token = bool(entry.get("hf_token_required"))
    return {
        "name": _k8s_name(image, profile_id),
        "image": image,
        "profile_id": profile_id,
        "gpu_count": str(gpu_count),
        "memory": f"{memory_gi}Gi",
        "dshm": f"{shm_gi}Gi",
        "shm_size": f"{shm_gi}g",
        "hf_token_env": "-e HF_TOKEN=<YOUR_HUGGINGFACE_TOKEN>" if hf_token else "",
        "hf_token_block": _HF_TOKEN_BLOCK if hf_token else "",
    }


@functools.lru_cache(maxsize=None)
def _template(target: str) -> str:
    return _TEMPLATES[target].read_text()


def _fill(template: str, values: Dict[str, str]) -> str:
    def value(match: "re.Match[str]") -> str:
        if match.group(1) not in values:
            raise RecommendError(f"template placeholder {match.group(0)} has no value")
        return values[match.group(1)]

    filled = _PLACEHOLDER.sub(value, template)
    if "{" in filled or "}" in filled:
        raise RecommendError("template has an unmatched brace left after filling")
    return filled


def render(target: str, entry: Dict[str, Any]) -> str:
    """Render the ``target`` template ("docker" or "k8s") for one catalog entry or recommendation.

    Both targets pin the same AIM_PROFILE_ID and size shared memory the same way, because both
    are filled from one ``deployment_spec``.
    """
    text = _fill(_template(target), deployment_spec(entry))
    if target == "docker":
        lines = (line.strip() for line in text.splitlines() if not line.lstrip().startswith("#"))
        return " ".join(line for line in lines if line)
    return text


def load_catalog(path: Path) -> Dict[str, Any]:
    """Read the catalog file and validate it against the contract."""
    try:
        catalog = json.loads(path.read_text())
    except OSError as exc:
        raise RecommendError(f"cannot read catalog {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RecommendError(f"catalog {path} is not valid JSON: {exc}") from exc
    try:
        validate_catalog(catalog)
    except RecommendError as exc:
        raise RecommendError(f"catalog {path} is invalid: {exc}") from exc
    return catalog


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Recommend AIM deployments from the packaged catalog.")
    parser.add_argument("--catalog", type=Path, default=_DEFAULT_CATALOG, help="Path to aim_catalog.json")
    parser.add_argument(
        "--list-values",
        action="store_true",
        help="Print the valid value for each query field and the catalog's source, then exit",
    )
    parser.add_argument("--aim-id", default=None, help="Canonical model name, e.g. zai-org/GLM-4.7")
    parser.add_argument("--accelerator-model", default=None, help="e.g. MI325X")
    parser.add_argument(
        "--accelerator-count",
        type=int,
        default=None,
        help="GPUs available to the container; returns profiles that need at most this many",
    )
    parser.add_argument("--metric", default=None, choices=["latency", "throughput"], help="Optimization target")
    parser.add_argument(
        "--format",
        default="json",
        choices=["json", "list", "k8s"],
        help="json (default) returns the full response; list returns one row per matching AIM, for "
        "overview questions; k8s renders a Deployment+Service manifest for the single matched recommendation",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        catalog = load_catalog(args.catalog)
        if args.list_values:
            print(json.dumps(list_values(catalog), indent=2))
            return 0
        result = recommend(
            catalog,
            aim_id=args.aim_id,
            accelerator_model=args.accelerator_model,
            accelerator_count=args.accelerator_count,
            metric=args.metric,
        )
    except RecommendError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    recs = result["recommendations"]
    if args.format == "list":
        listing = list_aims(
            catalog,
            aim_id=args.aim_id,
            accelerator_model=args.accelerator_model,
            accelerator_count=args.accelerator_count,
            metric=args.metric,
        )
        print(_dumps_one_row_per_line(listing, "aims"))
        recs = listing["aims"]
        if not recs:
            _note_unknown(catalog, args.aim_id, args.accelerator_model)
            if args.accelerator_count is not None:
                _note_too_few_gpus(catalog, args)
        return 0
    if not recs:
        _note_unknown(catalog, args.aim_id, args.accelerator_model)
        if args.accelerator_count is not None:
            _note_too_few_gpus(catalog, args)

    if args.format == "k8s":
        if not recs:
            print("error: no matching recommendation to render", file=sys.stderr)
            return 2
        if len(recs) > 1:
            print(
                f"error: {len(recs)} recommendations matched; narrow with --metric "
                "and/or --accelerator-model/--accelerator-count to select one for k8s rendering",
                file=sys.stderr,
            )
            return 2
        try:
            print(render("k8s", recs[0]))
        except RecommendError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return 0

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
