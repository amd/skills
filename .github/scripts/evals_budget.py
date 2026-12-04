#!/usr/bin/env -S uv run --quiet
# /// script
# requires-python = ">=3.10"
# dependencies = ["pyyaml>=6.0"]
# ///
"""Size a pull request's behavioral eval run before anything paid starts.

    uv run .github/scripts/evals_budget.py

Run by the `budget` job in .github/workflows/evals.yml, which passes every
input as an environment variable and reads three step outputs back:

  * ``mode`` -- what the reusable workflow should run. A pull request that
    would grade more than ``BEHAVIORAL_LIMIT`` skills behaviorally is cut to
    ``routing`` until a maintainer adds the ``BEHAVIORAL_GATE`` label.
  * ``infra_paths`` -- the infra path to hand skillgauge, or nothing. A change
    to the evals workflow re-runs every skill, but an edit that leaves its
    parsed YAML identical -- YAML comments, blank lines between keys, quoting,
    flow or block style -- cannot move a result, so for that pull request it is
    passed on as an ordinary file. Text inside a ``run:`` script is a YAML
    string, so any edit there, a shell comment or blank line included, still
    counts.
  * ``message`` -- why behavioral evals were skipped, when they were.

The comparison fails closed: a side that is missing or does not parse, a
scalar whose text or type changed, or a mapping reordered or with a key added
counts as a real change. Overcounting costs a label; undercounting costs a
bill.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml


def _same_node(a: yaml.Node, b: yaml.Node, seen: set[tuple[int, int]]) -> bool:
    """Compare two composed YAML trees by tag and exact scalar text, in order.

    Not by constructed value: PyYAML reads YAML 1.1 and Python's `==` is loose,
    so `1` and `true`, `10` and `10.0`, `yes` and `true`, or `010` and `8`
    would all compare equal while GitHub reads each pair differently. A scalar's
    text after unquoting is compared instead, which still ignores comments,
    quoting and layout. Mapping order counts, which can only overcount.

    An alias composes to the node it names, so one node can be reached many
    times, or from inside itself. `seen` compares each pair once: a pair met
    again is either settled or still being compared further up, and in both
    cases the answer comes from that first visit.
    """
    if (id(a), id(b)) in seen:
        return True
    seen.add((id(a), id(b)))
    if type(a) is not type(b) or a.tag != b.tag:
        return False
    if isinstance(a, yaml.ScalarNode):
        return a.value == b.value
    if len(a.value) != len(b.value):
        return False
    if isinstance(a, yaml.SequenceNode):
        return all(_same_node(x, y, seen) for x, y in zip(a.value, b.value))
    return all(
        _same_node(ka, kb, seen) and _same_node(va, vb, seen)
        for (ka, va), (kb, vb) in zip(a.value, b.value)
    )


def same_config(before: str | None, after: str | None) -> bool:
    """True only when both sides exist, hold a document, and are the same tree."""
    if before is None or after is None:
        return False
    # Nesting deeper than Python's stack is no workflow GitHub would run, and
    # composing or walking it raises RecursionError rather than YAMLError.
    try:
        a = yaml.compose(before, yaml.SafeLoader)
        b = yaml.compose(after, yaml.SafeLoader)
        return a is not None and b is not None and _same_node(a, b, set())
    except (yaml.YAMLError, RecursionError):
        return False


@dataclass
class Plan:
    mode: str
    infra_paths: str
    message: str = ""


def plan(
    *,
    event: str,
    requested: str,
    labels: list[str],
    changed: list[str],
    infra_path: str,
    infra_same: bool,
    datasets: int,
    limit: int,
    gate: str,
) -> Plan:
    """Decide the run from what changed. Pure, so the cases can be pinned."""
    if event != "pull_request":
        return Plan(mode=requested, infra_paths=infra_path)

    infra = infra_path
    if infra_path in changed and infra_same:
        infra = ""
        changed = [p for p in changed if p != infra_path]

    if gate in labels:
        return Plan(mode=requested, infra_paths=infra)

    if infra_path in changed:
        count = datasets
        why = f"it changes {infra_path}, which re-runs every skill"
    else:
        # A skill is a directory: `skills/README.md` is not one.
        skills = {p.split("/")[1] for p in changed if p.startswith("skills/") and p.count("/") >= 2}
        count = len(skills)
        why = f"it touches {count} skills"

    if count > limit:
        message = (
            f"Behavioral evals skipped: {why} (limit {limit}). "
            f"Add the '{gate}' label to run all {count}."
        )
        return Plan(mode="routing", infra_paths=infra, message=message)
    return Plan(mode=requested, infra_paths=infra)


def _git(*args: str) -> str:
    return subprocess.run(
        # surrogateescape: a path that is not UTF-8 is still a path to count,
        # not a reason to fail the job.
        ["git", *args], check=True, capture_output=True, encoding="utf-8",
        errors="surrogateescape",
    ).stdout


def _show(rev: str, path: str) -> str | None:
    try:
        return _git("show", f"{rev}:{path}")
    except subprocess.CalledProcessError:
        return None


def main() -> int:
    env = os.environ
    event = env["EVENT"]
    infra_path = env["INFRA_PATH"]
    changed: list[str] = []
    infra_same = False

    if event == "pull_request":
        base, head = env["BASE"], env["HEAD"]
        try:
            fork = _git("merge-base", base, head).strip()
        except subprocess.CalledProcessError:
            # No shared history: nothing to measure the branch from, so take
            # everything that differs and do not trust any of it as cosmetic.
            fork = None
        # -z: git quotes a non-ASCII path otherwise, and it would match no
        # skill. --no-renames: a moved skill counts under both names.
        out = _git("diff", "-z", "--no-renames", "--name-only", fork or base, head)
        changed = [p for p in out.split("\0") if p]
        if fork and infra_path in changed:
            infra_same = same_config(_show(fork, infra_path), _show(head, infra_path))

    result = plan(
        event=event,
        requested=env["REQUESTED"],
        labels=[label for label in env.get("LABELS", "").split(",") if label],
        changed=changed,
        infra_path=infra_path,
        infra_same=infra_same,
        datasets=len(list(Path("skills").glob("*/evals/evals.json"))),
        limit=int(env["BEHAVIORAL_LIMIT"]),
        gate=env["BEHAVIORAL_GATE"],
    )

    summary = []
    if infra_same:
        summary.append(
            f"{infra_path} parses to the same YAML as its base, so it is not "
            "treated as an infra path."
        )
    if result.message:
        print(f"::warning title=Behavioral evals skipped::{result.message}")
        summary.append(result.message)

    with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        out.write(f"mode={result.mode}\n")
        out.write(f"infra_paths={result.infra_paths}\n")
        if result.message:
            out.write(f"message={result.message}\n")
    if summary and env.get("GITHUB_STEP_SUMMARY"):
        with open(env["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as out:
            out.write("\n".join(summary) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
