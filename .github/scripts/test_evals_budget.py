#!/usr/bin/env -S uv run --quiet
# /// script
# requires-python = ">=3.10"
# dependencies = ["pyyaml>=6.0"]
# ///
"""Tests for the evals budget. No network, no tokens.

    uv run .github/scripts/test_evals_budget.py

The budget decides whether a pull request grades one skill or the whole
catalog. Reading a real edit as cosmetic undercounts and runs up a bill nobody
approved; reading a cosmetic edit as real overcounts and asks for a label. The
cases that decide which way it reads are pinned here.
"""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import evals_budget as budget  # noqa: E402
import yaml  # noqa: E402

WORKFLOW = ".github/workflows/evals.yml"
REAL_WORKFLOW = (SCRIPTS_DIR.parent / "workflows" / "evals.yml").read_text(encoding="utf-8")

SAMPLE = """\
# header comment
name: evals
on:
  pull_request:
    paths: ["skills/**"]
jobs:
  budget:
    steps:
      - run: |
          # a shell comment
          echo hi
        env:
          LIMIT: 10
"""


class SameConfig(unittest.TestCase):
    def test_yaml_comment_and_blank_line_edits_are_the_same(self):
        after = SAMPLE.replace("# header comment", "# reworded\n\n# and longer")
        after = after.replace("name: evals", "name: evals  # trailing note")
        self.assertTrue(budget.same_config(SAMPLE, after))

    def test_quoting_is_the_same(self):
        self.assertTrue(budget.same_config(SAMPLE, SAMPLE.replace("name: evals", 'name: "evals"')))

    def test_blank_line_inside_run_is_a_change(self):
        after = SAMPLE.replace("# a shell comment\n", "# a shell comment\n\n")
        self.assertFalse(budget.same_config(SAMPLE, after))

    def test_any_sequence_item_can_change(self):
        self.assertFalse(budget.same_config("a: [1, 2, 3]\n", "a: [1, 2, 4]\n"))
        self.assertFalse(budget.same_config("a: [1, 2, 3]\n", "a: [1, 5, 3]\n"))

    def test_shell_comment_inside_run_is_a_change(self):
        after = SAMPLE.replace("# a shell comment", "# a reworded shell comment")
        self.assertFalse(budget.same_config(SAMPLE, after))

    def test_value_edit_is_a_change(self):
        self.assertFalse(budget.same_config(SAMPLE, SAMPLE.replace("LIMIT: 10", "LIMIT: 11")))

    def test_key_reorder_is_a_change(self):
        # Order is compared too: it can only overcount.
        after = SAMPLE.replace("name: evals\non:", "on:").replace("jobs:", "name: evals\njobs:")
        self.assertFalse(budget.same_config(SAMPLE, after))

    def test_values_python_would_call_equal_are_a_change(self):
        # PyYAML is YAML 1.1 and Python's == is loose; GitHub reads each pair
        # differently, so none of these may pass as unchanged.
        for before, after in [
            ("1", "true"), ("0", "false"), ("10", "10.0"), ("yes", "true"),
            ("010", "8"), ('"true"', "true"), ("null", "~"),
        ]:
            with self.subTest(before=before, after=after):
                self.assertFalse(budget.same_config(f"X: {before}\n", f"X: {after}\n"))

    def test_missing_side_is_a_change(self):
        self.assertFalse(budget.same_config(None, SAMPLE))
        self.assertFalse(budget.same_config(SAMPLE, None))

    def test_invalid_yaml_is_a_change(self):
        self.assertFalse(budget.same_config(SAMPLE, SAMPLE + "  bad: [unclosed\n"))
        self.assertFalse(budget.same_config("a: [", "a: ["))

    def test_key_renamed_with_the_same_value_is_a_change(self):
        self.assertFalse(budget.same_config("a: 1\nb: 2\n", "a: 1\nc: 2\n"))

    def test_empty_or_comment_only_side_is_a_change(self):
        self.assertFalse(budget.same_config("", "# just a comment\n"))
        self.assertFalse(budget.same_config("", ""))

    def test_aliases_compare_without_blowing_up(self):
        self.assertFalse(budget.same_config("a: &x [*x]\n", "a: [1]\n"))
        self.assertTrue(budget.same_config("a: &x [*x]\n", "a: &y [*y]  # same loop\n"))
        # Each level doubles the paths through the tree; compared naively,
        # 60 levels would not finish.
        chain = "l0: &a0 [x]\n" + "".join(
            f"l{i}: &a{i} [*a{i - 1}, *a{i - 1}]\n" for i in range(1, 60)
        )
        self.assertTrue(budget.same_config(chain, chain + "# end\n"))
        self.assertFalse(budget.same_config(chain, chain.replace("[x]", "[y]")))

    def test_nesting_too_deep_to_walk_is_a_change(self):
        deep = "a: " + "[" * 2000 + "]" * 2000 + "\n"
        with self.assertRaises(RecursionError):
            budget.yaml.compose(deep, budget.yaml.SafeLoader)
        self.assertFalse(budget.same_config(deep, deep))

    def test_flow_and_block_style_are_the_same(self):
        self.assertTrue(budget.same_config("a: [1, 2]\n", "a:\n  - 1\n  - 2\n"))

    def test_added_duplicate_key_is_a_change(self):
        self.assertFalse(budget.same_config(SAMPLE, SAMPLE + "name: evals\n"))

    def test_real_workflow_comment_edit_is_the_same(self):
        after = REAL_WORKFLOW.replace("name: evals\n", "name: evals\n# an added comment\n", 1)
        self.assertNotEqual(after, REAL_WORKFLOW)
        self.assertTrue(budget.same_config(REAL_WORKFLOW, after))


def plan(**kw):
    args = {
        "event": "pull_request",
        "requested": "both",
        "labels": [],
        "changed": [],
        "infra_path": WORKFLOW,
        "infra_same": False,
        "datasets": 30,
        "limit": 10,
        "gate": "enable_full_evals",
    }
    args.update(kw)
    return budget.plan(**args)


class Plan(unittest.TestCase):
    def test_change_touching_no_skill_runs_as_requested(self):
        # No skill path to match: an empty count, not an error.
        result = plan(changed=["docs/evals.md", "CONTRIBUTING.md"])
        self.assertEqual((result.mode, result.infra_paths, result.message), ("both", WORKFLOW, ""))

    def test_comment_only_workflow_edit_drops_the_infra_path(self):
        result = plan(changed=[WORKFLOW, "docs/evals.md"], infra_same=True)
        self.assertEqual((result.mode, result.infra_paths), ("both", ""))

    def test_real_workflow_edit_is_gated(self):
        result = plan(changed=[WORKFLOW])
        self.assertEqual((result.mode, result.infra_paths), ("routing", WORKFLOW))
        self.assertIn("re-runs every skill", result.message)
        self.assertIn("(limit 10)", result.message)
        self.assertIn("enable_full_evals", result.message)

    def test_label_lets_a_real_edit_run_in_full(self):
        result = plan(changed=[WORKFLOW], labels=["enable_full_evals"])
        self.assertEqual((result.mode, result.infra_paths), ("both", WORKFLOW))

    def test_label_does_not_restore_a_dropped_infra_path(self):
        result = plan(changed=[WORKFLOW], infra_same=True, labels=["enable_full_evals"])
        self.assertEqual(result.infra_paths, "")

    def test_many_skills_are_gated_even_with_a_comment_only_edit(self):
        skills = [f"skills/s{i}/SKILL.md" for i in range(11)]
        result = plan(changed=[WORKFLOW, *skills], infra_same=True)
        self.assertEqual((result.mode, result.infra_paths), ("routing", ""))
        self.assertIn("touches 11 skills", result.message)

    def test_file_directly_under_skills_is_not_a_skill(self):
        changed = [f"skills/s{i}/a.md" for i in range(10)] + ["skills/README.md"]
        self.assertEqual(plan(changed=changed).mode, "both")

    def test_deep_paths_outside_skills_are_not_skills(self):
        changed = [f"walkthroughs/w{i}/a.md" for i in range(11)]
        changed += [f"docs/d{i}/b.md" for i in range(11)]
        self.assertEqual(plan(changed=changed).mode, "both")

    def test_skills_at_the_limit_run(self):
        skills = [f"skills/s{i}/a.md" for i in range(10)] + ["skills/s0/b.md"]
        self.assertEqual(plan(changed=skills).mode, "both")

    def test_non_pull_request_events_are_never_gated(self):
        result = plan(event="schedule", requested="references", changed=[WORKFLOW])
        self.assertEqual((result.mode, result.infra_paths, result.message), ("references", WORKFLOW, ""))

    def test_prefix_lookalikes_are_not_skills(self):
        changed = [f"skillsX/s{i}/a.md" for i in range(11)]
        self.assertEqual(plan(changed=changed).mode, "both")

    def test_non_pull_request_events_keep_the_infra_path(self):
        result = plan(event="schedule", requested="references", infra_same=True)
        self.assertEqual((result.mode, result.infra_paths), ("references", WORKFLOW))


class Wiring(unittest.TestCase):
    """The workflow and the script agree on names, or CI breaks where no test runs."""

    def test_step_env_and_outputs_match_the_script(self):
        job = yaml.safe_load(REAL_WORKFLOW)["jobs"]["budget"]
        step = next(s for s in job["steps"] if s.get("id") == "size")
        self.assertEqual(step["run"].strip(), "uv run .github/scripts/evals_budget.py")
        self.assertEqual(
            set(step["env"]),
            {"EVENT", "BASE", "HEAD", "LABELS", "REQUESTED", "INFRA_PATH",
             "BEHAVIORAL_LIMIT", "BEHAVIORAL_GATE"},
        )
        self.assertEqual(step["env"]["INFRA_PATH"], WORKFLOW)
        self.assertEqual(
            job["outputs"],
            {"mode": "${{ steps.size.outputs.mode }}",
             "infra_paths": "${{ steps.size.outputs.infra_paths }}"},
        )
        posts = [s for s in job["steps"] if "MESSAGE" in s.get("env", {})]
        self.assertEqual([s["env"]["MESSAGE"] for s in posts], ["${{ steps.size.outputs.message }}"])
        # merge-base needs the history, and the step needs uv.
        checkout = next(s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout@"))
        self.assertEqual(checkout["with"]["fetch-depth"], 0)
        self.assertTrue(any(s.get("uses", "").startswith("astral-sh/setup-uv@") for s in job["steps"]))
        evals_job = yaml.safe_load(REAL_WORKFLOW)["jobs"]["evals"]
        self.assertIn("budget", [evals_job["needs"]] if isinstance(evals_job["needs"], str) else evals_job["needs"])
        evals = evals_job["with"]
        self.assertEqual(evals["infra_paths"], "${{ needs.budget.outputs.infra_paths }}")
        self.assertEqual(evals["mode"], "${{ needs.budget.outputs.mode }}")


class Main(unittest.TestCase):
    """The script as the workflow runs it, over a real git history."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        self.git("init", "-q", "-b", "main")
        self.write(WORKFLOW, SAMPLE)
        self.write("docs/evals.md", "docs\n")
        for i in range(3):
            self.write(f"skills/s{i}/evals/evals.json", "{}\n")
        # No evals.json: the infra-path count ("all 3") must skip it.
        self.write("skills/no-dataset/SKILL.md", "x\n")
        self.base = self.commit("base")

    def tearDown(self):
        self.tmp.cleanup()

    def git(self, *args):
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com",
             "-c", "commit.gpgsign=false", "-c", "core.quotePath=true",
             "-c", "diff.renames=true", *args],
            cwd=self.repo, check=True, capture_output=True, text=True,
        ).stdout.strip()

    def write(self, path, text):
        target = self.repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    def commit(self, message):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD")

    def run_main(self, head, labels="", event="pull_request", requested="both", summary_env=True):
        """Run main() as the workflow does; return its outputs and summary."""
        out, summary = self.repo / "out.txt", self.repo / "summary.md"
        # Earlier steps write to the same files; they must survive.
        out.write_text("earlier=1\n")
        summary.write_text("earlier\n")
        env = {
            "EVENT": event, "BASE": self.base, "HEAD": head, "LABELS": labels,
            "REQUESTED": requested, "INFRA_PATH": WORKFLOW, "BEHAVIORAL_LIMIT": "2",
            "BEHAVIORAL_GATE": "enable_full_evals", "GITHUB_OUTPUT": str(out),
        }
        if summary_env:
            env["GITHUB_STEP_SUMMARY"] = str(summary)
        cwd, saved = os.getcwd(), dict(os.environ)
        os.environ.pop("GITHUB_STEP_SUMMARY", None)
        os.environ.update(env)
        os.chdir(self.repo)
        # Captured, or the ::warning line would annotate every validate run.
        self.stdout = io.StringIO()
        try:
            with contextlib.redirect_stdout(self.stdout):
                self.assertEqual(budget.main(), 0)
        finally:
            os.chdir(cwd)
            os.environ.clear()
            os.environ.update(saved)
        lines = out.read_text().splitlines()
        self.assertEqual(lines[0], "earlier=1")
        self.summary = summary.read_text()
        self.assertTrue(self.summary.startswith("earlier\n"))
        self.summary = self.summary.removeprefix("earlier\n")
        return dict(line.split("=", 1) for line in lines[1:])

    def test_comment_only_edit(self):
        self.write(WORKFLOW, "# reworded\n" + SAMPLE)
        outputs = self.run_main(self.commit("comment"))
        self.assertEqual(outputs, {"mode": "both", "infra_paths": ""})
        self.assertIn("not treated as an infra path", self.summary)
        self.assertEqual(self.stdout.getvalue(), "")

    def test_real_edit(self):
        self.write(WORKFLOW, SAMPLE.replace("LIMIT: 10", "LIMIT: 11"))
        outputs = self.run_main(self.commit("real"))
        self.assertEqual((outputs["mode"], outputs["infra_paths"]), ("routing", WORKFLOW))
        self.assertIn("all 3", outputs["message"])
        self.assertIn(outputs["message"], self.summary)
        self.assertIn("::warning title=Behavioral evals skipped::", self.stdout.getvalue())

    def test_labels_are_read_from_the_comma_separated_list(self):
        self.write(WORKFLOW, SAMPLE.replace("LIMIT: 10", "LIMIT: 11"))
        head = self.commit("real")
        outputs = self.run_main(head, labels="needs review,enable_full_evals")
        self.assertEqual((outputs["mode"], outputs["infra_paths"]), ("both", WORKFLOW))
        outputs = self.run_main(head, labels="enable_full_evals_please")
        self.assertEqual(outputs["mode"], "routing")

    def test_schedule_keeps_the_infra_path_and_reads_no_diff(self):
        outputs = self.run_main("", event="schedule")
        self.assertEqual(outputs, {"mode": "both", "infra_paths": WORKFLOW})

    def test_skills_the_base_changed_after_the_fork_are_not_counted(self):
        self.git("switch", "-q", "-c", "topic")
        self.write("skills/s0/SKILL.md", "edit\n")
        head = self.commit("one skill")
        self.git("switch", "-q", "main")
        for i in range(1, 6):
            self.write(f"skills/s{i}/SKILL.md", "edit\n")
        self.base = self.commit("base moved")
        self.assertEqual(self.run_main(head)["mode"], "both")

    def test_unrelated_history_counts_everything_and_trusts_nothing(self):
        self.git("switch", "-q", "--orphan", "stranger")
        self.write(WORKFLOW, "# reworded\n" + SAMPLE)
        for i in range(3):
            self.write(f"skills/s{i}/evals/evals.json", "{}\n")
        outputs = self.run_main(self.commit("orphan"))
        self.assertEqual(outputs["infra_paths"], WORKFLOW)
        self.assertEqual(outputs["mode"], "routing")

    def test_requested_mode_is_passed_through(self):
        self.write("docs/evals.md", "more docs\n")
        outputs = self.run_main(self.commit("docs"), requested="behavioral")
        self.assertEqual(outputs["mode"], "behavioral")

    def test_runs_without_a_step_summary(self):
        self.write(WORKFLOW, "# reworded\n" + SAMPLE)
        outputs = self.run_main(self.commit("comment"), summary_env=False)
        self.assertEqual(outputs["infra_paths"], "")

    def test_both_summary_lines_are_written(self):
        self.write(WORKFLOW, "# reworded\n" + SAMPLE)
        for i in range(3, 6):
            self.write(f"skills/s{i}/SKILL.md", "new\n")
        self.run_main(self.commit("comment and skills"))
        lines = self.summary.splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("not treated as an infra path", lines[0])
        self.assertIn("touches 3 skills", lines[1])
        self.assertTrue(self.summary.endswith("\n"))

    def test_non_ascii_skill_names_are_counted(self):
        for name in ("é", "ü", "ø"):
            self.write(f"skills/{name}/SKILL.md", "x\n")
        self.assertEqual(self.run_main(self.commit("accents"))["mode"], "routing")

    def test_non_utf8_skill_name_is_counted_not_fatal(self):
        for name in (b"\xff", b"\xfe", b"\xfd"):
            target = self.repo / "skills" / os.fsdecode(name) / "SKILL.md"
            target.parent.mkdir(parents=True)
            target.write_text("x\n")
        self.assertEqual(self.run_main(self.commit("bytes"))["mode"], "routing")

    def test_a_moved_skill_counts_under_both_names(self):
        self.write("skills/s0/SKILL.md", "body\n" * 20)
        self.base = self.commit("content")
        self.git("mv", "skills/s0", "skills/s9")
        self.write("skills/s1/SKILL.md", "x\n")
        self.assertEqual(self.run_main(self.commit("move"))["mode"], "routing")

    def test_docs_only(self):
        self.write("docs/evals.md", "more docs\n")
        outputs = self.run_main(self.commit("docs"))
        self.assertEqual(outputs, {"mode": "both", "infra_paths": WORKFLOW})
        self.assertEqual(self.summary, "")

    def test_base_moved_on_after_branching(self):
        # Only what the branch did counts: a real edit on the base after the
        # fork must not be charged to a comment-only branch.
        self.git("switch", "-q", "-c", "topic")
        self.write(WORKFLOW, "# reworded\n" + SAMPLE)
        head = self.commit("comment")
        self.git("switch", "-q", "main")
        self.write(WORKFLOW, SAMPLE.replace("LIMIT: 10", "LIMIT: 11"))
        self.base = self.commit("base moved")
        self.assertEqual(self.run_main(head)["infra_paths"], "")


if __name__ == "__main__":
    unittest.main()
