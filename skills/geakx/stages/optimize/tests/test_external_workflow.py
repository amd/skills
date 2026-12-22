# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The V4 adapter resolves the prepared external checkout from the worker's own work root."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

OPTIMIZE = Path(__file__).resolve().parents[1]
REPO = OPTIMIZE.parents[2]


class ExternalWorkflowTest(unittest.TestCase):
    def test_worker_uses_the_omni_checkout(self):
        with tempfile.TemporaryDirectory(prefix="external workflow ") as directory:
            root = Path(directory)
            task = root / "kernel task"
            task.mkdir()
            prompt = root / "prompt.txt"
            env = dict(os.environ, GEAK_ROOT=str(REPO), WORK_ROOT=str(root),
                       PROMPT_OUT=str(prompt), TASK_DIR=str(task), K="test", KERNEL_SRC="mod.py",
                       RUN_DIR=str(task), EVAL_DIR=str(task), ATTEMPT_CAP="45")
            cmd = ["bash", str(OPTIMIZE / "geak-kernel-workflow/prompt.sh")]
            missing = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertFalse(prompt.exists())

            entry = root / "tools/geak-v4/kernel_workflow/kernel_workflow.js"
            entry.parent.mkdir(parents=True)
            entry.touch()
            subprocess.run(cmd, env=env, check=True, capture_output=True)
            handoff = prompt.read_text()
            self.assertIn(str(entry), handoff)
            self.assertIn(str(REPO / "omni/kernel-workflow/SKILL.md"), handoff)
            self.assertIn(str(task), handoff)
