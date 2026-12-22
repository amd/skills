---
name: geak-kernel-workflow
description: Hand a qualified GEAK V5 kernel task to the external Kernel Workflow skill and return its candidate for native verification.
---

# Kernel Workflow adapter

Follow [Kernel Workflow in GEAK Omni](https://github.com/AMD-AGI/GEAK/blob/aa5199f42e2a5f35a9b5f80c45cd316bcce8be46/omni/kernel-workflow/SKILL.md) for the implementation, version and invocation. Before launching the [Optimize scheduler](../README.md#dispatch-and-recovery), set `V4_ROOT="$WORK_ROOT/tools/geak-v4"`, create its parent directory and prepare the checkout as described there. An existing checkout can be linked at that location. Make its real directory visible at the same absolute path to container workers.

Use this directory as the scheduler's skill root. Its `prompt.sh` passes the entire qualified task, declared editable sources, assigned devices, attempt budget and prior handoff to Omni. Pass the selected implementation language and complete logical GPU group. Honor any declared round deadline and stopping parameters within the worker’s outer time limit. Keep the actual upstream arguments with the run evidence. Apply the validated candidate to the task working copy. The shared worker and native task reader own measurement, KEEP/revert, recovery and credit.
