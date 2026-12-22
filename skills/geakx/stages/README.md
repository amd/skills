# Modules

[Brain](../brain/SKILL.md) chooses a module and then an implementation under the [invocation contract](CONTRACT.md). Each module owns its acceptance criteria.

| Module | Responsibility | Implementations |
| --- | --- | --- |
| [Setup](setup/README.md) | Prepare runtime and resources | [runtime](setup/runtime/SKILL.md) |
| [Baseline](baseline/README.md) | Establish or revalidate a reference | [adopt](baseline/adopt/SKILL.md), [measure](baseline/measure/SKILL.md) |
| [Profile](profile/README.md) | Diagnose the serving bottleneck | [kernel-profile](profile/kernel-profile/SKILL.md): one config's kernels, their source path, served shapes and weights (`kernels.json`) |
| [UT](ut/README.md) | Define and qualify a computation boundary | [kernel-ut](ut/kernel-ut/SKILL.md): writes and qualifies the tasks a `ut_request.json` names ([request contract](ut/kernel-ut/references/request-authoring.md)) |
| [Roofline](roofline/README.md) | Assess bounds and search priority | [kernel-roofline](roofline/kernel-roofline/SKILL.md), [CPU fixture](roofline/stub-roofline/SKILL.md) |
| [Optimize](optimize/README.md) | Produce an isolated candidate | [OOB](optimize/oob/SKILL.md) (default), [Dynamic Kernel Loop](optimize/kernel-dynamic-loop/SKILL.md), [external Kernel Workflow](optimize/geak-kernel-workflow/SKILL.md) |
| [Apply back](applyback/README.md) | Integrate a candidate and prove it took effect | [kernel overlay](applyback/overlay-ab/SKILL.md), [system runtime](applyback/system-runtime/SKILL.md) |
| [Evaluate](evaluate/README.md) | Judge a serving comparison | [native-e2e](evaluate/native-e2e/SKILL.md) |
| [Report](report/README.md) | Explain decisions, calls and parallel work | [HTML timeline](report/html-timeline/SKILL.md) and [example](report/html-timeline/assets/example.html) |
| Ship | Send the admitted best result where it goes, under that place's rules | [KB upload](ship/kb-upload/SKILL.md), [InferenceX upstream reference](ship/inferencex-upstream.md) |

See [profile capture](profile/kernel-profile/references/capture.md), [UT authoring](ut/kernel-ut/references/task-authoring.md), [joint indexer validation](ut/kernel-ut/references/joint-indexer-ut.md) and [roofline folding](roofline/kernel-roofline/references/folding.md).
