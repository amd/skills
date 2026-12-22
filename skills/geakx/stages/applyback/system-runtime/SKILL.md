---
name: system-runtime
description: Integrate a declared serving candidate into an isolated runtime and record what actually loaded, before handing its system identity and evidence to evaluation.
---

# Integrate a system candidate

Read the [invocation contract](../../CONTRACT.md#direct-module-calls). Use the candidate,
parent identity, native launch/build path and permitted resources named in the plan.
Keep the accepted system and its recovery artifacts intact. Apply source, build or
configuration changes to a separate runtime. When activation needs launch changes, use
the native server launcher's overrides or edit a candidate copy of that script. Declare
the relevant argv/environment changes up front and keep the benchmark client fixed.
Apply a bundle's source, switch and weight-transform parts together and show each took effect.

For a derived image, retain its base digest, build inputs and resulting image identity.
Check each arm's effective worker settings against its own recipe and verify the other
matched settings. Exercise the changed path before scoring, including ordinary fallback
for mixed widths. For a whole-layer single-kernel claim, count device launches across the
complete layer on participating ranks, including collectives. Hand the native proof to
Evaluate's `native_validation` when that format supports it.
A kernel overlay still uses [overlay-ab's integration checks](../overlay-ab/SKILL.md);
calling this module does not replace frozen-task or source-identity verification.

Return `REPORT.md`, the runtime/candidate identity, launch details and effect evidence,
or a blocker with the failed evidence preserved. Remove measurement-affecting probes
before handing the runtime to [Evaluate](../../evaluate/native-e2e/SKILL.md). Stop only
owned work within the task's permissions. This module claims integration, not a speedup.
