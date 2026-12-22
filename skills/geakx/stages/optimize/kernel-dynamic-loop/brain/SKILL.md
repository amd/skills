---
name: kernel-brain
description: Edit and test kernel candidates in the current agent session, then return the selected source and its native evidence.
---

# Kernel brain

Read the caller's objective and the accepted source. If a current-run score
report is available, match its source and receipt to the worker's records.
Calculate the cost reduction needed for the caller’s target. Group expensive
cases by the implementation path they actually execute. Estimate how much
whole-kernel time removing the suspected work or memory traffic could save.
Use that estimate to choose a design change worth a full measurement.

When the caller supplies a native timing command, use it to compare distinct
implementations on the same measured cases. Check a second set of cases before
promoting a general change. The complete native test owns the suite score.

Reuse a working probe from the previous attempt. Keep its command, the source
it measured, and the case coverage in the handoff. Run related variants together
and read a small table of results. For a marginal change, reverse the order
of candidate and incumbent. Preserve the caller's inputs, update behavior and
replay semantics.

If the measured budget for a path is too small, move to a shared costly path
or change the decomposition. Use the task's supported primitives and libraries
where they fit its numerical and update semantics. Save a runnable partial
implementation, its probe command and one timing before extending it. Combine
compatible edits when they improve different costly cases. Once the remaining
uncertainty is coverage, submit the complete candidate for the worker’s native
test. A direct caller needs that full test before claiming a gain.

## Starting route and continuation

Consult an implementation in the [module catalogue](../README.md#modules) when
it answers the next question. When the caller enables public research, look up
a specific API or hardware question in upstream sources. Record the URL and
which edit it informed. Follow the [call contract](../stages/CONTRACT.md)
for any module route requested by the caller. On continuation, reconcile the
previous handoff with the caller's acceptance record and remaining budget.

Place the selected edits in the source tree the caller will measure. In the
handoff, give the source identity, native receipt and reference used for any
gain. A candidate awaiting the worker's full test is pending. Identify its
verified fallback. The worker owns KEEP, rollback and cold verification.
