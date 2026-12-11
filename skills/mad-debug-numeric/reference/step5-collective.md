# Step 5: a COLLECTIVE G1 (read when the job's G1 is `COLLECTIVE`)

A **`COLLECTIVE`** G1 (a
synchronous collective made the NaN on every member rank, `step4-distributed.md` *Synchronous
collectives*) has no ladder: its 5b is the collective replay -- read
`replay/G1/collective.*.out` (the `VERDICT` / `NARROW_INTERMEDIATE?` lines and `LADDER_RESULT=`), not a
`summary.txt`; concurrency and 5a-load do not apply (one torchrun over the member ranks' GPUs).

**A COLLECTIVE G1 whose collective replay is `NOT_REPRODUCED`** goes straight to 5N
too: `step5-pressure.md`'s co-tenant and leftover-memory tests replay single-op capsules and cannot reach a
framework's spawned TP workers -- ledger them as not applicable, and check whether the captured call is the
model's NaN at all (its request / step against the controls' NaN point: 2026-11-23, a request-0 all-reduce
capture in a run whose controls NaN'd at request 9).
