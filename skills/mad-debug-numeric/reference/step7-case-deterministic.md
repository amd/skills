# Step 7 case: deterministic, first iteration

Read from `step7-rootcause.md` track (a) when `<NAN_KIND>` = `deterministic` (then the matching case file, if any).

**Deterministic, first iteration:** rebuild the operands *consistently* before
trusting any synthetic result. Synthetic derived operands overflow on their own.
Flash-attention varlen backward:
`scripts/attn_consistent_check.py <capsule> [--layout nozero|short|long]`.
It keeps the capsule's real `cu_seqlens`, recomputes `out`/`lse` with the forward,
compares with an fp32 reference, and correlates the NaN rows with `lse < -88.72`
(the `exp(-lse)` overflow). In 2026-11-07 it named the mechanism in ~10 min. For
other ops, write the same thing: real integer layout, statistics-drawn inputs,
derived operands from the real producer, and a reference.
