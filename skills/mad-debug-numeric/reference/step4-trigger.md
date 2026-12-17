# Step 4: a TRIGGER (step 1 ledgered a load note)

**With a TRIGGER** (step 1 ledgered a load note): add the co-tenant to the first
capture-to-reproducer submit (`step4-run.md`), so G1's 5b and package run beside the load instead of ending `NOT_SET_UP`
solo -- `CAPSULE_COTENANT='python3 -m transformer_hog --mode full
--procs <capture's processes per GPU - 1> <the model's sizes>'` -- the sizes from the model
source's config as `transformer_hog.py`'s flags `--hidden --inter --heads --kv-heads --head-dim
--layers --vocab --seq --batch --qkv-bias --tf32 --dtype` (`--head-dim` = hidden / heads when the
config has none; seq and batch from the run script, not the config:
`find_capture_points.py` or a grep of the config, not the hog's defaults) (a decoder
transformer; `step5-pressure.md` 5d for the sizes and other models) and
`CAPSULE_MODE=op`; a shapes-only capsule also needs `CAPSULE_EXTRA_ARGS=--synthesize`.
**A co-tenant replaces the copies**: with `CAPSULE_COTENANT` set the ladder runs ONE copy per
GPU beside the load (`concurrency 1` in its result is right, not a bug) -- the load is the
contention. Ledger that the solo case was not run. The 2026-11-06 qwen run (TRIGGER ledgered,
solo 5b first): solo `NOT_SET_UP`, then a 5d sweep and a repackage before the
co-tenant reproducer -- ~25 min that this saves.
