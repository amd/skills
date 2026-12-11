# Step 7 case: Model / numerics NaN

Read from `step7-rootcause.md` when `<NAN_ORIGIN>` = `model`.

**Model / numerics NaN** (`<NAN_ORIGIN>` = `model`) -- the op is correct; the question is
why the model hands it operands whose true result is not finite. Usually deterministic,
1-2 iterations of 1-GPU jobs of seconds plus reading. In order:

1. **The arithmetic, on the recorded operands**: which elements go non-finite and the
   operand values that make them (`|x|` above the dtype max into an `exp`, a zero
   denominator, a constant row into a normalisation). Start from `capsule_info.py`'s `rows`
   line (the operand's all-zero / non-finite rows, and when the chain recorded them the
   indices that selected those rows and the op's scalar arguments); 5N's
   candidate for a native reproducer.
   **Experiments: `scripts/capsule_operands.py`, never a hand torch.load** -- the capsule
   stores tensors flat (`args[i]["base"]`, pool keys) and a hand script found neither the
   input nor the embedding table (2026-11-20): `c = load(<pt>, device="cuda")`; `c.arg("epsilon")`,
   `c.arg("input")`, `c.chain[i].args` (the embedding's table and ids), `c.func(...)` re-runs
   the op with one factor changed (item 3).
2. **Where those values come from**: walk the capsule's chain (`capsule_info.py`) back to
   its roots, then map each root to the model -- the module and frames the capsule names
   (`frames`), its source and config, read statically (`find_capture_points.py` windows,
   `grep`): the config value (`eps`, a scale, a dtype), the parameter (an uninitialised or
   zeroed row), the input (an id outside the trained range), the code path (a missing
   mask or clamp).
3. **The conditions, each necessary?** Every factor gets its own causal experiment on the
   reproducer: change that one factor, keep the rest -- e.g. a config value to its usual
   setting, a degenerate parameter to a trained-like one, an unusual input to a typical
   one -- and the NaN must go, and come
   back when undone (a native candidate: its 5N removals already are these rows; a capsule:
   a script that rebuilds the op's inputs from the capsule with the one change). Two
   independent conditions that are each harmless alone are both the root cause: name both.
4. **The trigger in the model**: why the model reaches those values at the rate it NaNs
   (e.g. one request in N carries an unusual input), from the run script,
   the data, the request pattern -- read, not re-run.

`ROOT_CAUSE.md`'s *where* is then the model source / config line(s), the *mechanism* the
arithmetic, the *causal evidence* the per-factor experiments of item 3.

## Step 8: fixing a model / numerics root cause

Fix the model (source, config, input
handling) at the line(s) `ROOT_CAUSE.md` names, one change per necessary condition, each alone a
fix -- the trigger counts as one (the input the model should reject or clamp where it enters); say which is real, which defence in depth (constant restored, inputs rejected at the boundary,
parameters initialised, scale / dtype keeping the reduction in range). No symptom mask. Diff a
copy (`<ARTIFACT_DIR>/fix/patch/`), never the user's tree. Reproducer like step 7's per-factor experiment (capsule operands / 5N candidate: `NAN` without,
`CLEAN` with, = fp64 reference of the fixed computation), then model (3b).
