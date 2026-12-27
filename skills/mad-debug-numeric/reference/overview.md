# Scope notice and overview (shown only on request)

Print the block below verbatim, **the scope notice first, then the overview table**; never the table without the notice, never a summary or paraphrase in its place. The notice keeps its bullet form; never reflow it into a paragraph.

```markdown
> **⚠️ Scope of this version:**
>
> * **Mini-reproducer focus:** debug-numeric generates a standalone package that
>   triggers the NaN, Inf or wrong value without the model (steps 1-6).
> * **Experimental root-causing and fixing:** steps 7 (root cause) and 8 (fix) run
>   by default within a default time budget (1-4 h each); say so if you want to stop
>   at the reproducer or set your own budget.
> * **PyTorch only:** the model must be a PyTorch program. A JAX, TensorFlow or other
>   non-PyTorch model is detected from your run script and the skill stops there.
> * **AMD Instinct MI300X or newer only:** tested on MI300X/MI325X (gfx942),
>   MI350X/MI355X (gfx950) and MI455X (gfx1250) GPUs. On any other GPU you get a
>   warning, because the skill is likely not to work there.

| step | what it does | optional? |
|---|---|---|
| 1 | **Ask** which script runs the model; derive the NaN signal and GPU environment from it; create the artifact dir and ledger | required |
| 2 | **Run** the model to make sure that it runs in this environment and measure the NaN rate. On one node this happens inside the capture job (step 4), whose control runs measure it; a separate run first only on request, or for a multi-node model (one smoke run). No NaN line at all (the outputs may be silently wrong): **compare** the model's outputs across configurations -- graphs, compilation, fused ops, attention backend -- to find the one that is wrong | required (default) |
| 3 | If the NaN rate is too low in the given model run, we can try to **increase** the NaN rate first (e.g. by oversubscribing the GPUs) | optional (default: off); needs a separate step-2 run |
| 4 | **Capture** the chain of ops that produced the NaN as a capsule from the model run (a multi-node run: first find the fewest nodes that still produce the same NaN) | required |
| 5 | **Replay** the capsules without the model to confirm they reproduce | required |
| 5N | **Fallback**: write a **standalone repro** if no capsule exists, none replays, or the capture cannot reach the model | automatic, only if needed |
| 6 | **Package** the reproducer (tarball + README). Ends reproducer generation; the NaN is not fixed yet | required |
| 7 | **Root-cause** the NaN from the reproducer (experimental) | required (default), budgeted; you can turn it off |
| 8 | **Fix** it: the real fix to the faulty code (shipped even when it cannot be built here, labelled so), the narrowest **workaround** that touches only the affected calls, and the broad one (a component off) -- each validated on the reproducer and the model, with its cost, all packaged and reported side by side (experimental) | required (default), budgeted; needs a root cause from 7 |
| 9 | **Restore** sources, hand over the artifacts, **report** with a timing table, and the result card (`result.json`) | required |
```
