# Step 4: compiled / graph-replay / serving waves (vLLM, SGLang, a predicted compiled NaN)

**Compiled NaN predicted** -- the preflight's `VLLM` line says *default mode: torch.compile + HIP
graphs*, or `LAZY` shows a `torch.compile` over most of the step: the capture will likely end
`PROPAGATED` at the first eager op (`step5n-compiled.md`). Put the compiled track's **C0 and C1
lines in this same wave** instead of two of the plain controls -- they cost the same GPUs, and C1
then names the kernel, and its kernel capsule is saved, before the capture job ends (2026-11-19: a
separate C0/C1 wave after it was ~4 of 18 minutes):

```
# 4 capture + 2 control + C0 + C1 (8 GPUs); WAIT_CONTROLS=1 WAIT_ARMS='ctl c0 c1'
6|c0|<the model's compile-off switch, e.g. nothing here and --enforce-eager 1 in the command>|<model command, original>
7|c1|TORCHINDUCTOR_NAN_ASSERTS=1 TORCH_LOGS=output_code TORCH_LOGS_OUT=$ND_ART/output_code.c1.log PYTHONPATH=$ND_REPO/scripts/inductor_capsule INDUCTOR_CAPSULE_DIR=$ND_ART/capsules_inductor|<C1 command: vLLM's variant copy with HIP graphs off, step5n-compiled.md *vLLM*>
```

`WAIT_ARMS='ctl c0 c1'` makes the early stop wait for them (C1 ends at its assert, C0 at the NaN).

**vLLM with graphs (its default): capture lines run graphs off, plus a graph-check line.** The
capture watches compiled kernels (`step5n-compiled.md`), but a replayed HIP graph launches them
without Python. So the capture lines turn graph replay off and keep `torch.compile` -- no model edit
-- and one graphs-on line checks every graph replay for a NaN only graphs make (*Graph-only NaN*,
`step5n-compiled.md`); 3 capture + 2 control + `g` + C0 + C1,
`WAIT_ARMS='ctl g c0 c1'`:

```
0|cap|PYTHONPATH=$ND_REPO/scripts/vllm_graphs ND_VLLM_CUDAGRAPH_MODE=NONE|<model command, wired copy>
5|g|PYTHONPATH=$ND_REPO/scripts/vllm_graphs ND_GRAPH_CHECK=1 ND_GRAPH_CHECK_DIR=$ND_ART/capsules_graph|<model command, original>
```

The controls stay as the user runs the model (graphs on): they are the rate. 2026-11-22 (a served Qwen 0.5B):
graphs-off capture lines `REPRODUCED G1` at a fused Inductor kernel (C1's kernel) where graphs-on capture lines had ended `NO_REPLAYABLE_GROUP`. **Capture lines clean
while the controls NaN** = the NaN needs graphs: read the `g` line's `GRAPH_CHECK` (below) and go to
5N's graph-only route, not to `step5-pressure.md`. TP > 1 (`scripts/vllm_capture` on the capture
lines): put both on `PYTHONPATH`, `vllm_graphs` first. SGLang: `scripts/sglang_graphs` -- capture lines
`ND_SGLANG_DISABLE_CUDA_GRAPH=1` (graphs off, no edit), one `g` line `ND_GRAPH_CHECK=1` (`GRAPH_ONLY` /
`NOT_GRAPH_ONLY`); `step1-serve.md` *SGLang*.
**Not when one trial takes several GPUs** (vLLM TP > 1: a GPU-list field, `0,1|...`): 8 GPUs are
only 8/TP trial slots, and the two controls the folded rate needs come first. There, vLLM's own
custom ops -- its all-reduce, attention, GEMMs -- still run as ops in compiled mode and are captured,
so a NaN made by one of them needs no C0/C1; run the compiled track as its own wave only if the
capture does end `PROPAGATED` at a compiled boundary. Slots, TP 2: 2 capture + 2 control; TP 4:
1 + 1; TP 8: one trial, no control (the rate from step 8's stock arm, `step2-rate.md`).
`PYTHONPATH` in a spec line is prepended to nd's own. Read them in 5N (`step5n-compiled.md`:
*already in the capture wave*), don't re-run them.
