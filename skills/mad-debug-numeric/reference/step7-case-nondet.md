# Step 7 case: non-deterministic, first iteration

Read from `step7-rootcause.md` track (a) when `<NAN_KIND>` = `non-deterministic`.

**Non-deterministic, first iteration -- three standard experiments**,
each one 1-GPU job beside (b)'s queue, all with `--seconds` set below the job's
walltime (a starved loop then still reports a count):

* **Which op stops repeating** -- only for a chain capsule (5b ran `--chain`; an
  op-mode 5b, or a co-tenant replay of one op, has no chain: skip it and ledger why).
  The 5b command with `--chain-repeat-check`
  (same capsule, `--contend <C-1>`, `--synthesize --restore-env`): same inputs
  every run, so a deterministic kernel repeats bit-for-bit. "First op to CHANGE in
  each non-finite run" names where the fault enters; when it is upstream of the
  op the finiteness tally blames, the blamed op is only computing from a finite
  but wrong operand. Read this before ordering hypotheses.
* **Does the load have to run the same kernel?** -- `--contend-with` a co-tenant
  that does not dispatch the suspect kernel (`transformer_hog.py --mode fwdbwd`
  uses explicit matmuls, no fused attention; `pressure_hog.py --mode copy` is HBM
  only). Reproduces = timing under load, not cross-process interference.
  For a GEMM (hipBLASLt) the cleanest "other kernel" is the same stand-in with the
  precision flipped -- `--tf32 0` (plain fp32 GEMMs) and `--dtype bf16` -- beside the
  `--tf32 1` positive control, one per GPU in one `pressure_sweep.sh` job (qwen
  2026-11-07: 1342 / 61 / 74 per 1M; copy and mix 0/1M). Read the `STARVED` and
  `co-tenant said:` columns: `pressure_hog.py` `triad`/`gemm` at `--procs 2` starved the
  replay and `bust` exited -- their zeros are not results.
* **Env amplifiers** -- each env var the launcher sets that touches the runtime
  (`HSA_DISABLE_CACHE`, `HSA_*`, `GPU_MAX_HW_QUEUES`, ...) flipped one at a time,
  both arms with the env set explicitly (no `--restore-env`, which would put it
  back). A var that takes the rate to 0 is a mitigation and bounds the trigger;
  it is not a fix.
