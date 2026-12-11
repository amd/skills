# Step 8: multi-rank / multi-node / COLLECTIVE (from `step8-fix.md`)

Read when the reproducer is COLLECTIVE, or the model is a multi-rank job (one run fills the node), or `<CAPTURE_NODES>` > 1.

**A COLLECTIVE reproducer** (`repro-G<i>/` replays member-rank capsules, `step4-distributed.md`
*Synchronous collectives*): every env candidate is an arm of `scripts/collective_arms.sh
<capsule dir> <arms file>` (shipped in the package: `$ND_ART/scripts/collective_arms.sh
$ND_ART/capsule $ND_REPO/patch/arms.txt` as `make_fix_validate.py --cmd`, `--gpus 0,1`), stock
first and last. Its `ARM ... path=` column is the check that a fix keeps the implementation it
claims to fix -- an arm whose path changed is a workaround (a library setting can send the call
to another implementation of the same op, which says nothing about the one that failed).

**A multi-GPU trial smaller than the node** (vLLM / SGLang TP 2-4, a `torchrun` on 2-4 GPUs): not
`model_ab.sh` -- one `wave.sh` spec, a GPU **list** per line (`0,1|STOCK||<cmd>`, `2,3|T1|VAR=VALUE|<cmd>`,
...: 8/TP slots per node), stock and every arm side by side; a model that stops at its first NaN gives
one hit per run, so repeat slots or waves to >= 3 stock hits. Run serially through `model_ab.sh`, a TP 2
A/B took 23.6 min and 3.15 GPU-h for what one wave did in 1.8 min (2026-12-06-4).

**Model A/B for a multi-rank job** (one run fills the node, so arms cannot share it):
`CMD='<the model once>' NAN_SIGNAL=... ARMS='VAR=VALUE ...' nd submit --name ab --gpus 8 --exclusive
-- model_ab.sh` -- `CMD` runs through `nd run --env <arm>`, so the arm reaches the model on any
runtime; stock and each arm interleaved, `ROUNDS=auto` (round 2 only if round 1 is not
decisive: `AB_DECISIVE` = stock >= 3 hits so far, every arm 0 over as many steps; a model that stops
at its first NaN gives one hit per run: `ROUNDS=3`); an arm of several variables joins them with `;`
(`ARMS='A=1;B=2 C=3'`: two arms), one `AB <tag> env=.. last_step=..
signal=.. spikes=.. rc=..` line per run (an old `LAUNCHER=` script still works).
**On `<CAPTURE_NODES>` > 1 nodes** (the node-count ladder's result, `step4-distributed.md`): add
`--nodes <CAPTURE_NODES>` and write `CMD` like the capture spec's `all` line -- `torchrun
--nnodes=$ND_NNODES --node_rank=$ND_NODE_RANK --master_addr=$ND_MASTER_ADDR ...` and the
data-parallel degree from `$ND_NNODES`; each run is then one job over all those nodes (one
`nd run` per node), so the A/B compares at the node count the bug was captured at, never fewer.
Validated 2026-11-12 (2 nodes, qwen3 MoE `run.sh` command): stock 100 steps, no NaN
but 86 `grad_norm` spikes; `TENSILE_FIXED_WGMXCC=1` 100 steps, 0 spikes -- at 2 nodes the bug
shows as spikes, so judge the arms on `spikes=`, not `signal=`.
