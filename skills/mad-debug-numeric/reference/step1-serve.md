# Step 1, a serving framework: vLLM / SGLang

Read when the capture preflight prints `VLLM` or `SGLANG` lines (`step1-ask.md` question 1); a
training or plain-PyTorch run never needs this file.

## vLLM

The capture preflight's `VLLM` lines, read before step 2:

* **In-process engine, or nothing is captured.** vLLM V1 runs the engine core -- and the model --
  in a subprocess unless `VLLM_ENABLE_V1_MULTIPROCESSING=0`; a capture wired into the serving
  loop then sees no model op and the wave reads `NAN_NO_CAPSULE`. Not set in the source or run
  script: add it to `EXTRA_ENV` (`nd profile ... EXTRA_ENV="VLLM_ENABLE_V1_MULTIPROCESSING=0"`).
* **Tensor parallel > 1 on one node** puts the model in one worker process per rank: the capture
  goes INTO the workers. Capture lines get `PYTHONPATH=$ND_REPO/scripts/vllm_capture` in their env
  field and run the **original** script (no wired copy, nothing to restore in step 9); the GPU field
  is the run's GPU list -- one trial over those GPUs (`wave.sh`):

  ```
  0,1|cap|PYTHONPATH=$ND_REPO/scripts/vllm_capture|<the run command, --tp 2>
  2,3|cap|PYTHONPATH=$ND_REPO/scripts/vllm_capture|<the same>
  4,5|ctl||<the same>
  6,7|ctl||<the same>
  ```

  (2 capture + 2 control: the folded rate's minimum; no C0/C1 lines -- `step4-compiled.md` *Compiled NaN
  predicted*, the multi-GPU exception.)

  `CAPTURE_ENV='NAN_CAPTURE_DATA=1 NAN_CAPTURE_ARM_AFTER_STEPS=1'` (values: a collective is judged on
  them). The logs show `[vllm-capture] capture built in the worker ... tp 2` once per rank, and `capture
  suspended in N vLLM warm-up / graph-capture method(s)`: vLLM's dummy forwards and HIP-graph capture can run after
  the capture is armed, and their padded rows are no model output -- unsuspended, a warm-up all-reduce was captured at
  "request 0" instead of the model's overflow at request 9 (2026-11-23). N = 0 after a vLLM upgrade: re-check the
  method names in `scripts/vllm_capture/sitecustomize.py` (`_WARMUPS`) before trusting a request-0 capsule. A NaN
  made by the all-reduce itself is captured at `vllm.all_reduce` on every rank (a COLLECTIVE group:
  `step4-distributed.md` *Synchronous collectives*) -- in the default compiled mode too, where
  vLLM's custom ops still run as ops. Its rate (step 2) folds into this wave's `ctl` lines.
  **Pipeline parallel > 1 and several nodes** (vLLM's own `--nnodes` / `--node-rank` / master address; Ray
  clusters are not covered): the same shim. Every worker of every stage gets every `execute_model`, so the
  stop stays in lockstep; the job manifest tags each rank `pp<i>/tp<j>`, and a later stage's NaN arrives
  through the pipeline's send / recv, which the capture does not see -- of the ranks that hold the NaN, the
  EARLIEST stage is the origin (the manifest's verdict says so). Several nodes: `all` lines, one job over
  `<NODES>` (`step4-distributed.md`), the driver given `ND_NNODES` / `ND_NODE_RANK` / `ND_MASTER_ADDR` and
  `MASTER_PORT` for vLLM's `nnodes` / `node_rank` / `master_addr` / `master_port`. Only the head node can
  run the engine: the offline `vllm.LLM` cannot be a follower ("collective_rpc should not be called on follower
  node") -- the head runs `vllm serve` through `serve_run.sh` (below), every other node `vllm serve --headless
  --node-rank <ND_NODE_RANK>` (`tests/coverage/vllm_multinode.sh` is the shape). `nd` gives multi-node trials
  the routable socket interface (`NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME`) and address (`VLLM_HOST_IP`,
  `ND_NODE_IP`): in a container RCCL sees no RDMA device and its TCP fallback picked a backend NIC that does not
  route between nodes (a hang in `ncclSocketPollConnect`). Every node must SEE exactly its share of the GPUs
  (TP x PP / nnodes): `nd`'s `all` trials see all 8, and vLLM 0.33 counts a rank as on the reader's node by
  `rank // device_count` -- fewer ranks per node than visible GPUs and the head's engine stops at `assert
  remote_message_queue is not None`. Export `CUDA_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` = `0..<share-1>` in
  the driver on every node (the test launcher does). Validated: TP 1 x PP 2 and TP 2 x PP 2 on one node
  (2026-11-24); TP 2 over two nodes serving, and TP 2 x PP 2 over two nodes captured with the origin on stage 1
  (ranks 2,3 = the second node), `REPRODUCED` (2026-11-25).
* **`vllm serve`** (an OpenAI server): run the server itself, with the user's failing requests --
  `bash $ND_REPO/scripts/serve_run.sh --server 'vllm serve <model> --port {port} ...' --requests
  <requests.jsonl>` as the spec line's command (it starts the server, waits for `/health`, sends the
  requests through `scripts/serve_client.py`, stops the server; `{port}` = 18000 + 10 x the trial's first
  GPU). The capture shims act in the server's worker processes as for an offline driver. `<NAN_SIGNAL>` =
  `Logprobs are not finite` (the client's line -- also when vLLM answers HTTP 400 because it cannot
  serialise a NaN logprob). The requests come from the user (a JSONL of prompts or token ids); never
  invent traffic. Ledger the request file.
* **Compiled by default** (`enforce_eager=False`: `torch.compile` + HIP graphs): a NaN born in
  compiled code reaches the capture only `PROPAGATED` at the next eager op (usually
  `vllm.unified_attention_with_output`) -- expected, and the route to `step5n-compiled.md` (its
  *vLLM* section: C0's switch is `enforce_eager=True`, C1 needs HIP graphs off). Don't force
  eager mode for the capture: the user's NaN is the compiled run's.
* The capture's locator also reports vLLM's start-up forwards (`warmup.py`,
  `cudagraph_utils.py capture()`, a `NONE ... profile_run` line): engine initialization, not loops
  to wire; its `OK:` / `NEXT:` verdict is what counts.

## SGLang

The capture preflight's `SGLANG` lines, read before step 2:

* **The model runs in the scheduler subprocess, always** (`sglang.Engine` spawns it; there is no
  in-process switch). **Don't wire the request loop** -- the capture goes into the scheduler:
  capture lines of the spec get `PYTHONPATH=$ND_REPO/scripts/sglang_capture` in their env field and
  run the **original** script (no wired copy, nothing to restore in step 9). Its `sitecustomize`
  patches `Scheduler.run_batch`: the capture is built at the first batch (after model load and HIP
  graph capture) and `cap.step()` starts every batch; the logs show `[sglang-capture] patched ...`
  and `capture built in the scheduler`. Use `NAN_CAPTURE_ARM_AFTER_STEPS=1`. No locator run: there
  is no user-side loop to confirm.
* **Seen and not seen:** the prefill runs eagerly (SGLang's default on ROCm), so the capture sees
  it, aiter / `sgl_kernel` custom ops as one op each (`aiter.rmsnorm2d_fwd`); decode steps are HIP
  graph replays and are not seen. A NaN born only in decode reaches the capture `PROPAGATED` at the
  next prefill, or not at all: rerun with `disable_cuda_graph=True` in the engine arguments.
* **Tensor / pipeline / data parallel > 1** (`tp_size`, `pp_size`, `dp_size`): one capture per scheduler
  rank; a replica's ranks stop together over its default group (they share every batch); data-parallel
  replicas (not DP attention) each capture into `<CAPSULE_DIR>/.../dp<i>`. Validated 2026-11-24: TP 2 and
  DP 2, `REPRODUCED`. Under docker, several multi-GPU trials on one node need `--pid=host`, which `nd` adds
  by itself (`DOCKER_PID_HOST`): with per-container PIDs and the shared IPC namespace, 3 of 4 TP-2 trials
  died in `ncclCommInitRank` ("unhandled cuda error").
* **Decode steps are graph replays** (above): capture lines get `PYTHONPATH=$ND_REPO/scripts/sglang_graphs`
  (first) and `ND_SGLANG_DISABLE_CUDA_GRAPH=1` -- graphs off without an edit, for `sglang.Engine` and
  `launch_server` alike; `ND_GRAPH_CHECK=1` on one line tells a graph-only NaN (`GRAPH_ONLY` /
  `NOT_GRAPH_ONLY`, as vLLM's `scripts/vllm_graphs`).
* **`sglang.launch_server`** (an HTTP server): as `vllm serve` above, `serve_run.sh --api sglang --server
  'python3 -m sglang.launch_server --model-path <model> --port {port} ...'` (SGLang's native `/generate`).
* **ROCm images run as root** (`DOCKER_AS_USER=0` in the profile): aiter writes into root-owned
  directories (its JIT dir, `/tmp/aiter_configs`); as the host uid every process -- the replays too
  -- dies at `import aiter` (`shutil.Error ... Permission denied ... flydsl_cache`). The package's
  `run.sh` keeps the setting. A root container runs with `umask 000`, so what it writes stays
  deletable; a group's re-run (`GROUP=G<i>`) moves its earlier `repro-`/`verify-` dirs and tarball
  to `old/*.before-<tag>` itself.
* Spec lines, the capture arm and one graph-check line (validated 2026-11-19 to 2026-12-01):
  `0|cap|PYTHONPATH=$ND_REPO/scripts/sglang_graphs:$ND_REPO/scripts/sglang_capture ND_SGLANG_DISABLE_CUDA_GRAPH=1|python3 <script> ...`
  `5|g|PYTHONPATH=$ND_REPO/scripts/sglang_graphs ND_GRAPH_CHECK=1 ND_GRAPH_CHECK_DIR=$ND_ART/capsules_graph|python3 <script> ...`
  submitted with `CAPTURE_ENV='NAN_CAPTURE_DATA=1 NAN_CAPTURE_ARM_AFTER_STEPS=1' WAIT_CONTROLS=1 WAIT_ARMS='ctl g'`.
