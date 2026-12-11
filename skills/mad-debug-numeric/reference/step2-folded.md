# Step 2 folded into step 4 (one node: the default)

Read instead of `step2-rate.md` when step 2 is folded; `step2-rate.md` only for a step-2 wave of its own
(the user asks for a rate, step 3, `<NODES>` > 1, no capture job) or *The model does not run* (all controls
`ERROR` / `DIED`).

`<NODES>` = 1 and no step 3 wanted: **no separate wave.** A step-2 wave and the capture wave run the
same model on the same node type; the capture wave's control arm measures what step 2 would, and the
capture-to-reproducer job's preflight (`gpu_check --torch`, the image, the repo) is the "does it run
here" check. On 2026-11-19 a separate step-2 wave was 4.6 of the 18 minutes to a reproducer.

* Ledger `$LG skip step2 "folded into step 4: the control arm measures the rate"` (and `$LG skip step3
  "folded"`) -- the table shows it as folded, not missing.
* The step-4 spec keeps **at least 2 control lines** (more when the GPUs allow: the rate's
  denominator), and the job runs with `WAIT_CONTROLS=1`: the early stop waits for the controls to end
  (NaN, or the run's length) instead of killing them at the first capsule. Their cost is what
  step 2 would have spent anyway.
* `<NAN_RATE>` = the job's `ctl rate n/m` (`wave_summary.<tag>.txt`) with its environment, plus the
  capture arm's NaN'd trials as supporting evidence (hooked: "at least"). Below 8 control trials it
  is **provisional** -- say so; it still settles "does it run" and "does it NaN here". Two to six
  controls cannot tell a 30% rate from 0 (2026-11-20 qwen_tf32: controls 0/6, the same model's
  stock arm in step 8 3/12): never read a clean control arm as "rare" or "gone" -- the capture arm
  NaN'd. **Step 8's model A/B stock arm is a second measurement** in the same environment: the
  report quotes both, and the larger denominator as the rate (`step9-report.md`).
* **One trial over all the node's GPUs: no control arm** (a trial smaller than the node -- vLLM TP 2 --
  keeps its control lines: `step4-run.md`) -- the capture job runs with
  `CONTROLS=none` (`step4-distributed.md`: a control would be a second job), so a folded step 2
  gives **no rate**: ledger `$LG skip step2 "folded, world size > 1: no control arm -- NAN_RATE
  unmeasured"`, take the capture's own trial (NaN'd: yes/no) as "does it NaN here", and the rate,
  if any, from step 8's stock arm. A rate needed before step 4 (step 3, a budget decision): run
  `rate.sh` (`env.md`) as an explicit step 2 instead of folding it.
* **All controls `ERROR` / `DIED`** (and not the external-kill signature): `step2-rate.md` *The model does not run*,
  exactly as for a step-2 wave -- the capture's result is void.
* Not folded: the user asks for a rate first, or step 3 (raising a rate needs one measured first), or
  `<NODES>` > 1 (`step2-rate.md`'s smoke run), or no capture job will run (`CAPTURE_UNREACHABLE`,
  `step5n-native.md`: the rate at the original setup is 5N's evidence and its rate to beat).
  A model whose one run takes several GPUs of one node (vLLM / SGLang TP 2-4, a `torchrun` on 2-4
  GPUs): a `wave.sh` spec line per run with a GPU **list** as its GPU field (`0,1|ctl||<cmd>`,
  `2,3|ctl||<cmd>`, ...: one trial over those GPUs, `HIP_VISIBLE_DEVICES` set to the list), so 8
  GPUs give 8/TP runs per wave; the size-1 check rides in the same wave on its own GPUs.
