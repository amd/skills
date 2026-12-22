# Step 6: finish the reproducer tarball (not optional)

**"Finish" means reproducer generation is finished -- not that the NaN is fixed.** Root-causing
(step 7) and fixing (step 8) are separate budgeted steps, on by default, starting from this tarball;
the hand-over (*Then*) says so. The tarball is the one artifact a vendor can act on: capsule,
scripts, one command -- no model, dataset or checkout.
**It is bound to the GPU arch it was captured on** (hipBLASLt solutions, aiter/CK code objects are
per arch): the README names it; a `0/N` on another arch (MI300X vs MI355X) says nothing.
**For every group that reproduced** (`KERNEL_BUG`, `KERNEL_BUG_UNVERIFIED`), build it as its 5b
result lands; also for every step-5N hit (`NATIVE_KERNEL_BUG` / `NATIVE_UNVERIFIED`; `NATIVE_MATH` /
`NATIVE_FP32_OVERFLOW` as a model-numerics reproducer). G1 did not reproduce: step 5N first
(`step5n-native.md`); a miss there: ledger it, step 9.
**Native reproducer** / **Kernel capsule reproducer** (5N path: a 5N hit, or `KERNEL_CAPSULE=` in
the result line; tags `step6[native]` / `step6[kernel]`): `step6-native.md`, then *Then*.

**After the capture-to-reproducer job** (any runtime; or `make_repro_readme.py --pack` on a
hand-built one) `repro-<G>/` is built, verified by 5b from an extracted copy **through the package's
own `run.sh` in an empty environment** (no profile: a vendor's `bash run.sh` on that node, its baked
runtime / SIF / flags), given a `README.md`, packed; the ledger has the tarball path and `sha256`.
**Op-only** (result line `op-only(chain package kept: repro-<G>-chain)`): the chain capsule also
reproduced with the chain dropped (`capsule_slim.py`, `CAPSULE_MODE=op`, extracted under
`verify-<G>-op/`), so `repro-<G>/` is that smaller op-only package; the verified chain package
`repro-<G>-chain/` (walk: `verify-<G>-chain/`) is not tarred -- step 7 or a vendor asking for the
chain takes it there. The README's one command includes the site's `sbatch` line (account,
partition, GPU request, from `run.sh`'s `# this site:`). The job closed its `step6[<G>]` visit: open
your own (`$LG start 'step6[<G>]'`, `end` it after the repack), else the repack warns
`no open visit` and the work goes untimed. Left to you:

1. **Confirm the README's `<!-- CHECK -->` line** against the `[C1]` walk and the verdict table
   (`step5-read.md`); the script proposes, it does not decide. Fix the sentence, drop the marker. A
   deterministic walk flagged: resolve it first (`step5-replay-guardrail.md`) -- do not ship.
   `FP32_OVERFLOW?` flagged: read the reason beside it (`step5-read.md`, the `fp64 ref`
   `NON-FINITE` bullet) -- overflow or undefined arithmetic, either way a model / numerics
   reproducer whose first sentence says **not a kernel bug** (as for 5N's `NATIVE_MATH`); the
   guardrail file has no step for it (2026-12-01: a run looked).
2. Add briefly what only you know: the capsule's origin (model, run), groups folded into this one
   (same kernel, on what basis), a held-back loader path `run.sh` must export (`env:` banner
   `held back:` -- e.g. `export LD_LIBRARY_PATH=/opt/conda/lib;` was once mandatory), and for a
   Tensile `KERNEL_BUG` the `--bench` one-liner -- already in the README's `## Kernel` section when
   the apptainer ladder identified the kernel (`kernel.*.txt`); by hand only if that is missing.
   **`SYNTHETIC-INCONSISTENT` in the `operands:` banner**: the README says the tarball shows the NaN
   but cannot validate a fix, and names the consistent-operand check that can (`step5-read.md`).
3. Edited anything? Re-pack without rewriting the README (seconds with `pigz`; minutes without for
   a real-values package -- give the call a timeout of >= 600000 ms either way):
   `python3 <REPO_ROOT>/scripts/make_repro_readme.py --repro <ARTIFACT_DIR>/repro-<G> --repack --ledger <LEDGER> --step 'step6[<G>]'`
   (tars, prints and ledgers the new sha256; the report takes the latest line). README-only edit:
   no re-run -- the report says the job verified the earlier pack (its sha) and only `README.md`
   changed. Anything else (`run.sh`, the capsule, a script): verify the new tarball again
   (`step6-native.md` item 4 of *Native reproducer*, the same way).
4. **On other nodes** (always; submit right after the job, it runs while you do 1-3 -- open your own
   `$LG start 'step6[<G>]'` first, or the job lands "outside any step"): the package's `run.sh` on 2
   OTHER nodes at once, each from its own copy, as a vendor runs it -- `PACKAGE=<ARTIFACT_DIR>/repro-<G> nd submit --name nodes --gpus 8 --nodes 2 --exclusive --exclude <the 5b
   host> --step 'step6[<G>]' -- verify_nodes.sh`, then `nd wait nodes --max 240`; last line
   `NODES_REPRODUCED=<k>/2 hosts=<host>:<verdict>,...`, ledgered under its `--step`; the next
   `--repack --ledger` writes it into the README (an `**Other nodes**` line: `2/2` = "reproduces on 3
   nodes in all"). `NODE_DEPENDENT` (k=1) or `REPRODUCES_NOWHERE_ELSE` (k=0): the node is a variable
   of the bug -- the README says on which hosts it reproduced and on which not, `<NAN_KIND>` cannot be
   `deterministic` without it, and step 7 reads it (hardware or firmware, a tuning file, a
   node-specific library build). `ERROR` on a node: the package, not the bug -- fix `run.sh`, verify
   again. (2026-11-23: a qwen3 MoE capsule reproduced on the 5b node only, and nothing in the package
   said so.)
   **A single-host site** (`nd info` shows `SCHED=local`: `--nodes 2` is refused, there is no other node):
   skip it -- ledger `NODES_REPRODUCED=n/a (single-host site, SCHED=local)`, the README says "verified on
   one node (<host>)", never "reproduces on N nodes", and `<NAN_KIND>` stays as the 5b runs showed it. Name
   the other-node check as not done in the report's caveats.
5. Tell the user path, size and the one command -- as *the reproducer is done*, not *the NaN is
   solved*. A no-chain capsule (`--chain-fallback`): the README must say the operands were never
   validated.
6. **A co-tenant reproducer** (built with `CAPSULE_COTENANT`, `step5-pressure.md`): the README's
   contention paragraph names the load; add which loads ran clean (the 5d table: e.g. forward-only,
   one co-tenant process, no co-tenant) -- they bound the trigger. **On the TRIGGER path** (co-tenant
   from the first submit) neither the solo replay nor 5d ran: say exactly "the replay without the
   load was not run" -- never "does not reproduce alone", no table -- and that the co-tenant itself
   runs the same kernel family if it does (a TF32 training step calls the F32X kernels too).

## Then

Every reproducing group packed: **announce the hand-over** -- always, as its own block (SKILL.md
rule 12), with item 5's path/size/command. Classify `<NAN_KIND>` first (`step7-rootcause.md` *Entry*
item 3) so the quoted budgets fit it. **Ledger it** in the same call as `$LG end step6[<G>]`
(`$LG note step6[<G>] "HANDOVER announced: <tarball> -> step 7 (RC <RC_BUDGET>, FIX <FIX_BUDGET>)"`;
the panel's reproducer card keys on it, SKILL.md rule 13). Step 7 must not have begun when the block
appears: no `$LG start step7[<G>]`, `rootcause/` dir or experiment before it.

**Interactive session: steps 7-8 run in a background fork, and the block ends the turn.** Text
printed mid-turn folds under the next tool output, unseen (2026-11-19; 2026-11-24 twice, even
repeated after step 7's first submit). In this order:

1. Spawn ONE fork per reproducing group -- `Agent` with `subagent_type: "fork"` (it inherits this
   conversation: the skill, `<LEDGER>`, `<ENV>`, the budgets) and `description: "debug-numeric
   steps 7-8 <G>"`, prompt: *"You are the step-7/8 fork for group <G> of <ARTIFACT_DIR>. Run step 7
   (`step7-rootcause.md`) and, with a valid root cause, step 8 (`step8-fix.md`) for <G> only, with
   RC <RC_BUDGET> / FIX <FIX_BUDGET>; ledger everything as the skill says (status.json follows).
   Do not run step 9 and do not talk to the user: end with `ROOT_CAUSE=...`, one
   `FIX=<id> <kind> <status>` line per fix shipped (recommended first), and the `rootcause/` and `fix/` paths."*
   The fork runs the loops exactly as the main session would; its tool output stays out of this context.
2. Print the block (below) as the **last text of the turn -- no tool call after it** -- and end the turn.
3. While it runs, a status question gets `ledger.py <LEDGER> status` (SKILL.md rule 13), and *stop*
   gets `TaskStop` on the fork plus `nd stop` of its jobs (the ledger's open `job=` lines), then step
   9. **`SINGLE_SESSION=1`**: the main session issues no commands while the fork runs (one SSH
   session) -- answer status from `status.json` with `Read`, not a shell.
4. The fork's completion arrives as a notification: read its result lines (and `<LEDGER>`, never its
   transcript), relay the root cause and each fix in a line, then step 9.

**No fork** -- a delegated or non-interactive run (step-1 answers given up front: validate-examples,
`claude -p`), or no `Agent` tool: print the block and go on to step 7 in the same turn.

```markdown
> **✅ Reproducer generated** -- `<tarball>` (<size>), run it with `<one command>`.
> It reproduces the NaN without the model; the NaN is **not** root-caused or fixed yet.
>
> **Next: root-causing, then fixing** (experimental) -- running now in the background, within
> <RC_BUDGET> for the root cause and <FIX_BUDGET> for the fix, on the reproducer only. Progress at
> any time, without interrupting me: `! python3 <REPO_ROOT>/scripts/ledger.py <LEDGER> status`
> (or the numeric-doctor status line). Say *stop at the reproducer* to end it, or give other budgets.
```

Step 9 repeats the block from the `HANDOVER announced` line (`step9-report.md` *Always report*).

Steps 7-8 off (step-1 Q4 `no`): the first two lines only, then step 9. Q4 "ask me after 6"
(ask-me mode): end the block with the question instead -- "root-cause and fix it now?" with the
budgets as defaults -- so a "yes" is a complete answer.
**Every verdict goes on to step 7**, system and model bug alike: a `KERNEL_BUG*` reproducer, and a
model / numerics one -- 5b `FP32_OVERFLOW?` (overflow, or undefined arithmetic such as `0*inf`), 5N
`NATIVE_MATH` / `NATIVE_FP32_OVERFLOW`. For a model / numerics one the block's first line says so
("not a kernel bug: <the arithmetic>"); step 7 finds *why the model hands the op those values*
(config, data, code) and step 8 fixes it in the model (`step7-case-model.md`).
