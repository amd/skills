---
name: kb-upload
description: After a campaign ends, pack its best admitted result into a self-contained bundle and upload it to the GEAK KB under a fixed key so others can reproduce it on the same image.
---

# KB upload

Run once after Brain stops. Publish only the candidate Evaluate admitted over the
reference; if none was admitted, skip the upload and say so.

`kb_upload.py` derives the key from `kb.json`:
`geak:geak_v5_{workload}_{docker_image}_{framework}_{harness}_tp<N>-ep<N>-dp<N>-conc<N>[-<draft><steps>]`.
`config` is the stock serving point, not the optimized settings: `tp`, `ep`, `dp`, `conc` and
at most one draft method with its steps (e.g. `"mtp": 2`). Other knobs go in `kb.json` and
`launch/`. A campaign with several points uploads one bundle per point.

## Bundle

A fresh directory of real files, no symlinks:

| Path | Content |
| --- | --- |
| `kb.json` | `workload`, `docker_image` and `image_digest`, `framework`, `harness`, `config{tp,ep,dp,conc,...}`, `model`, `baseline_tok_s`, `best_tok_s`, quality for both arms, GEAK commit |
| `REPRODUCE.md` | `docker run` on the pinned image, mounts, env, server and client commands, expected throughput and quality |
| `launch/` | Effective server argv, env and client command of the best arm |
| `overlay/` | Applyback's `overlay/`, `applied.json`, `shadow_check.json` |
| `patches/` | `git diff` of each source edit, named after the repo and base commit |
| `tables/` | Tuned tables and configs the launch env references |
| `evidence/` | `ab.json`, `bench_summary.json`, quality results, `result.json` |

Every path in `REPRODUCE.md` and `launch/` resolves inside the bundle through `$BUNDLE`.
No weights, traces, captures, caches or credentials.

## Upload

```bash
S=geakx/stages/ship/kb-upload/kb_upload.py
python3 $S upload --bundle $BUNDLE            # dry run
python3 $S upload --bundle $BUNDLE --apply
python3 $S fetch --key <key> --out <fresh dir> # then diff against $BUNDLE
```

Re-uploading the same bundle replaces its session; a new session becomes champion
only if its `best_tok_s` is higher. Report the key, session id and champion status.
