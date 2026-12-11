# Step 5: empty capsule dir / no replayable group

## Empty `<CAPSULE_DIR>` (`CAPTURE_TO_REPRO_RESULT=NO_CAPSULE`): diagnose, do not go to 5b

Likeliest first:

* capture never ran -- `AssertionError` from `_rank_path` = dir not writable in the
  container (exits 0, looks clean); fix the mode, re-run;
* NaN outside the op filter's class (e.g. `"gemm"`), so the filter hid it -- drop the filter;
* `sync_stop()` missing (world size > 1);
* no NaN this time -- check `<NAN_SIGNAL>`, re-read `<FULL_MODEL_RATE>`; if step 4
  shortened the run, lengthen it first;
* **settle mode never fired** -- `wave_summary.py` scores capture trials
  `NAN_NO_CAPSULE` (the model printed its NaN line, nothing on disk), and
  `capture_digest.py` shows `pending:` / `MASKED` lines for the op: the NaN never
  outlived its step (fresh tensors per step, the model stops on it). Re-run with
  `NAN_CAPTURE_SETTLE=0` in `CAPTURE_ENV`; one capture-to-reproducer job;
* **capsule save error** -- only `.pt.tmp` files in `<CAPSULE_DIR>/t*`, the capture trials
  end `TRIAL_RC=1` with a `cannot pickle` traceback after a `pending:` line: an older build
  lost every capsule (`step4-run.md` *Capsule save errors*). Re-capture on the current
  build before going to 5N.

Capture ran and the model NaN'd, yet still no capsule (or the fixed re-run is empty
too): **step 5N** (`step5n-native.md`). So does `NO_REPLAYABLE_GROUP`. When C1 ran in the wave and
saved a kernel capsule, the result line carries `KERNEL_CAPSULE=REPRODUCED <hits>/<iters> ...
tarball=<ART>/repro-kernel.tar.gz`: the job already replayed it from an extracted package -- a
reproducer exists; 5N's compiled track only adds the fp64 reference (`step5n-compiled.md` *Kernel
capsule*). `KERNEL_CAPSULE=NOT_REPRODUCED`: 0 hits, go on as that section says.
