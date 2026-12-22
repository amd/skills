# Step 7 case: Read of uninitialized memory

Read from `step7-rootcause.md` track (a) when 5N's poison test hit or a capsule's kept `uninit` operand is read by the op.

**Read of uninitialized memory** -- 5N's poison test hit (the rate follows the fill value) or
a capsule's kept `uninit` operand is read by the op. Name the buffer, then who should write it.
One 1-GPU job per step, on the reproducer's command:

1. **Which allocation**: `python3 -m alloc_poison --sites -- <cmd>` lists every
   `torch.empty*` call site (`ALLOC_SITE <file:line> count= <dtype(shape)>`); then one arm per
   candidate site, `--empty <bad value> --site <file:line>` (the rest left alone) -- the site
   whose poison alone flips the result is the buffer. Small integer buffers first (counts,
   indices, flags).
2. **Who reads it, who writes it**: grep the buffer's name in the library (Python wrapper and
   C++ / kernel launch code); a read guarded by a flag that does not check the arch, or a writer
   only on some path (one arch's kernel ABI, one dtype) is the defect. Prove "never written"
   directly: pre-fill it with a sentinel, run the writer alone, check it is unchanged.
3. **Causal**: the same reproducer with the buffer initialized to its meant value (or the read
   gated off) in the same job as the stock one -- clean vs NaN, every fill value.
4. **History**: `git log -S'<the allocation line>'` in the library -- an `empty` that replaced
   a `full`/`zeros` ("the kernel writes it") is the usual origin. An installed wheel has no history: clone
   the public repo at the release tag (`<pkg>.__version__`) shallowly and run it there, or diff the file
   against the previous release's.
