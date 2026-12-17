# Step 7 case: a COLLECTIVE reproducer

Read from `step7-rootcause.md` *Entry* when the step-6 reproducer is a COLLECTIVE one.

**A COLLECTIVE reproducer** (`step4-distributed.md` *Synchronous collectives*: `COLLECTIVE_FAULT`, the
member ranks' capsules replayed through the framework): the suspect is the collective's
implementation the framework picked for that size, not RCCL by default -- the replay's first line
names the communicator; the env that selects it is in the capsules (`VLLM_*`). A
`NARROW_INTERMEDIATE? <dtype>` hint is the first hypothesis: find the cast / packing to that dtype in
the implementation's source (the framework's installed package and its matching release's
sources) and test it with one env change at a time on the replay -- `scripts/collective_arms.sh
<capsule dir> <arms file>` runs each arm as its own torchrun and prints the implementation each took
(`path=`), keeping the code path (*An intervention must keep the code path*); then *Why was it not
prevented?*.
