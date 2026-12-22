# Check the operand mapping before tuning a mixed-format layer

Origin `muse-spark`. An independent MI355X experiment replaced the BF16 expert matrix instructions in a complete sliding-attention decoder layer with scaled E4M3-activation × E2M1-weight instructions. The CPU quantization reference predicted much smaller errors than the first eight-rank run. All 96 candidate checks failed across four captured inputs and three input states, even though the first failing request selected the expected experts and preserved KV outside its write set.

A single-wave impulse test isolated the coordinates consumed by the actual instruction. Only 32 of 128 reduction positions matched the assumed activation layout. The FP4 values and all 256 output positions matched. Changing the two activation-fragment loads while preserving the scale indexing brought the candidate to 96/96 passes under the original check.

| Chain time through the next ordinary consumer, µs | One request, two cases | Two requests, two cases |
|---|---:|---:|
| Deployed path in the corrected candidate's visit | 374.28 / 372.16 | 443.62 / 409.58 |
| Corrected mixed-format candidate | 530.62 / 524.12 | 556.38 / 619.98 |

The numerical repair established a valid timing comparison. The candidate lost on all four inputs, including the two widths at which the BF16 seed also lost to its own deployed control. A single-wave probe can distinguish a packing error from expected quantization loss when changing an instruction or operand format. Remeasure the whole consumer path after the repair. The layout and times here apply to the tested instruction, operand order and hardware. [Original device results and sources](../../raw/muse-mixed-fragments-20261211.json)
