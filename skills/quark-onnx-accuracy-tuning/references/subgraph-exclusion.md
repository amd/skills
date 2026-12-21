# Excluding subgraphs from Quark ONNX quantization

Prior knowledge for the decode-tail exclusion suggestion in Step 3 (search
space) of [`../SKILL.md`](../SKILL.md).

Read this before you write an `exclude=` list. The API surface looks like one
feature; it is three, with different semantics and different failure modes.

Every default and code location named below is **illustrative** — it describes
one Quark build and moves between releases. Resolve the authoritative answer
from the installed package:

```bash
python3 -c "
import inspect
from quark.onnx.quantization.config import maps, config
from quark.onnx.quantization import quant_utils
print(inspect.getsource(config.QConfig.__init__)[:800])
print(inspect.getsource(quant_utils.match_subgraphs))"
```

---

## 1. Why post-processing breaks under quantization

A detection, OCR, or segmentation graph is two different programs stitched
together.

The **backbone and neck** compute feature maps. Their activations are bounded,
roughly stationary across inputs, and dense — exactly the regime per-tensor
affine quantization was designed for.

The **head / post-processing tail** does something else entirely: it decodes
feature maps into geometry. It multiplies by stride constants, adds anchor
offsets, exponentiates width/height terms, concatenates boxes with scores,
compares against thresholds, and reshapes into `(N, 5)`-style layouts. The
tensors flowing through it are *coordinates in pixel space* and *probabilities*
side by side. A box coordinate may live in `[0, 1024]` while the score beside it
lives in `[0, 1]`.

Two consequences follow, and both are fatal:

1. **Range collision.** When one scale has to cover coordinates and scores in
   the same tensor, the scores collapse into a handful of quantization levels.
   Boxes survive; the ranking that selects them does not.
2. **Error amplification.** Decode arithmetic is multiplicative and often
   exponential. A 0.4% activation error at the input of an `Exp` is not a 0.4%
   error at its output. Quantization noise that is invisible in a feature map
   becomes a visibly displaced or duplicated box.

The failure does not look like a gentle accuracy drop. It looks like the model
is broken: thousands of spurious overlapping boxes, or none at all. That
signature — catastrophic rather than gradual, on a model whose backbone is a
perfectly ordinary CNN — is the tell that the tail is being quantized.

The remedy is to leave the tail in float. It is cheap: the tail is a tiny
fraction of the model's FLOPs.

---

## 2. Three mechanisms, and when each applies

`QConfig.exclude` is declared as `list[str | list[tuple[list[str]]]]`
in `config.py`. In `maps.py` the list is split **by element type**:

```python
mapping["nodes_to_exclude"] = []
mapping["subgraphs_to_exclude"] = []
if q_config.exclude is not None and len(q_config.exclude) > 0:
    for tmp in q_config.exclude:
        if isinstance(tmp, str):
            mapping["nodes_to_exclude"].append(tmp)
        if isinstance(tmp, tuple):
            mapping["subgraphs_to_exclude"].append(tmp)
```

Note the two independent `if`s and the absence of an `else`. **An element that
is neither a `str` nor a `tuple` is silently discarded.** A `list` is not a
`tuple` — writing `exclude=[[["start"], ["end"]]]` compiles, runs, excludes
nothing, and reports no error. This is the most expensive five minutes you can
lose in this step.

A separate pair of parameters, `input_nodes` / `output_nodes`, is a third
mechanism that does not flow through `exclude` at all.

| Mechanism | Form | Semantics | Use when |
|---|---|---|---|
| `nodes_to_exclude` | `"node_name"` (str element of `exclude`) | Exactly those nodes stay float | You have a short, known list of problem nodes |
| `subgraphs_to_exclude` | `(["start"...], ["end"...])` (tuple element of `exclude`) | Reverse DFS from each end node back to the start nodes; everything reached stays float | **Post-processing tails.** The normal choice. |
| `input_nodes` / `output_nodes` | top-level `quantize_static` params | Topological-index slicing: everything *before* `input_nodes` / *after* `output_nodes` in sorted node order stays float | You want one global quantization window, not a carve-out |

A fourth, lighter tool exists for a related but different problem:
`OpTypesToExcludeOutputQuantization` and `NodesToExcludeOutputQuantization`
(both in the full quant-config feature appendix). These keep the node quantized
but skip the QDQ pair on
its *output*. Reach for them when a single op's output range is the problem, not
when a whole region must stay in float.

All of these converge on one `nodes_to_exclude` list at
one point in `quantize.py`, which is where you would set a breakpoint to see what
actually got excluded.

### The `input_nodes` / `output_nodes` trap

`get_exclude_nodes()` in `quant_utils.py` does **not** traverse the
graph. It topologically sorts the nodes into `name_list`, finds your node's
index, and slices:

```python
index = name_list.index(name)
exclude_nodes_i = name_list[:index]      # everything earlier in sorted order
```

Position in a topological ordering is not the same as reachability. On a graph
with parallel branches, "everything before node X in sorted order" sweeps in
nodes from sibling branches that have no path to X at all. For a linear graph
this is fine; for a multi-branch detection head it will exclude far more than
you intended, silently.

Also note: when a name is not found, `get_exclude_nodes` only logs

```text
Fail to find the {name} in the model, the input_nodes {input_nodes} did not take effect
```

and continues. A typo degrades to a warning, not an error.

**Recommendation:** use `subgraphs_to_exclude` for post-processing. Reserve
`input_nodes`/`output_nodes` for the genuinely global case — for example,
quantizing only the middle of a model whose first and last layers must stay
float.

---

## 3. `match_subgraphs` semantics

This is the function behind the tuple form
(`match_subgraphs` in `quant_utils.py`). Four properties matter.

**Both endpoints are inclusive.** The first thing the function does per subgraph
is

```python
exclude_nodes_list.extend(start_nodes_list)
exclude_nodes_list.extend(end_nodes_list)
```

Your start nodes and end nodes are themselves excluded. Pick the start node as
the *first node you want to stay float*, not the last quantized node before it.

**Traversal runs backward.** For each end node, a DFS walks `node.input` →
producing node, recursing upward until it hits a start node or a graph input.
You are describing the region by its *downstream* boundary and letting Quark
discover the rest.

**The subgraph must be closed.** If any backward path from an end node reaches a
model input without first passing through a start node, the function raises:

```text
ValueError: Please verify that the value of parameter subgraphs_to_exclude
[...] is valid by ensuring that its start and end nodes form a closed subgraph.
```

This is the most common authoring error, and the message is accurate: you have
left a branch unterminated. Every path into the region needs a start node on it.

**Multi-branch heads need every branch entry listed.** Detection heads are
rarely a single chain. A typical tail is three parallel scale branches that
converge at a `Concat`. One end node, three start nodes:

```python
subgraphs_to_exclude = [
    (
        ["/head/branch0/Transpose",     # start of branch 0
         "/head/branch1/Transpose",     # start of branch 1
         "/head/branch2/Transpose"],    # start of branch 2
        ["/head/Concat_9"],             # where they converge
    )
]
```

Omit one start node and the DFS runs past it, up through that branch's neck and
backbone, and out to the model input — producing the closed-subgraph
`ValueError`. Treat that error as "you missed a branch," not "your end node is
wrong."

### The early-return trap

One more property, which the four above do not predict. Inside the DFS, the
loop over a node's inputs **returns** — not `continue`s — as soon as one input
comes from a start node, a model input, or an already-visited tensor. The
remaining inputs of that node are never walked. A tail node that is reachable
only through a later input of such a node is silently left quantized, and which
nodes are missed depends on input order.

This is not hypothetical. On a yolov7-tiny export, the `(start, end)` pair that
describes its 55-node decode tail excludes 52 of them; on a yolov10b export, 35 of
36. No error is raised.

Two consequences for this skill:

- `scripts/inspect_model.py` proposes the tail as an **explicit node list**
  (`{"nodes": [...]}`), which `nodes_to_exclude` honours exactly, and reports what
  the `(start, end)` form would miss (`subgraph_form.misses`).
- If you hand-write a `(start, end)` pair, check its coverage the same way:
  call `match_subgraphs(model, [(start, end)])` and compare the result against the
  nodes you meant to exclude.

---

## 4. Finding the boundary nodes

Node names like `/head/branch0/Transpose` are exporter-generated and model
specific. You cannot guess them. Four ways to get them, cheapest first.

### 4a. Dump the topological node list

Fastest for a first look. Post-processing nodes cluster at the end of
topological order and are dominated by shape/arithmetic op types rather than
`Conv`/`MatMul`:

```python
import onnx
from collections import Counter

model = onnx.load("model.onnx")
nodes = list(model.graph.node)

print("last 60 nodes in graph order:")
for n in nodes[-60:]:
    print(f"  {n.op_type:<20} {n.name}")

print("\nop-type histogram of the last 60:")
print(Counter(n.op_type for n in nodes[-60:]))
```

The boundary usually announces itself: a run of `Conv` ends, and a run of
`Reshape` / `Transpose` / `Concat` / `Mul` / `Add` / `Exp` / `Slice` /
`Sigmoid` begins. The last `Conv` in each branch is typically the last thing you
*want* quantized, so the node right after it is your start node.

### 4b. Netron

Open the `.onnx` in [Netron](https://netron.app) and scroll to the output.
Visual inspection is the most reliable way to see how many parallel branches
converge and where. Click a node to read its exact `name` field. Worth doing
once per architecture even if you then script it.

### 4c. A named block decomposition of the graph

Group the nodes into named functional blocks — backbone, neck, head — and emit
the grouping as a reviewable JSON artifact rather than a one-off print. This
answers the question directly ("which nodes belong to the head?"), works on both
float and quantized graphs if you anchor boundaries on compute nodes rather than
on Q/DQ wrappers, and leaves the boundary decision recorded for review. Worth
the extra step when the graph is large enough that manual inspection is
unpleasant, or when the exclusion will be revisited later.

### 4d. `dump_model` divergence analysis

When the boundary is genuinely ambiguous, locate it empirically: dump both float
and quantized per-node outputs and find where they first diverge.

```python
import quark.onnx

quark.onnx.dump_model(
    "quantized.onnx",
    dump_data_reader=calib_data_reader,   # batch_size=1 recommended
    dump_float=True,
    output_dir="./dump_results",
)
```

Results land in `output_dir` as `<output_name>.bin/.txt` for the quantized path
and `<output_name>_float.bin/.txt` for the float path (`/` in node names becomes
`_`). Compare pairs, walk forward, and the node where relative error jumps by an
order of magnitude is your boundary. Note `dump_float=True` can consume a lot of
disk.

---

## 5. Worked example

Adapted from Quark's bundled YOLO quantization example, for YOLOX-s —
the canonical multi-branch case:

```python
from quark.onnx import ModelQuantizer, QConfig, QLayerConfig, XInt8Spec, CLEConfig

if model_name == "yolox_s":
    subgraphs_to_exclude = [
        (
            [
                "/_head/_modules_list.14/Transpose",
                "/_head/_modules_list.14/Transpose_1",
                "/_head/_modules_list.14/Transpose_2",
            ],
            ["/_head/_modules_list.14/Concat_9"],
        )
    ]
else:
    subgraphs_to_exclude = []

config = QConfig(
    global_config=QLayerConfig(activation=XInt8Spec(), weight=XInt8Spec()),
    algo_config=[CLEConfig()],
    EnableNPUCnn=True,
    exclude=subgraphs_to_exclude,
)

quantizer = ModelQuantizer(config)
quantizer.quantize_model(input_model_path, quantized_model_path, dr)
```

Reading it against §3:

- **Three start nodes, one end node.** YOLOX decodes at three feature-map
  scales. Each branch enters the tail at its own `Transpose`; all three meet at
  `Concat_9`.
- **The `Transpose` nodes stay float**, because start nodes are inclusive.
- **Everything between them stays float**: the per-branch reshape, the
  box/objectness/class splits, the sigmoid activations, the grid arithmetic.
- **Dropping any one of the three starts** would send the DFS up that branch
  into the backbone and trigger the closed-subgraph `ValueError`.
- **It is a `tuple`**, not a list — which is what routes it to
  `subgraphs_to_exclude` rather than being discarded.

The same shape transfers directly to YOLOv5/v8 heads, FPN/PAN necks with
multi-scale outputs, and DBNet-style OCR heads where a binarization branch and a
threshold branch converge before the final output.

---

## 6. Verification

Excluding nothing and excluding correctly both run without error, so verify
rather than assume.

**Count QDQ nodes in the excluded span.** The direct check:

```python
import onnx

model = onnx.load("quantized.onnx")
tail = [n for n in model.graph.node
        if n.name.startswith("/_head/_modules_list.14/")]

qdq = [n for n in tail if n.op_type in ("QuantizeLinear", "DeQuantizeLinear")]
print(f"{len(tail)} nodes in tail, {len(qdq)} QDQ nodes")
# expect 0 QDQ strictly inside the region; a boundary pair at its
# entry is normal and expected
```

A QDQ pair at the *entry* to the excluded region is correct — that is the
transition from the quantized backbone back to float. QDQ nodes *inside* the
region mean the exclusion did not take.

**Read the quantizer's own summary.** `PrintSummary` defaults to True and
reports what was quantized. `DebugMode=True` adds per-node detail when the
summary is not enough.

**A/B the end-to-end metric.** `EvalMetrics=True` with an `EvalDataReader`
computes cosine similarity and L2 loss against the float model
— a quick numeric confirmation that the exclusion
helped, without standing up your full task metric.

**Confirm the model still loads and runs.** An over-broad exclusion can leave a
graph the downstream compiler refuses to partition. Catch that now, not at
deployment.

---

## 7. Pitfalls

1. **A `list` is not a `tuple`.** `exclude=[(["s"], ["e"])]` works;
   `exclude=[[["s"], ["e"]]]` silently excludes nothing (see §2). If
   your exclusion appears to have no effect, check this first.
2. **Unterminated branches raise the closed-subgraph `ValueError`.** The fix is
   almost always another start node, not a different end node.
3. **Start and end nodes are themselves excluded.** Off-by-one here means the
   last `Conv` you wanted quantized is not.
4. **`input_nodes`/`output_nodes` slice by topological index, not
   reachability** — and only warn on unknown names. Do not use them as a
   substitute for `subgraphs_to_exclude`.
5. **Excluded regions run in float at deployment.** The target compiler must
   accept a float subgraph, or it will partition the model and fall back for
   that region. Confirm your backend tolerates this before relying on it; for
   post-processing tails it almost always does, because the tail is small and
   often runs on CPU anyway.
6. **Over-exclusion is silent.** Excluding the whole head because the boundary
   was drawn too early gives up real quantization benefit and can mask a
   different root cause. Exclude the decode arithmetic, not the convolutions
   that feed it.
7. **Exclusion does not fix a calibration-data problem.** If the backbone was
   calibrated against misaligned preprocessing, excluding the tail improves the
   output without fixing it — a partially-recovered result that is easy to
   mistake for progress. Confirm the earlier playbook steps first.

---

## Upstream documentation

Pages in the published AMD Quark ONNX documentation, for the detail this file
compresses. They are not part of this skill.

- *Appendix: full quantization config features* — the full option list,
  including `OpTypesToExcludeOutputQuantization`
- *ONNX troubleshooting* — YOLO accuracy guidance, and the `Reshape`
  `RUNTIME_EXCEPTION` on ROI-head models (Mask R-CNN / Faster R-CNN)
- *Optional utilities* — the `dump_model` reference
