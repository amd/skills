# Graph preparation and alignment in Quark ONNX

Prior knowledge for the graph-preparation suggestions in Step 3 (search space)
of [`../SKILL.md`](../SKILL.md).

These options are easy to dismiss as deployment plumbing. Several of them change
accuracy directly, and several have defaults that are *derived* rather than
fixed — so "I left it at the default" is not a statement about what ran.

**Every default in the tables below is illustrative.** They describe one Quark
build and they move between releases — and §2 explains why several of them are
not constants at all. The authoritative answer is what the quantizer reports it
actually ran with:

```python
extra_options = {"PrintSummary": True, "DebugMode": True}
```

Never infer an effective default from a table; read it from the summary.

---

## 1. Where preprocessing sits

```text
float .onnx
   │
   ├─ preprocess / graph transforms      ← this document
   │     simplify, fuse, fold, convert, substitute
   │
   ├─ calibration                         ← ranges collected on the TRANSFORMED graph
   │
   ├─ quantization                        ← QDQ insertion, scale computation
   │
   ├─ postprocess                         ← alignment, QDQ removal, shape filling
   │
   └─ quantized .onnx
```

Two consequences of that ordering are worth internalizing.

**Calibration sees the transformed graph, not your original.** If a transform
fuses `Conv → BatchNorm` into a single `Conv`, calibration collects one range
for the fused output instead of two ranges for an intermediate that no longer
exists. This is usually good — fewer quantization points, and the fused weights
are better conditioned — but it means the node names you inspected in Netron may
not all survive to the quantized model. Node-name-based `exclude` lists are
written against the *pre*-transform graph and resolved before transforms run, so
they are safe; but verification scripts that look for specific node names in the
output must account for fusion.

**A graph with unknown shapes quantizes worse.** Several decisions — per-channel
axis selection, op-type eligibility, alignment — depend on knowing tensor
shapes. Shape inference is part of what `OptimizeModel` and `SimplifyModel` buy
you. Models exported with dynamic axes everywhere benefit noticeably from
`FixShapes`.

---

## 2. The conditional-default problem

Read this before you reason about any default in this document.

Many graph-prep defaults are computed from your other settings. The three
derivation rules that matter:

**Rule A — the NPU/ExtendedQDQ family.** `ConvertBNToConv`,
`ConvertReduceMeanToGlobalAvgPool`, `SplitLargeKernelPool`, and
`ConvertSplitToSlice` all default to **True** when any of:

- `enable_npu_cnn=True`, or
- `enable_npu_transformer=True`, or
- `quant_format` is `ExtendedQuantFormat.QDQ` *without*
  `BF16QDQToCast` / `EnableVaimlBF16` enabled.

Otherwise they default to **False**.

**Rule B — the alignment family.** `AlignConcat`, `AlignPool`, `AlignPad`, and
`AlignSlice` default to **True only when power-of-two scales are in use**
(i.e. XINT8-style configs); under float scales (A8W8, A16W8) they default to
**False**. `AlignTranspose` and `AlignReshape` default to **False** regardless.

**Rule C — BatchNorm folding follows model optimization.** `FoldBatchNorm`
mirrors the effective `optimize_model` flag. Note that several pipelines force
`optimize_model=False` internally — FP16 and crypto paths among them — which
also silently disables `FoldBatchNorm`. Relatedly, if the input model is
detected as FP16 and `ConvertFP16ToFP32` is not set, `QuantizeFP16` is
auto-enabled *and* `optimize_model` is forced False at runtime
(see `quark/onnx/quantization/quantize.py`).

**Practical consequence.** Switching from XINT8 to A8W8 does not only change the
scale format — it silently flips a dozen graph transforms and alignment passes.
A config that worked on one preset is not a config that works on another.

**Do not infer the effective config; read it.** `PrintSummary` defaults to True
and reports what the quantizer actually ran with. `DebugMode=True` expands it.
When an option "has no effect," confirm it was on before investigating further.

---

## 3. Fusion and simplification

These make the graph easier to quantize by reducing the number of quantization
points and improving the conditioning of what remains.

| Option | Default | Effect |
|---|---|---|
| `OptimizeModel` | True | ORT-level optimization and operator fusion before quantization. Fuses e.g. `Conv`/`ConvTranspose`/`Gemm` + `BatchNormalization`. |
| `SimplifyModel` | True | Simplifies via `onnxslim` — constant folding, dead-node elimination, shape inference. |
| `SimplifyModelOptions` | `{}` | kwargs passed straight to `onnxslim.slim()`, e.g. `{'skip_fusion_patterns': ['EliminationSlice'], 'model_check': True}`. |
| `FoldBatchNorm` | follows `optimize_model` | Folds BN into `Conv`/`ConvTranspose`/`Gemm`. Also folds BN after a `Concat` when all Concat inputs are such ops. |
| `ConvertBNToConv` | Rule A | Converts standalone BN to Conv. |
| `FoldRelu` | **False** | Folds ReLU into Conv under `ExtendedQuantFormat`. |
| `FuseLayerNorm` | True | Fuses a LayerNorm op set into one `LayerNorm`. |
| `FuseGelu` | True | Fuses a Gelu op set into one `Gelu`. |
| `FuseInstanceNorm` | True | Fuses a split InstanceNorm into one op. |
| `FuseL2Norm` | True | Fuses an L2Norm op set into one op. |
| `ConvertClipToRelu` | False | `Clip(min=0, …)` → `ReLU`. Some presets (e.g. `VINT8_CONFIG`) enable it. |
| `ReplaceClip6Relu` | False | `Clip(0,6)` → `ReLU`. **Only available when CLE is enabled.** |
| `SkipPreprocess` | False | Skips *all* of the above. Forced True when `ShapeShifterYaml` is set. |

**Why fusion helps accuracy.** An unfused `Conv → BatchNorm` pair quantizes the
Conv output, then applies BN in float, then quantizes again. That is two
quantization points where one suffices, and the intermediate Conv output
(pre-normalization) often has a far wider and more skewed range than the
post-BN result — so you spend precision on a tensor nobody needed.

**`FoldRelu` is off by default and worth testing.** Folding ReLU into the Conv
removes a quantization point on the activation and lets the quantizer exploit
the known non-negative output range. It is one of the cheapest flags to try.

**The >2 GB caveat.** ORT's optimization path cannot emit models above the 2 GB
protobuf limit. For large models, disable `OptimizeModel` (or preprocess
separately with external-data handling) and set
`use_external_data_format=True`.

---

## 4. Layout, opset, dtype and shape

| Option | Default | Notes |
|---|---|---|
| `ConvertNCHWToNHWC` | False | Recommended True for NCHW inputs targeting NPU. Also the fix for `index: 1 Got: 224 Expected: 3` when your calibration data is NHWC. |
| `ConvertFP16ToFP32` | False | Recommended True for FP16 input models. Requires `onnxslim`. |
| `ConvertOpsetVersion` | None | Retarget the model's opset. |
| `FixShapes` | — | Pin dynamic shapes, e.g. `'input_1:[1,224,224,3];output_1:[1,1000]'`. |
| `FillAllValueInfo` | False | Fills dtype/shape for all intermediate tensors after quantization. **Many downstream compilers require this** to infer shapes through the graph. |
| `RemoveInputInit` | True | Removes initializers that appear in graph inputs so they are treated as constants. Leaving them blocks const folding. |

Layout conversion changes node names and tensor layouts, so it interacts with
node-name-based exclusion. If you both convert layout and exclude by name,
verify the exclusion still resolves. The standalone NCHW→NHWC converter in
`docs/source/onnx/tools.rst` is an alternative when you would rather do the
conversion as a separate, inspectable step.

---

## 5. Op substitution for hardware (`SimulateDPU`)

`SimulateDPU` (default **True**) replaces operations with approximations
matching what the NPU/DPU actually implements, so that the quantized model
simulates deployment numerics rather than ideal ONNX semantics. It is consumed
by both the XINT8 NPU CNN path and the Extended QDQ path.

Sub-options, all gated on `SimulateDPU=True`:

| Option | Default |
|---|---|
| `ConvertLeakyReluToDPUVersion` | True |
| `ConvertSigmoidToHardSigmoid` | True |
| `ConvertHardSigmoidToDPUVersion` | True |
| `ConvertAvgPoolToDPUVersion` | True |
| `ConvertReduceMeanToDPUVersion` | True |
| `ConvertClipToDPUVersion` | False |
| `ConvertSoftmaxToDPUVersion` | False |

**These are not free.** `Sigmoid → HardSigmoid` is a piecewise-linear
approximation of a smooth curve; on a model whose output is sensitive to the
tails of a sigmoid, that substitution is a real accuracy cost that has nothing
to do with bit width. The same is true of DPU average-pool and softmax
approximations.

The important framing: if your target *is* the NPU, this substitution is going
to happen at deployment whether or not you simulate it. Turning `SimulateDPU`
off makes your measured accuracy better and your *deployed* accuracy unchanged —
i.e. it hides the problem rather than fixing it. Keep it on when measuring for
NPU deployment. Turn it off only to isolate how much of an observed drop is
attributable to op substitution versus quantization proper.

---

## 6. Quantization-position alignment

`NPULimitationCheck` (default **True**) runs an iterative adjustment loop that
moves quantization positions until hardware constraints are satisfied.
`MaxLoopNum` (default **5**) caps the iterations.

Two families run inside that loop.

**Shift adjustment** — `AdjustShiftCut`, `AdjustShiftBias`, `AdjustShiftRead`,
`AdjustShiftWrite`, `AdjustShiftSwish`, `AdjustHardSigmoid`, all default True.
These keep power-of-two shift amounts inside what the hardware can express.

**Alignment** — `AlignConcat`, `AlignPool`, `AlignPad`, `AlignSlice` (Rule B:
True under power-of-two scales, False otherwise), plus `AlignTranspose` and
`AlignReshape` (False).

### Why alignment is an accuracy issue, not just a hardware one

Consider a `Concat` with three inputs that were calibrated independently to
scales 0.01, 0.04, and 0.002. The concatenated tensor has one output scale. The
branch quantized at 0.002 now has its values re-expressed at a coarser scale and
loses most of its precision — purely because of what it was concatenated with.

`AlignConcat` forces the inputs to share a consistent quantization position so
this does not happen. The same reasoning covers `AlignPool` (pooling should not
change scale), `AlignPad` (padding value must be exactly representable, or you
pad with a slightly-wrong constant), and `AlignSlice`.

This failure is completely silent. Nothing errors; the model just quietly loses
a branch. On FPN/PAN necks and any architecture with heavy multi-scale
concatenation, it is one of the higher-yield things in this document.

**The float-scale gap.** Under A8W8/A16W8 these default to **False** (Rule B).
If your model is concat-heavy and you are on float scales, enabling
`AlignConcat` explicitly is worth a measurement.

Related, from a different category: `AlignEltwiseQuantType` (default False)
makes the weight of a `Mul`/`Add`/`Sub`/`Div`/`Min`/`Max` node adopt the
activation's quant type under `ExtendedQuantFormat.QDQ` with both NPU flags off.
Same class of problem — mismatched types across an elementwise op.

---

## 7. QDQ removal for compiler-fused patterns

Downstream compilers fuse patterns like `Conv → ReLU` into a single kernel. A
QDQ pair *between* the Conv and the ReLU describes a tensor that will never
exist at runtime — so simulating quantization there adds error the hardware does
not have.

| Option | Default | Pattern |
|---|---|---|
| `RemoveQDQConvRelu` | **True** | Conv/Add/Gemm → ReLU |
| `RemoveQDQConvClip` | **True** | Conv/Add/Gemm → Clip |
| `RemoveQDQConvLeakyRelu` | **True** | Conv/Add/Gemm → LeakyRelu |
| `RemoveQDQConvPRelu` | **True** | Conv/Add/Gemm → PRelu |
| `RemoveQDQConvGelu` | **False** | Conv/Add/Gemm → Gelu |
| `RemoveQDQConvSilu` | **False** | `Mul(x, Sigmoid(x))` preceded by a compute node |
| `RemoveQDQInstanceNorm` | False | InstanceNorm → ReLU/LeakyRelu/PRelu |
| `RemoveQDQMulAdd` | False | Mul → Add |
| `RemoveQDQBetweenOps` | None | Custom list of op-type pairs, e.g. `[("Conv","Relu")]` |
| `RemoveFusedQDQ` | False | Also remove fused forms (`BFPQuantizeDequantize`, `MXQuantizeDequantize`) when the above fire |

**`RemoveQDQConvSilu` deserves attention.** The appendix states the rationale
outright: because compilers fuse the SiLU pattern together with the preceding
compute node, quantization nodes inserted inside the Sigmoid path are
"redundant and can degrade accuracy." It defaults to **False**. SiLU is the
default activation across modern YOLO variants and many recent CNNs, so on those
architectures this is a free, one-flag experiment that the defaults do not give
you.

`RemoveQDQConvGelu` is the same argument for transformer-style blocks, also
defaulting to False.

**Caveat.** These are correct only if your compiler really does fuse the
pattern. Removing QDQ for a fusion that does not happen means the runtime
computes an unquantized intermediate your calibration never accounted for.
Confirm against your backend before enabling the non-default ones.

---

## 8. Initializer handling

A shared initializer — one weight tensor consumed by several nodes — forces a
single quantization scale across all its consumers. When those consumers have
different activation ranges, one scale cannot serve all of them.

| Option | Default | Effect |
|---|---|---|
| `CopySharedInit` | None | Duplicate shared initializers for the listed op types so each consumer quantizes independently. `None` skips; `[]` applies to all op types present. |
| `CopyBiasInit` | `["Conv", "ConvTranspose", "Gemm"]` | Same, for bias initializers. **Only runs when both activation and weight are int8/int16** (A8W8, A16W8); skipped otherwise. |
| `RemoveInputInit` | True | See §4. |

`CopySharedInit` costs model size — you are duplicating weights — in exchange
for per-consumer scales. Worth trying on weight-sharing architectures (tied
embeddings, Siamese branches, repeated blocks with shared parameters) when
per-channel granularity alone has not closed the gap.

---

## 9. ShapeShifter: the declarative alternative

Rather than driving transforms through a dozen boolean `extra_options`, you can
hand Quark a YAML pass list.

```python
extra_options = {"ShapeShifterYaml": "/path/to/shapeshifter.yaml"}
```

or use one of the five built-in presets by name: `"xint8"`, `"a8w8"`,
`"a16w8"`, `"bf16"`, `"bfp16"` (these populate the preprocess group only).

The YAML supports two groups, either of which may be omitted:

- `preprocess_passes` — applied to the float model before quantization.
- `postprocess_passes` — applied to the quantized Q/DQ model, as an additional
  stage on top of the flag-driven postprocessing.

Three behaviours to know:

1. **Setting `ShapeShifterYaml` forces `SkipPreprocess=True`.** The YAML
   replaces the flag-driven preprocessing; it does not layer on top of it. If
   you were relying on a default-True transform like `FuseLayerNorm`, it is now
   your YAML's job to include it.
2. **The intermediate float model is saved.** After the preprocess group runs,
   the transformed float model is written to the YAML's optional
   `preprocessed_model_path`, or to `<input_model_name>_preprocessed.onnx`
   beside the input. This is genuinely useful: you get an inspectable artifact
   showing exactly what calibration will see.
3. **`PreprocessYAML` is deprecated.** It is a preprocess-only alias for
   `ShapeShifterYaml` and will be removed. Use `ShapeShifterYaml`.

**When to prefer ShapeShifter:** you need a specific, ordered pass list; you
want the transform step reviewable and version-controlled separately from the
quantization config; or you want to run and inspect transforms without
quantizing at all.

**When to prefer the flags:** you are changing one or two things from a working
preset. The flags are a smaller diff.

Quark also ships a CLI for applying ShapeShifter passes to an `.onnx` outside a
full quantization run, which is the fastest way to iterate on a pass list:

```bash
quark-cli shapeshifter --help
```

---

## 10. Verification

**Read the effective config.** `PrintSummary` (default True) reports what the
quantizer ran with — the only reliable way to resolve the conditional defaults
in §2. `DebugMode=True` for more.

**Inspect the preprocessed float model.** With `ShapeShifterYaml`, the
intermediate is written to disk; open it and confirm the fusions you expected
actually happened. Without it, compare node counts and op-type histograms
before and after.

**A/B numerically.** `EvalMetrics=True` plus an `EvalDataReader` gives cosine
similarity and L2 loss against the float model — enough to rank two flag
settings without standing up the full task metric.

**One flag per run.** These options interact heavily: `SimulateDPU` gates seven
sub-options, `NPULimitationCheck` gates thirteen, `ShapeShifterYaml` disables
the entire preprocess group, and `ReplaceClip6Relu` requires CLE. Changing two
at once produces a result you cannot attribute.

**Confirm the quantized model still loads.** Transform and alignment changes can
produce a graph your downstream compiler rejects. Catch that here.

---

## Quick triage

| Symptom | Look at |
|---|---|
| Concat/FPN-heavy model, unexplained loss | `AlignConcat` (§6) — default False under float scales |
| SiLU/Gelu activations, modern CNN or YOLO | `RemoveQDQConvSilu` / `RemoveQDQConvGelu` (§7) — both default False |
| Config worked on XINT8, broke on A8W8 | Rules A and B (§2) — a dozen defaults flipped |
| Downstream compiler cannot infer shapes | `FillAllValueInfo`, `FixShapes` (§4) |
| `index: 1 Got: 224 Expected: 3` | `ConvertNCHWToNHWC` (§4) — or fix the data reader |
| Accuracy fine in Quark, bad on NPU | `SimulateDPU` (§5) — you may have measured without it |
| Weight-sharing model, per-channel did not help | `CopySharedInit` (§8) |
| >2 GB model fails during optimization | Disable `OptimizeModel`, set `use_external_data_format=True` (§3) |

---

## Upstream documentation

Pages in the published AMD Quark ONNX documentation, for the detail this file
compresses. They are not part of this skill.

- *Appendix: full quantization config features* — the authoritative option list,
  categories 1 (Preprocessing & Graph Optimization), 3 (QDQ Node Management),
  7 (DPU/NPU Hardware Adaptation), 10 (Runtime & Infrastructure)
- *Quark ShapeShifter* — the pass reference
- *Tools* — the standalone NCHW→NHWC converter and other utilities
- *ONNX troubleshooting* — config and deployment failures
