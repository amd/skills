# Complete example: XINT8 PTQ for ResNet-50 (CLI mode)

This walkthrough shows `quark-onnx-ptq` in CLI mode — a single-input image
classifier whose preprocessing matches the CLI's built-in reader. Values
discovered from the model are shown as run-specific evidence, not universal
constants.

```text
User: "Quantize ./models/resnet50.onnx with XINT8 for Ryzen AI, calibrate on
       ./calib/imagenet-subset, output to ./models/resnet50_xint8.onnx"

Step 1 — Model intake

Read the graph without loading external data and write model_analysis.json:

  Model path:        /abs/models/resnet50.onnx
  File size:         <measured>   external data: <yes/no, files>
  IR / opsets:       <values read from the model>
  Node domains:      <list, or none>
  Architecture:      cnn  (Conv-dominated, <n> Conv vs <n> MatMul)
  Input:             <name>: <dtype> <shape>
  Output:            <name>: <dtype> <shape>
  Dynamic dims:      <value>
  Quantizable ops:   Conv=<n>, Gemm=<n>, MatMul=<n>  (linear_layer_count=<sum>)
  Already QDQ:       <value>    Quark custom ops: <value>
  Risks:             <e.g. NCHW inputs while target is NPU CNN>

CHECKPOINT 1: "Is this model analysis correct?"

Step 2 — Quantization plan

  | Decision                 | Value                | Reason                        |
  |--------------------------|----------------------|-------------------------------|
  | global_scheme            | XINT8                | User requested XINT8 for NPU  |
  | deployment_target        | npu_cnn              | Ryzen AI deployment           |
  | calibration.method       | <preset default>     | XINT8 already uses PoF2       |
  | calibration.data_source  | /abs/calib/imagenet-subset | ImageFolder layout      |
  | calibration.image_dim    | 224                  | Model's spatial input         |
  | calibration.data_size    | <folder contents>    | Image reader consumes folder  |
  | algorithm                | null                  | Baseline first               |
  | exclude_layers           | []                   | None identified               |
  | layer_quant_config       | {}                   | No subgraph exclusions        |
  | use_external_data_format | false                | Model well under 2 GB         |
  | execution_providers      | ["CPUExecutionProvider"] | CLI mode calibrates on CPU |
  | execution_mode           | cli                  | Single input, ImageFolder,    |
  |                          |                      | standard ImageNet transform   |
  | evaluation_intent        | none                 | Stop at quantized output      |

Confirm the preset name resolves in the installed package before writing it:

  python3 -c "from quark.onnx.quantization.config.custom_config import \
      get_default_config; print(get_default_config('XINT8').calibrate_method)"

Write quant_plan.json with requires_confirmation=true.

CHECKPOINT 2: "Confirm this plan or tell me what to change."

After confirmation, set requires_confirmation=false.

Step 3 — Mode, manifest, and exact command

Execution mode: cli. The graph has one input, the calibration folder is in
class-subdirectory layout, and the model uses standard ImageNet preprocessing.

State the two CLI-mode consequences explicitly before the gate:
  - calibration runs on CPU regardless of the machine's accelerator;
  - the image reader consumes the whole folder; --num_calib_data does not
    apply to it.

Verify the environment per environment.md, then write run_manifest.yaml and
show:

  quark-cli onnx-ptq \
    --input_model_path  "/abs/models/resnet50.onnx" \
    --output_model_path "/abs/models/resnet50_xint8.onnx" \
    --config "XINT8" \
    --calib_data_path "/abs/calib/imagenet-subset" \
    --calib_image_dim "224"

CHECKPOINT 3: "Shall I run this exact command?"

Step 4 — Execute and verify

Only after an explicit "yes", run the command. Inspect the actual output
instead of assuming file names, size, or metrics:

  Status:        <exit status>
  Output:        /abs/models/resnet50_xint8.onnx
  Size:          <measured, vs measured input size>
  External data: <observed>
  Quantization:  <observed QuantizeLinear/DequantizeLinear counts and any
                  com.amd.quark domain nodes>

Update run_manifest.yaml with observed results.

CHECKPOINT 4: "Does this verified output meet your request?"
```

If the calibration folder turns out to be flat rather than class-subdirectory
layout, the reader's dataset refuses to construct. That is a mode decision, not
a bug: return to Checkpoint 3 in generated-script mode, or have the user
restructure the folder.

If accuracy is short of the target, return to Checkpoint 2 and add cross-layer
equalization, then fast finetune, in that order — one change at a time, with the
plan and manifest updated each time.

This workflow does not measure end-task accuracy. Top-1 or mAP numbers require a
separate evaluation run against the user's own dataset.
