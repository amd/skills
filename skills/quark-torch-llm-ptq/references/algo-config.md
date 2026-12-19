# Algorithm configs and model templates

Use this reference to write an AMD Quark algorithm config (AWQ, GPTQ, GPTAQ,
SmoothQuant, AutoSmoothQuant, Rotation, AutoRound, Qronos, SVDQuant) for a
target architecture, and to register an `LLMTemplate` for an architecture Quark
does not support yet. These configs look like free-form JSON but are tied to
the module names of one model's `nn.Module` tree: a config copied from another
model silently captures zero layers, or fails deep inside calibration.

Use it while planning a run, or on its own when the request is only for a
config or a template. [`quant-plan.md`](quant-plan.md) says how a finished
config reaches the run.

## Provenance

Maintainer source paths in the Quark repository:

- `quark/torch/quantization/config/config.py` (dataclass definitions)
- `quark/torch/quantization/config/algo_configs.py` (per-architecture default
  presets, `AWQ_MAP`/`GPTQ_MAP`/`GPTAQ_MAP`/`QRONOS_MAP`/`SQ_MAP`/
  `AUTOSMOOTHQUANT_MAP`/`ROTATION_MAP`/`AUTOROUND_MAP`)
- `quark/torch/algorithm/common.py`, `quark/torch/algorithm/utils/prepare.py`,
  `quark/torch/algorithm/utils/coverage.py`, `quark/torch/algorithm/svdquant/svdquant.py`
  (MoE naming and pattern matching)
- `quark/torch/quantization/config/template.py` (`LLMTemplate` class,
  `DEFAULT_TEMPLATES` dict)
- `quark/experimental/cli/register_template.py` (template JSON file)
- `test/test_for_torch/configs/moe_model/mixtral/awq_config.json` and
  `test/test_for_torch/configs/moe_model/mixtral/gptq_config.json` (the
  test-validated Mixtral examples below)
- `examples/torch/language_modeling/llm_ptq/quantize_quark.py` (custom-template
  scaffold)
- `docs/source/pytorch/user_guide_config_for_llm.rst`

These are provenance, not runtime paths, kept for maintainers who check this
document for drift. It is a snapshot: at runtime the installed package is
authoritative (rule 2 below).

## Rules to apply before writing anything

1. **Bit-width, group size, and symmetry never go in an algorithm config.**
   They come exclusively from the **scheme** string (e.g. `"int4_wo_128"`,
   `"uint4_wo_128"`) passed to `LLMTemplate.get_config(scheme=...)`. An
   `AWQConfig`, `GPTQConfig`, `SmoothQuantConfig`, `AutoSmoothQuantConfig`,
   `GPTAQConfig`, `AutoRoundConfig`, or `QronosConfig` has **no** `bits` /
   `group_size` / `symmetric` field — don't invent one. The **one exception**
   is `SVDQuantConfig`, which embeds `gptq_n_bits`, `gptq_group_size`,
   `gptq_symmetric` directly (for its own internal residual GPTQ step) and is
   normally used for diffusion-style models, not LLMs — see its default
   `exclude_patterns` (`time_embedding`, `conv_in`, `conv_out`, ...).
2. **Never trust a remembered list of supported schemes, algorithms, or
   models.** These evolve. Query the installed package before committing to a
   plan:

   ```python
   from quark.torch import LLMTemplate
   from quark.torch.quantization.config.algo_configs import get_supported_algorithm_types

   print(LLMTemplate.get_supported_schemes())
   print(get_supported_algorithm_types())
   print(LLMTemplate.list_available())  # registered model_type templates
   ```

3. **Algorithm configs come in distinct field shapes by family — do not mix
   them up.**
   - `scaling_layers` list-of-dicts family (`prev_op`/`layers`/`inp`/
     `module2inspect`): **AWQConfig, SmoothQuantConfig, AutoSmoothQuantConfig**.
   - Hessian-based family (`inside_layer_modules`/`model_decoder_layers`/
     `block_size`/`desc_act`/`static_groups`): **GPTQConfig, GPTAQConfig,
     QronosConfig**.
   - `RotationConfig` has its own `scaling_layers` shape — a dict keyed by
     `"first_layer"`/`"middle_layers"`/`"last_layer"`, **not** the list-of-dicts
     shape above. Do not reuse AWQ's `scaling_layers` example for Rotation.
   - `AutoRoundConfig` reuses `inside_layer_modules`/`model_decoder_layers` but
     needs no `scaling_layers` at all — it optimizes rounding via gradient
     descent, not activation statistics.
   - `SVDQuantConfig` is structurally unrelated to all of the above (no
     `model_decoder_layers`; uses `exclude_patterns` glob list instead).
4. **MoE layer names are globs, matched with `fnmatch`, not enumerated
   indices.** Write `"mlp.experts.*.down_proj"`, never
   `"mlp.experts.0.down_proj"`.
5. **A config is useless without the exact module names of the target
   architecture.** Before writing field values, read the model's actual
   `nn.Module` tree (`print(model)` or inspect `config.json` /
   `modeling_*.py` on the Hub) — don't assume Llama-style names
   (`self_attn.q_proj`, `mlp.gate_proj`) apply to an arbitrary architecture.
   `qwen` uses `attn.c_attn`; `chatglm` uses `self_attention.query_key_value`;
   `phi3` fuses `self_attn.qkv_proj`. Check an existing built-in preset for the
   same or a sibling architecture first.

## Writing a config

1. Check whether the `model_type` already has a registered template:
   `model_type in LLMTemplate.list_available()`. If not, register one first
   (see "Adding Quark support for a new model architecture" below): a template
   carries the exclusions and the attention layer names, whichever algorithm is
   applied later.
2. Pick the algorithm. When the user leaves it open, infer it from the scheme:
   weight-only INT4 suits the AWQ or GPTQ family; a diffusion model suits
   SVDQuant. Find its field list and a worked example for a similar
   architecture below, dense decoder or MoE.
3. Get the real submodule names when the architecture differs from every worked
   example: ask the user for `print(model)`, or read the architecture's
   `modeling_*.py`. For MoE, use `*` globs, never literal expert indices.
4. Write the config as a Python literal, such as
   `AWQConfig(scaling_layers=[...], model_decoder_layers="model.layers")`, or as
   the JSON form described under "Config as JSON". Do not add a field the
   dataclass does not have.
5. Say how it plugs in: `algo_configs={"awq": awq_config}` on
   `LLMTemplate.get_config(scheme=..., algorithm="awq", ...)`, or an
   `algorithm_configs` entry of a template. Several algorithms chain as
   `algorithm=["rotation", "gptq"]`, each with its own entry.

A request only for a config or a template ends here: hand over the config and
the note on how it plugs in. It runs no quantization and needs no workflow
artifacts.

None of the classes below carry `bits` / `group_size` / `symmetric`. Those
come from the quantization **scheme** string resolved by
`LLMTemplate.get_config(scheme=...)`, completely independent of the algorithm.
`SVDQuantConfig` is the sole exception (see its section).

---

## 1. `scaling_layers` list-of-dicts family: AWQ, SmoothQuant, AutoSmoothQuant

These three share the exact same `scaling_layers` entry shape:

```python
{
    "prev_op": str,               # module whose output is scaled (usually a norm or a prior linear)
    "layers": list[str],          # the linear(s) that consume that scaled activation
    "inp": str,                   # which of those linears' input activation is used to compute the scale
    "module2inspect": str,        # OPTIONAL: submodule to run a forward pass through to get fp16 reference output
}
```

Rules for `module2inspect`:

- **Required when `layers` has more than one entry** — Quark needs to know
  which submodule's forward pass to use as the shared probe point.
- If `layers` has exactly one entry, `module2inspect` may be omitted; it
  defaults to `layers[0]`.
- Giving `module2inspect: ""` means "the decoder layer itself" (used rarely,
  e.g. GPT-J's first entry inspects the whole block because QKV and the MLP
  fan out from the same input).

All three also take `model_decoder_layers: str` — dotted path to the list of
decoder blocks (e.g. `"model.layers"`, `"transformer.h"` for GPT-2-style,
`"model.decoder.layers"` for OPT).

### 1a. `AWQConfig`

```python
from quark.torch.quantization.config.config import AWQConfig

awq_config = AWQConfig(
    scaling_layers=[
        {
            "prev_op": "input_layernorm",
            "layers": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            "inp": "self_attn.q_proj",
            "module2inspect": "self_attn",
        },
        {"prev_op": "self_attn.v_proj", "layers": ["self_attn.o_proj"], "inp": "self_attn.o_proj"},
        {
            "prev_op": "post_attention_layernorm",
            "layers": ["mlp.gate_proj", "mlp.up_proj"],
            "inp": "mlp.gate_proj",
            "module2inspect": "mlp",
        },
        {"prev_op": "mlp.up_proj", "layers": ["mlp.down_proj"], "inp": "mlp.down_proj"},
    ],
    model_decoder_layers="model.layers",
)
```

Fields: `name: str = "awq"`, `scaling_layers: list[dict] = []` (empty → "auto-detect", works
for many standard architectures but prefer being explicit for anything
unusual), `model_decoder_layers: str = ""`.

Real built-in preset for **Mixtral (MoE)**, from `AWQ_MAP["mixtral"]` — note
only attention is covered; MoE expert scaling for Mixtral's `w1/w2/w3` naming
is intentionally left to auto-detection in that preset:

```python
AWQConfig(
    scaling_layers=[
        {
            "prev_op": "input_layernorm",
            "layers": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            "inp": "self_attn.q_proj",
            "module2inspect": "self_attn",
        },
        {"prev_op": "self_attn.v_proj", "layers": ["self_attn.o_proj"], "inp": "self_attn.o_proj"},
    ],
    model_decoder_layers="model.layers",
)
```

A test-validated, fully-explicit Mixtral AWQ JSON (adds MoE expert scaling
using the model's real `w2`/`w3` naming):

```json
{
  "name": "awq",
  "scaling_layers": [
    {
      "prev_op": "input_layernorm",
      "layers": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
      "inp": "self_attn.q_proj",
      "module2inspect": "self_attn"
    },
    {"prev_op": "self_attn.v_proj", "layers": ["self_attn.o_proj"], "inp": "self_attn.o_proj"},
    {"prev_op": "w3", "layers": ["w2"], "inp": "w2", "module2inspect": "w2"}
  ],
  "model_decoder_layers": "model.layers"
}
```

Built-in preset for **Grok-1** shows the MoE-glob + `has_kwargs` pattern (see
"MoE naming conventions and pattern matching" below):

```python
AWQConfig(
    scaling_layers=[
        {
            "prev_op": "pre_attn_norm",
            "layers": ["attn.q_proj", "attn.k_proj", "attn.v_proj"],
            "inp": "attn.q_proj",
            "module2inspect": "attn",
            "has_kwargs": True,
        },
        {"prev_op": "attn.v_proj", "layers": ["attn.o_proj"], "inp": "attn.o_proj", "has_kwargs": False},
        {
            "prev_op": "pre_moe_norm",
            "layers": ["moe_block.experts.0.linear_v", "moe_block.experts.0.linear"],
            "inp": "moe_block",
            "module2inspect": "moe_block",
            "has_kwargs": False,
        },
        {"prev_op": "linear", "layers": ["moe_block.experts.*.linear_1"], "inp": "linear_1", "has_kwargs": False},
    ],
    model_decoder_layers="model.layers",
)
```

### 1b. `SmoothQuantConfig`

```python
from quark.torch.quantization.config.config import SmoothQuantConfig

smoothquant_config = SmoothQuantConfig(
    scaling_layers=[
        {
            "prev_op": "input_layernorm",
            "layers": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            "inp": "self_attn.q_proj",
            "module2inspect": "self_attn",
        },
        {
            "prev_op": "post_attention_layernorm",
            "layers": ["mlp.gate_proj", "mlp.up_proj"],
            "inp": "mlp.gate_proj",
            "module2inspect": "mlp",
        },
    ],
    model_decoder_layers="model.layers",
)
```

Extra fields vs. AWQ: `alpha: float = 1` (smoothing-migration strength),
`scale_clamp_min: float = 1e-3`. `scaling_layers` may again be left `[]` for
auto-detection.

### 1c. `AutoSmoothQuantConfig`

Same `scaling_layers` shape as SmoothQuant, plus it typically needs the
`o_proj`/`down_proj` entries explicitly listed too (since its scale search
benefits from every linear being covered, not just the norm-adjacent ones):

```python
from quark.torch.quantization.config.config import AutoSmoothQuantConfig

autosmoothquant_config = AutoSmoothQuantConfig(
    model_decoder_layers="model.layers",
    scaling_layers=[
        {
            "prev_op": "input_layernorm",
            "layers": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            "inp": "self_attn.q_proj",
            "module2inspect": "self_attn",
        },
        {"prev_op": "self_attn.v_proj", "layers": ["self_attn.o_proj"], "inp": "self_attn.o_proj"},
        {
            "prev_op": "post_attention_layernorm",
            "layers": ["mlp.gate_proj", "mlp.up_proj"],
            "inp": "mlp.gate_proj",
            "module2inspect": "mlp",
        },
        {"prev_op": "mlp.up_proj", "layers": ["mlp.down_proj"], "inp": "mlp.down_proj"},
    ],
)
```

Fields: `name: str = "autosmoothquant"`, `scaling_layers: list[dict] | None = None`,
`model_decoder_layers: str | None = None`, `compute_scale_loss: str | None = "MSE"`
(or `"MAE"`).

---

## 2. Hessian-based family: GPTQ, GPTAQ, Qronos

Shared shape — these quantize column-blocks using a Hessian computed from
calibration activations, so they need the flat list of linear submodule names
inside each decoder block, not a `prev_op`/`inp` scaling graph:

```python
{
    "inside_layer_modules": list[str],  # dotted paths relative to one decoder block
    "model_decoder_layers": str,        # dotted path to the decoder block list
    "block_size": int = 128,
    "damp_percent": float = 0.01,       # GPTQ/GPTAQ only (not Qronos)
    "desc_act": bool = True,
    "static_groups": bool = True,       # Quark export only supports True
}
```

`desc_act=True` requires `static_groups=True` — all three raise `ValueError`
otherwise; set `desc_act=False` if you need `static_groups=False`.

### 2a. `GPTQConfig`

```python
from quark.torch.quantization.config.config import GPTQConfig

gptq_config = GPTQConfig(
    inside_layer_modules=[
        "self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.o_proj",
        "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj",
    ],
    model_decoder_layers="model.layers",
)
```

Only `GPTQConfig` has `importance_weighting: bool | None = None`, which weights
the quantizer's own search by the diagonal of the Hessian (the imatrix of the
layer input):

- `None`: only the GGUF block formats are weighted (`gguf_iq2_xxs` and
  `gguf_iq2_xs` need it); `gguf_q4_0`/`gguf_q4_1`/`gguf_q5_0`/`gguf_q5_1` stay
  unweighted, because their weighting uses statistics of the whole row.
- `True`: per-group integer weights also get their static group scales from the
  importance-weighted search of `imatrix_apply`. Needs `static_groups=True`;
  raises for those four GGUF formats. Validated on 4-bit weights with group
  size 128.
- `False`: no weighting; the GGUF formats that need an importance matrix raise.

Built-in presets differ a lot by architecture family — pattern-match against
the closest one instead of assuming Llama names:

- `qwen` (fused QKV, GPT-2-style): `inside_layer_modules=["attn.c_attn", "mlp.w2", "mlp.w1", "mlp.c_proj"]`, `model_decoder_layers="transformer.h"`.
- `opt`: `["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.out_proj", "fc1", "fc2"]`, `model_decoder_layers="model.decoder.layers"`.
- `phi3` (fused qkv + fused gate_up): `["self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj"]`.
- `chatglm`: `["self_attention.query_key_value", "self_attention.dense", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h"]`, `model_decoder_layers="transformer.encoder.layers"`.
- `deepseek` (MLA + MoE with shared experts): uses glob MoE patterns, see below.
- `mixtral` (MoE, attention-only default): `["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.o_proj"]`.

Real MoE-expert-aware example, test-validated (uses the model's actual fused
`experts.gate_up_proj` / `experts.down_proj` tensor names):

```json
{
  "name": "gptq",
  "inside_layer_modules": [
    "self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.o_proj",
    "experts.gate_up_proj", "experts.down_proj"
  ],
  "model_decoder_layers": "model.layers",
  "block_size": 8
}
```

DeepSeek's built-in preset shows unfused per-expert glob naming instead:

```python
GPTQConfig(
    inside_layer_modules=[
        "self_attn.q_a_proj", "self_attn.q_b_proj", "self_attn.kv_a_proj_with_mqa",
        "self_attn.kv_b_proj", "self_attn.o_proj",
        "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj",
        "mlp.experts.*.up_proj", "mlp.experts.*.gate_proj", "mlp.experts.*.down_proj",
        "mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj", "mlp.shared_experts.down_proj",
    ],
    model_decoder_layers="model.layers",
    desc_act=True,
)
```

### 2b. `GPTAQConfig`

Identical shape to GPTQ plus one extra field, `alpha: float = 0.25`
(GPTAQ-specific dampening term). `name` defaults to `"gptaq"`.

```python
from quark.torch.quantization.config.config import GPTAQConfig

gptaq_config = GPTAQConfig(
    inside_layer_modules=[
        "self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.o_proj",
        "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj",
    ],
    model_decoder_layers="model.layers",
)
```

### 2c. `QronosConfig`

Same core fields as GPTQ, but `inside_layer_modules` and `model_decoder_layers`
are **required positional fields** (no default), plus `alpha: float = 1e-3`
(matrix-inversion dampening — distinct meaning from GPTAQ's `alpha`) and
`beta: float = 1e4` (Cholesky stabilization). No `damp_percent` field.

```python
from quark.torch.quantization.config.config import QronosConfig

qronos_config = QronosConfig(
    inside_layer_modules=[
        "self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.o_proj",
        "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj",
    ],
    model_decoder_layers="model.layers",
)
```

---

## 3. `RotationConfig` (SpinQuant-style) — its own `scaling_layers` shape

**Do not reuse the AWQ/SmoothQuant `scaling_layers` shape here.** Rotation's
`scaling_layers` is a `dict` with exactly three keys —
`"first_layer"` / `"middle_layers"` / `"last_layer"` — each a list of dicts
with:

```python
{
    "prev_modules": list[str],   # optional/unused for online R1
    "norm_module": str,          # optional/unused for online R1
    "next_modules": list[str],   # optional/unused for online R1
    "target_modules": list[str], # only meaningful for online R1 (e.g. skip MoE router)
}
```

Offline rotation example (Llama-style):

```python
from quark.torch.quantization.config.config import RotationConfig

scaling_layers = {
    "first_layer": [
        {
            "prev_modules": ["model.embed_tokens"],
            "norm_module": "model.layers.layer_id.input_layernorm",
            "next_modules": [
                "model.layers.layer_id.self_attn.q_proj",
                "model.layers.layer_id.self_attn.k_proj",
                "model.layers.layer_id.self_attn.v_proj",
            ],
        },
        {
            "prev_modules": ["model.layers.layer_id.self_attn.o_proj"],
            "norm_module": "model.layers.layer_id.post_attention_layernorm",
            "next_modules": ["model.layers.layer_id.mlp.up_proj", "model.layers.layer_id.mlp.gate_proj"],
        },
    ],
    "middle_layers": [
        {
            "prev_modules": ["model.layers.pre_layer_id.mlp.down_proj"],
            "norm_module": "model.layers.layer_id.input_layernorm",
            "next_modules": [
                "model.layers.layer_id.self_attn.q_proj",
                "model.layers.layer_id.self_attn.k_proj",
                "model.layers.layer_id.self_attn.v_proj",
            ],
        },
        {
            "prev_modules": ["model.layers.layer_id.self_attn.o_proj"],
            "norm_module": "model.layers.layer_id.post_attention_layernorm",
            "next_modules": ["model.layers.layer_id.mlp.up_proj", "model.layers.layer_id.mlp.gate_proj"],
        },
    ],
    "last_layer": [
        {
            "prev_modules": ["model.layers.layer_id.mlp.down_proj"],
            "norm_module": "model.norm",
            "next_modules": ["lm_head"],
        }
    ],
}

rotation_config = RotationConfig(
    model_decoder_layers="model.layers",
    v_proj="self_attn.v_proj",
    o_proj="self_attn.o_proj",
    self_attn="self_attn",
    mlp="mlp",
    scaling_layers=scaling_layers,
    r1=True,
    r2=True,
)
```

Note the literal tokens `layer_id` / `pre_layer_id` in the patterns above —
these are placeholders Quark substitutes per-block internally; keep them
exactly as spelled (they are not meant to be filled in with real indices).

Online-rotation variant replaces `prev_modules`/`norm_module`/`next_modules`
with just `target_modules`, and sets `online_r1_rotation=True`:

```python
scaling_layers = {
    "first_layer": [
        {"target_modules": ["model.layers.layer_id.self_attn.q_proj", "model.layers.layer_id.self_attn.k_proj", "model.layers.layer_id.self_attn.v_proj"]},
        {"target_modules": ["model.layers.layer_id.mlp.up_proj", "model.layers.layer_id.mlp.gate_proj"]},
    ],
    "middle_layers": [
        {"target_modules": ["model.layers.layer_id.self_attn.q_proj", "model.layers.layer_id.self_attn.k_proj", "model.layers.layer_id.self_attn.v_proj"]},
        {"target_modules": ["model.layers.layer_id.mlp.up_proj", "model.layers.layer_id.mlp.gate_proj"]},
    ],
    "last_layer": [{"target_modules": []}],
}
rotation_config = RotationConfig(
    model_decoder_layers="model.layers",
    v_proj="self_attn.v_proj", o_proj="self_attn.o_proj", self_attn="self_attn", mlp="mlp",
    scaling_layers=scaling_layers,
    r1=True, r2=True,
    online_r1_rotation=True,
    rotation_size=32,
)
```

Other fields: `r3` (needs KV-cache quantization to matter), `r4`,
`random_r1`/`random_r2` (random Hadamard, mutually exclusive with a custom
`rotation_size`), `backbone: str = "model"`, `trainable: bool = False`
(learned/SpinQuant rotation — not supported by the file2file export flow),
`train_smooth`, `smooth_positions`, `online_config: OnlineRotationConfig` (has
`shared_parallel: bool`, `online_rotation_layers`, `use_input_prescale`).

`RotationConfig` has real validation in `__post_init__` — e.g. `trainable=True`
with `r3=True` raises `NotImplementedError`; `random_r1/random_r2` with a
custom `rotation_size` raises `NotImplementedError`. If file2file (not the
full graph) quantization is the target flow, additional settings are rejected
by `validate_file_to_file()` (trainable rotation, `r3=True`, offline R1,
random Hadamard) — use the standard `ModelQuantizer.quantize_model` flow for
those, or `online_r1_rotation=True` for file2file R1.

---

## 4. `AutoRoundConfig`

No `scaling_layers` at all — reuses `inside_layer_modules` /
`model_decoder_layers` from the Hessian-based family shape, since it's a
per-block gradient-descent optimization over the same submodule set:

```python
from quark.torch.quantization.config.config import AutoRoundConfig

autoround_config = AutoRoundConfig(
    inside_layer_modules=[
        "self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.o_proj",
        "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj",
    ],
    model_decoder_layers="model.layers",
)
```

Hyperparameters (leave at defaults unless the user asks to tune):
`iters: int = 200`, `lr: float = 1/iters`, `enable_minmax_tuning: bool = True`,
`minmax_lr: float = 1/iters`, `batch_size: int = 8`.

A hybrid-architecture example (alternating full attention and gated linear
attention blocks, `qwen3_5` preset) shows that listing module names absent
from some blocks is safe — AutoRound simply skips what isn't present per
block:

```python
AutoRoundConfig(
    inside_layer_modules=[
        "self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.o_proj",
        "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a",
        "linear_attn.in_proj_b", "linear_attn.out_proj",
        # ... mlp entries
    ],
    model_decoder_layers="model.layers",
)
```

---

## 5. `SVDQuantConfig` — the one exception that embeds bit-width

Structurally unrelated to every config above: no `model_decoder_layers`, no
`scaling_layers`/`inside_layer_modules`. Used for SVD-based low-rank error
correction, typically on **diffusion-model-style architectures** (its default
`exclude_patterns` targets `time_embedding`/`add_time_proj`/`conv_in`/
`conv_out`/`time_proj` — UNet/DiT-specific module names, not LLM decoder
layers).

```python
from quark.torch.quantization.config.config import SVDQuantConfig

svdquant_config = SVDQuantConfig(
    svd_rank=32,
    search_alpha=False,   # True (default) searches per-layer alpha on calibration data; False uses smooth_alpha fixed
    min_layer_size=256,
    exclude_patterns=["time_embedding", "add_time_proj", "conv_in", "conv_out", "time_proj"],
)
```

Fields: `svd_rank: int = 32`, `smooth_alpha: float = 0.5`,
`search_alpha: bool = True`, `alpha_candidates: list[float] | None`,
`alpha_search_max_samples: int = 8`, `exclude_patterns: list[str]` (glob,
matched with `fnmatch.fnmatch`), `min_layer_size: int = 256`,
`use_gptq: bool = False` (quantize the SVD residual via GPTQ instead of RTN)
with its own `gptq_n_bits: int = 4`, `gptq_symmetric: bool = True`,
`gptq_group_size: int = -1`, `gptq_blocksize: int = 128`,
`gptq_percdamp: float = 0.01`, `gptq_actorder: bool = False` — these ARE
bit-width-carrying fields, unlike every other algorithm config, because
SVDQuant's residual-GPTQ step is self-contained rather than routed through a
`scheme=` string.

---

## Config as JSON

The JSON form uses the same snake_case field names as the Python constructor
above, plus a top-level `"name"` key matching the algorithm's default `name`
(e.g. `"awq"`, `"gptq"`, `"rotation"`). `load_quant_algo_config_from_file`
dispatches on that key, and so does each `algorithm_configs` entry of a
template JSON file. Every JSON key must match a real dataclass field — an
unknown key is an error, not a silent ignore. `SmoothQuantConfig` is named
`smooth` there, and `AutoRoundConfig` has no JSON form.

```json
{
  "name": "awq",
  "model_decoder_layers": "model.layers",
  "scaling_layers": [
    {
      "prev_op": "input_layernorm",
      "layers": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
      "inp": "self_attn.q_proj",
      "module2inspect": "self_attn"
    }
  ]
}
```

The installed `quark-cli torch-llm-ptq` takes this form inside the template
file given to `--template_file`. The `--quant_algo_config_file ALGO_NAME
CONFIG_FILE` option belongs to the example script `quantize_quark.py` in a
Quark source checkout, not to the installed CLI.

---

## MoE naming conventions and pattern matching

### Glob, not index, and which match function

Different code paths use slightly different matching:

- Most algorithm layer-name matching uses `fnmatch.filter(names, "*" + pattern)`
  or `fnmatch.fnmatch(name, pattern)` — standard shell-glob syntax: `*` matches
  any run of characters, `?` matches one.
- Because of the `"*" + pattern` prefixing used in several call sites, a bare
  suffix like `"down_proj"` already matches `mlp.experts.17.down_proj` without
  you adding a leading `*` yourself in some configs — but **always write the
  full pattern with explicit `*` wildcards anyway** (e.g.
  `"mlp.experts.*.down_proj"`) since not every call site auto-prefixes, and an
  explicit pattern is what every built-in preset actually uses.

**Never enumerate expert indices.** Wrong:

```python
"inside_layer_modules": ["mlp.experts.0.down_proj", "mlp.experts.1.down_proj", ...]
```

Right:

```python
"inside_layer_modules": ["mlp.experts.*.down_proj"]
```

A literal index pattern will silently fail to match any expert beyond the one
hardcoded — Quark does not error, it just quantizes nothing for the unmatched
experts (see "coverage" note below).

### Shared vs. routed experts

Many MoE architectures (DeepSeek-style) split FFN compute into routed experts
(`mlp.experts.*`) and one or more always-on shared experts
(`mlp.shared_experts.*`), plus a router/gate linear that is almost always
**excluded** from quantization (it needs full precision to route correctly).
Real built-in pattern, DeepSeek `GPTQConfig.inside_layer_modules`:

```python
[
    "self_attn.q_a_proj", "self_attn.q_b_proj", "self_attn.kv_a_proj_with_mqa",
    "self_attn.kv_b_proj", "self_attn.o_proj",
    "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj",       # dense "first N layers" variant
    "mlp.experts.*.up_proj", "mlp.experts.*.gate_proj", "mlp.experts.*.down_proj",
    "mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj", "mlp.shared_experts.down_proj",
]
```

Corresponding `LLMTemplate.exclude_layers_name` patterns for routers/gates,
from `DEFAULT_TEMPLATES`:

- `mixtral`: `["lm_head", "*.gate"]`
- `qwen2_moe`: `["lm_head", "*.gate", "*.shared_expert_gate"]`
- `qwen3_moe`: `["lm_head", "*.gate"]`
- `glm4_moe`: `["lm_head", "*mlp.gate", "*self_attn*", "*shared_experts.*", "*mlp.down_proj", "*mlp.gate_proj", "*mlp.up_proj"]`
  (this one excludes attention and the dense-layer MLP too — read the actual
  architecture before copying; GLM4-MoE apparently keeps early layers dense
  and unquantized by this default, or quantizes them via a different path —
  verify intent with the user rather than assuming).

### Fused expert tensors (gate_up_proj / down_proj as one tensor)

Some architectures (Mixtral-MoE-fused export variants, gemma4) store expert
weights as single fused tensors across all experts rather than per-expert
`nn.Linear` modules:

```python
"experts.gate_up_proj"   # shape (num_experts, 2*intermediate, hidden)
"experts.down_proj"      # shape (num_experts, hidden, intermediate)
```

These are referenced directly by name (no `*` needed — there's one tensor,
not one per expert), as seen in the real GPTQ Mixtral test config:

```json
"inside_layer_modules": [
    "self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.o_proj",
    "experts.gate_up_proj", "experts.down_proj"
]
```

If the on-disk safetensors checkpoint stores experts fused but the in-memory
`nn.Module` forward pass needs them unfused (or vice versa), that's handled by
`LLMTemplate.f2f_weight_converters` (a list of `WeightConverter` +
`SplitFusedExperts`/similar operations), not by the algorithm config — see
"Adding Quark support for a new model architecture" below.

### `module2inspect` and `has_kwargs` for MoE blocks (AWQ/SmoothQuant family)

When a `scaling_layers` entry's `layers` targets an MoE router/expert block
directly (Grok-1 style), `module2inspect` must point at a module whose forward
signature matches the block being probed, and `has_kwargs` tells Quark whether
to also forward the captured `**kwargs` (attention mask, position ids, etc.)
through that probe call — attention blocks generally need `has_kwargs: True`,
plain MLP/expert blocks generally need `has_kwargs: False`:

```python
{
    "prev_op": "pre_moe_norm",
    "layers": ["moe_block.experts.0.linear_v", "moe_block.experts.0.linear"],
    "inp": "moe_block",
    "module2inspect": "moe_block",
    "has_kwargs": False,
},
{"prev_op": "linear", "layers": ["moe_block.experts.*.linear_1"], "inp": "linear_1", "has_kwargs": False},
```

Note this Grok-1 preset mixes a literal `experts.0.*` (one representative
expert, used only to resolve `prev_op`/weight shape for that specific scaling
entry) with a glob `experts.*.linear_1` (applied to every expert) — read the
built-in preset carefully before assuming "no literal indices ever appears";
the glob is what matters for *coverage* across experts, a literal index can
still appear when an entry intentionally picks one structurally-representative
submodule rather than enumerating a quantization target.

### Silent non-coverage is the main failure mode

Quark has a coverage check specifically because an
unmatched MoE glob pattern does not raise — it just means that group of
modules receives no scale/calibration adjustment from the algorithm (they
still get quantized by the base scheme, just without the algorithm's
improvement). After writing a config for a MoE model, sanity-check coverage
instead of assuming the pattern worked:

```python
import fnmatch
candidate_names = [name for name, _ in model.named_modules()]
for pattern in my_inside_layer_modules_or_layers:
    matched = fnmatch.filter(candidate_names, "*" + pattern)
    if not matched:
        print(f"WARNING: pattern {pattern!r} matched nothing")
```

---

## Adding Quark support for a new model architecture

A `LLMTemplate` is per-architecture metadata Quark needs regardless of which
scheme/algorithm is eventually applied: which linears are the attention K/V/Q
projections (for KV-cache and attention quantization), which layers to never
quantize, and — optionally — per-architecture default algorithm configs and
checkpoint-level expert-tensor unfusing.

### Step 1 — Check whether a template already exists

Do this first, also when the user says the model type is unsupported: the
installed Quark may have it, and a template registered under a `model_type`
that already has one replaces it, with its exclusions and presets.

```python
from quark.torch import LLMTemplate
LLMTemplate.list_available()          # e.g. ['llama', 'opt', 'qwen', 'mistral', 'mixtral', ...]
```

`model_type` is read from the HF model's `model.config.model_type` (fallback:
`model.config.architectures[0]` when `model_type` is absent) — get this from
`config.json` on the Hub or in the local model directory, not guessed from the
repo name.

If `model_type` is already listed, you don't need a new template — go write
an algorithm config instead (section 1-5 above).

If it's missing, `LLMTemplate.get(model_type)` raises:

```text
ValueError: There is no model template defined for the model type '<model_type>'. Available templates: ...
```

### Step 2 — Write the `LLMTemplate`

Constructor (`LLMTemplate.__init__`), verified parameter names. The spellings
`kv_layer_name` and `exclude_layers` are **wrong**; the real parameters are
`kv_layers_name` and `exclude_layers_name`:

```python
LLMTemplate(
    model_type: str,
    kv_layers_name: list[str] | None = None,       # k_proj/v_proj glob patterns
    q_layer_name: str | list[str] | None = None,   # q_proj glob pattern(s)
    gate_up_layers_name: list[str] | None = None,  # default ["gate_proj", "up_proj"]; only matters for nvfp4 shared-scale defaults
    exclude_layers_name: list[str] = [],           # layers never quantized
    algorithm_configs: dict[str, AlgoConfig | None] | None = None,  # per-algorithm default presets
    f2f_weight_converters: list[WeightConverter] | None = None,     # file2file checkpoint transforms
)
```

Minimal real example (Kimi-K2, from the docs, parameter names corrected):

```python
from quark.torch import LLMTemplate

template = LLMTemplate(
    model_type="kimi_k2",
    kv_layers_name=["*kv_b_proj"],
    exclude_layers_name=["lm_head"],
)
LLMTemplate.register_template(template)
```

Another real minimal example (internlm2, from the example script's own
scaffold comment):

```python
internlm2_template = LLMTemplate(
    model_type="internlm2",
    kv_layers_name=["*wqkv"],
    q_layer_name="*wqkv",
    exclude_layers_name=["lm_head"],
)
LLMTemplate.register_template(internlm2_template)
```

#### How to fill in `kv_layers_name` / `q_layer_name`

Inspect the real HF `modeling_<arch>.py` (or `print(model)`) for the
attention projection names. Patterns observed across built-in templates —
pick the one matching the target architecture's actual attention
implementation, don't assume Llama-style separate `q_proj`/`k_proj`/`v_proj`:

| Architecture style | `kv_layers_name` | `q_layer_name` |
|---|---|---|
| Separate Q/K/V (Llama, Qwen2, Mistral, OPT, Phi, Gemma, Olmo, ...) | `["*k_proj", "*v_proj"]` | `"*q_proj"` |
| Fused QKV (Phi-3) | `["*qkv_proj"]` | `"*qkv_proj"` |
| Fused QKV (ChatGLM) | `["*query_key_value"]` | `"*query_key_value"` |
| Fused QKV (GPT-2-style, qwen v1) | `["*c_attn"]` | `"*c_attn"` |
| MLA (DeepSeek-V2/V3-style) | `["*kv_a_proj_with_mqa", "*kv_b_proj"]` | `"*q_a_proj"` |
| DBRX-style fused | `["*Wqkv"]` | (check sibling preset for this architecture) |
| Multimodal, decoder nested under a submodule (mllama, gemma4) | `["*language_model.*k_proj", "*language_model.*v_proj"]` | `"*language_model.*q_proj"` |

#### How to fill in `exclude_layers_name`

Almost every template excludes `lm_head` (or its architecture-specific name,
e.g. `transformer.output_layer` for ChatGLM) at minimum. Add more for:

- **MoE router/gate linears** — must stay unquantized to route correctly:
  `"*.gate"` (mixtral, qwen2_moe, qwen3_moe), `"*.shared_expert_gate"`
  (qwen2_moe), `"*mlp.gate"` (glm4_moe family).
- **Multimodal non-text-decoder towers** — vision/audio encoders and their
  projectors, which have entirely different quantization sensitivity than the
  text decoder: `"*vision_tower*"`, `"*embed_vision*"`, `"*audio_tower*"`,
  `"*embed_audio*"`, `"*multi_modal_projector*"`, `"*patch_embedding"`.
  **Verify the exact on-disk vs. in-memory spelling** — gemma4_unified's
  template deliberately lists both `"*embed_vision*"` (matches the in-memory
  `named_modules()` name after Transformers' internal rename) and
  `"*vision_embedder*"` (matches the raw safetensors key used by the
  file2file flow) because the two flows see different names for the same
  tensor.

Do not assume "every model excludes only `lm_head`" — check for MoE routers
and multimodal towers explicitly; the planning guidance in
[`quant-plan.md`](quant-plan.md) says the same.

#### `algorithm_configs` (optional)

Per-architecture default presets, so a user requesting `algorithm="awq"`
doesn't have to supply `algo_configs=` every time:

```python
LLMTemplate(
    model_type="internlm2",
    kv_layers_name=["*wqkv"],
    q_layer_name="*wqkv",
    exclude_layers_name=["lm_head"],
    algorithm_configs={
        "awq": AWQConfig(scaling_layers=[...], model_decoder_layers="model.layers"),
        "gptq": GPTQConfig(inside_layer_modules=[...], model_decoder_layers="model.layers"),
    },
)
```

If you skip this, calling `get_config(..., algorithm="awq")` on a template
with no default for that algorithm raises:

```text
NotImplementedError: No built-in awq configuration is available for the
'<model_type>' architecture. Pass a custom configuration via
algo_configs={'awq': <your AlgoConfig>} to LLMTemplate.get_config().
```

That is the designed recovery path — passing `algo_configs` directly to
`get_config()` always works even without editing the template, so a missing
per-architecture default is not a hard blocker, just a convenience gap.

#### `f2f_weight_converters` (optional, file2file / fused-MoE checkpoints only)

Only needed when the on-disk safetensors checkpoint stores MoE expert weights
as a single fused tensor per layer (shape `(num_experts, ...)`) but Quark's
file2file quantization path needs them unfused into one tensor per expert
to match the live `nn.Module` forward layout. Real example (gemma4):

```python
from quark.torch.quantization.config.template import WeightConverter, SplitFusedExperts

f2f_weight_converters = [
    WeightConverter(
        "gate_up_proj",
        ["gate_proj.weight", "up_proj.weight"],
        operations=[SplitFusedExperts(split_axis=0)],
    ),
    WeightConverter(
        "down_proj",
        ["down_proj.weight"],
        operations=[SplitFusedExperts(split_axis=0)],
    ),
]
```

Skip this entirely unless the architecture is MoE **and** uses fused expert
tensors on disk **and** the file2file (not standard in-memory) flow is the
target. Most new-template work does not need it.

### Step 3 — Register and use

```python
LLMTemplate.register_template(template)

template = LLMTemplate.get("internlm2")
config = template.get_config(scheme="int4_wo_128", algorithm="awq", kv_cache_scheme="fp8")
```

In this workflow the template reaches the run in one of two forms:

- Standard flow: a template JSON file passed to `quark-cli torch-llm-ptq` as
  `--template_file`. Its keys are `model_type` (required), `kv_layers_name`,
  `q_layer_name`, `gate_up_layers_name`, `exclude_layers_name`, and
  `algorithm_configs`; any other key is rejected, and its `model_type` must
  equal the model's. The CLI registers it before it loads the model.
- file2file flow: the `LLMTemplate(...)` and `register_template()` calls above,
  written into the generated script. Only this form can carry
  `f2f_weight_converters`.

```json
{
  "model_type": "internlm2",
  "kv_layers_name": ["*wqkv"],
  "q_layer_name": "*wqkv",
  "exclude_layers_name": ["lm_head"],
  "algorithm_configs": {
    "gptq": {"name": "gptq", "model_decoder_layers": "model.layers", "inside_layer_modules": ["..."]}
  }
}
```

Registering a template under a `model_type` that already has one replaces that
template as a whole. A file written only to add `algorithm_configs` must
restate the existing layer names and exclusions and give a config for every
algorithm the run names: the built-in configs of the other algorithms are gone
with the old template, and so are its `f2f_weight_converters`.

### Step 4 (optional) — Register a custom quantization scheme

Only needed if an existing scheme name (`int4_wo_128`, `fp8`, ...) doesn't
cover what's wanted — e.g. a bit-width/group-size/symmetry combination that
has no built-in name yet. This is unrelated to algorithm configs and to
`LLMTemplate` registration; it operates at the `QLayerConfig`/`DataTypeSpec`
level:

```python
from quark.torch.quantization.config.config import Int8PerTensorSpec, QLayerConfig
from quark.torch import LLMTemplate

quant_spec = Int8PerTensorSpec(
    observer_method="min_max",
    symmetric=True,
    scale_type="float",
    round_method="half_even",
    is_dynamic=False,
).to_quantization_spec()

global_config = QLayerConfig(weight=quant_spec)
LLMTemplate.register_scheme("custom_int8_wo", config=global_config)

template = LLMTemplate.get("llama")
config = template.get_config(scheme="custom_int8_wo")
```

`LLMTemplate.unregister_scheme(name)` reverses this. Verify the scheme isn't
already covered first with `LLMTemplate.get_supported_schemes()` (rule 2
above) — do not register a duplicate of an existing name.

### Checklist before declaring a new template done

1. `kv_layers_name` / `q_layer_name` match the real attention module names
   (verify against `print(model)` or the HF `modeling_*.py`, not assumption).
2. `exclude_layers_name` covers the LM head, any MoE router/gate, and any
   non-text-decoder submodule (vision/audio towers) — checked for both the
   in-memory and (if relevant) file2file naming.
3. If an algorithm will be requested without explicit `algo_configs=`, either
   add `algorithm_configs=` to the template or be ready to pass
   `algo_configs=` at `get_config()` call time every time.
4. `LLMTemplate.register_template(...)` is actually called before
   `LLMTemplate.get(model_type)` is used — a defined-but-unregistered template
   instance still raises "not supported".
