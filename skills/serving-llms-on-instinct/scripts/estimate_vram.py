"""
HuggingFace model size lookups for plan.py: weight memory (from safetensors
metadata or file sizes), config.json, and KV cache bytes per token.

Not a command-line tool; plan.py imports these helpers.
"""

import json
import urllib.request
import urllib.error

HF_BASE = "https://huggingface.co"

DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1,
    "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1,
}


def _fetch(url, token=None):
    headers = {"User-Agent": "serving-llms-on-instinct/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read()), None
    except urllib.error.HTTPError as e:
        if e.code == 401:
            return None, "Authentication required. Set HF_TOKEN for gated/private models."
        if e.code == 403:
            return None, "Access denied. Accept the model license at huggingface.co."
        if e.code == 404:
            return None, "Not found."
        return None, f"HTTP {e.code}: {e.reason}"
    except Exception as e:
        return None, str(e)


def _weight_memory(model_id, token):
    """Get weight memory in bytes. Returns (bytes, error).

    Uses two signals and picks the more reliable one:
      1. safetensors metadata (dtype x param count) from the model info API
      2. raw .safetensors file sizes from the tree API

    For standard BF16/FP16 checkpoints both agree.  For quantized models
    (QAT, GPTQ, AWQ) the metadata reports packed INT32 containers while the
    actual data is 4-bit, making (1) vastly overestimate.  File sizes are
    always ground truth because safetensors is uncompressed, so when both
    are available we take the smaller value.
    """
    metadata_bytes = 0
    file_bytes = 0

    # Signal 1: safetensors dtype x count from model info API
    url = f"{HF_BASE}/api/models/{model_id}?expand[]=safetensors"
    info, err = _fetch(url, token)
    if info:
        params = info.get("safetensors", {}).get("parameters", {})
        if params:
            metadata_bytes = sum(
                count * DTYPE_BYTES.get(dtype, 2)
                for dtype, count in params.items()
            )

    # Signal 2: raw file sizes from tree API
    tree_url = f"{HF_BASE}/api/models/{model_id}/tree/main"
    entries, tree_err = _fetch(tree_url, token)
    if entries and isinstance(entries, list):
        file_bytes = sum(
            e.get("size", 0) for e in entries
            if e.get("type") == "file"
            and e.get("path", "").endswith(".safetensors")
        )

    # Pick the best estimate
    if metadata_bytes and file_bytes:
        if file_bytes < metadata_bytes * 0.8:
            # Large gap means quantized weights packed in wider containers.
            return file_bytes, None
        return metadata_bytes, None
    if metadata_bytes:
        return metadata_bytes, None
    if file_bytes:
        return file_bytes, None

    return 0, err or tree_err or "No safetensors files found"


def _model_config(model_id, token):
    """Fetch config.json. Handles nested configs (VLMs, multimodal)."""
    url = f"{HF_BASE}/{model_id}/resolve/main/config.json"
    config, err = _fetch(url, token)
    if not config:
        return None, err

    # Some multimodal models nest the LLM config under a sub-key
    if "num_hidden_layers" not in config:
        for key in ("text_config", "language_config", "llm_config"):
            sub = config.get(key, {})
            if "num_hidden_layers" in sub:
                # Merge sub-config but keep top-level max_position_embeddings
                max_seq = config.get("max_position_embeddings",
                                     sub.get("max_position_embeddings"))
                merged = dict(sub)
                if max_seq:
                    merged["max_position_embeddings"] = max_seq
                return merged, None

    return config, None


def _kv_per_token(config):
    """KV cache bytes per token at BF16."""
    if not config:
        return 0

    n_layers = config.get("num_hidden_layers", 0)
    if not n_layers:
        return 0

    n_kv = config.get("num_key_value_heads",
                      config.get("num_attention_heads", 0))
    hdim = config.get("head_dim", 0)
    if not hdim:
        hsz = config.get("hidden_size", 0)
        n_heads = config.get("num_attention_heads", 1)
        hdim = hsz // n_heads if n_heads else 0

    # MLA (DeepSeek-R1/V3): compressed KV via latent projection
    if "kv_lora_rank" in config:
        kv_rank = config["kv_lora_rank"]
        rope_dim = config.get("qk_rope_head_dim", 0)
        return 2 * n_layers * (kv_rank + rope_dim) * 2

    # Standard: 2 (K+V) * layers * kv_heads * head_dim * 2 bytes (bf16)
    return 2 * n_layers * n_kv * hdim * 2
