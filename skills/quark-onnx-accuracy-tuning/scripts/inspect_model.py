#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Step 1: read graph metadata and write model_facts.json.

Reads the graph only (``load_external_data=False``); weight tensors are never
loaded. Besides the usual facts, it emits *triggers*: graph patterns that map to a
search-space suggestion in references/search-space.md (SiLU, Gelu, Concat fan-in,
depthwise convs, FP16 weights, shared initializers, NCHW layout, a decode tail).

Usage:
    python3 inspect_model.py <model.onnx> --out <workdir>/model_facts.json
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import onnx  # noqa: E402
from tuning_lib.common import now, write_json  # noqa: E402

QUANTIZED_OPS = {
    "QuantizeLinear",
    "DequantizeLinear",
    "QLinearConv",
    "QLinearMatMul",
    "ConvInteger",
    "MatMulInteger",
    "DynamicQuantizeLinear",
    "ExtendedQuantizeLinear",
    "ExtendedDequantizeLinear",
    "BFPQuantizeDequantize",
    "MXQuantizeDequantize",
}
QUARK_DOMAINS = {"com.amd.quark", "com.vai.quantize"}
COMPUTE_OPS = {"Conv", "ConvTranspose", "MatMul", "Gemm"}
DECODE_OPS = {"Exp", "Sigmoid", "Softmax", "Split", "Slice", "Concat", "Div", "Sub", "TopK", "NonMaxSuppression"}
ELEM_TYPES = {1: "float32", 10: "float16", 16: "bfloat16", 11: "float64"}
TAIL_MIN_NODES = 6


def _attr(node: onnx.NodeProto, name: str, default: Any = None) -> Any:
    for a in node.attribute:
        if a.name == name:
            return onnx.helper.get_attribute_value(a)
    return default


def _io(values: Any, init_names: set[str]) -> list[dict[str, Any]]:
    out = []
    for v in values:
        if v.name in init_names:
            continue
        tt = v.type.tensor_type
        dims = [
            d.dim_value if d.HasField("dim_value") and d.dim_value > 0 else (d.dim_param or None) for d in tt.shape.dim
        ]
        out.append({"name": v.name, "dtype": ELEM_TYPES.get(tt.elem_type, str(tt.elem_type)), "shape": dims})
    return out


def _layout_guess(inputs: list[dict[str, Any]]) -> str:
    for i in inputs:
        s = i["shape"]
        if len(s) == 4:
            c1, c3 = s[1], s[3]
            if isinstance(c1, int) and c1 in (1, 3, 4) and not (isinstance(c3, int) and c3 in (1, 3, 4)):
                return "NCHW"
            if isinstance(c3, int) and c3 in (1, 3, 4) and not (isinstance(c1, int) and c1 in (1, 3, 4)):
                return "NHWC"
    return "unknown"


def _tail_candidate(model: onnx.ModelProto, producers: dict[str, onnx.NodeProto]) -> dict[str, Any] | None:
    """Non-compute nodes reachable backward from the outputs before the last Conv/MatMul/Gemm.

    Nodes are tracked by their position in the graph, not by name: exporters often leave
    names empty, and keying on names would collapse every unnamed node into one entry.
    """
    index = {id(n): i for i, n in enumerate(model.graph.node)}
    graph_inputs = {i.name for i in model.graph.input}
    tail: dict[int, onnx.NodeProto] = {}
    feeding_compute: dict[int, onnx.NodeProto] = {}
    queue = deque(producers[o.name] for o in model.graph.output if o.name in producers)
    while queue:
        node = queue.popleft()
        position = index[id(node)]
        if position in tail or position in feeding_compute:
            continue
        if node.op_type in COMPUTE_OPS:
            feeding_compute[position] = node
            continue
        tail[position] = node
        for inp in node.input:
            if inp in producers:
                queue.append(producers[inp])
    if len(tail) < TAIL_MIN_NODES:
        return None
    ops = Counter(n.op_type for n in tail.values())
    if not (set(ops) & DECODE_OPS) or (len(feeding_compute) < 2 and not ops.keys() & {"Exp", "Split", "Slice"}):
        return None
    output_names = {o.name for o in model.graph.output}
    start, end = [], []
    for position, node in sorted(tail.items()):
        if any(o in output_names for o in node.output):
            end.append(position)
        if any(
            (inp in producers and index[id(producers[inp])] not in tail) or inp in graph_inputs for inp in node.input
        ):
            start.append(position)
    names = {position: node.name for position, node in tail.items()}
    nodes = [names[i] for i in sorted(tail)]
    unnamed = sum(1 for name in nodes if not name)
    candidate: dict[str, Any] = {
        "nodes": nodes,
        "start": [names[i] for i in start],
        "end": [names[i] for i in end],
        "feeding_compute_nodes": [feeding_compute[i].name for i in sorted(feeding_compute)],
        "op_types": dict(ops.most_common()),
        "unnamed_nodes": unnamed,
        # Quark excludes nodes by name, so an unnamed tail cannot be excluded as found.
        "recommended_exclude": {"nodes": nodes, "label": "decode tail"} if not unnamed else None,
    }
    if unnamed:
        candidate["subgraph_form"] = {
            "closed": None,
            "error": f"{unnamed} tail node(s) have no name; name the graph's nodes before excluding them",
        }
        return candidate
    # Quark's match_subgraphs stops a node's input scan at the first start node it meets,
    # so a (start, end) pair can silently miss tail nodes. Report what it would actually exclude.
    try:
        from quark.onnx.quantization.quant_utils import match_subgraphs

        # Quark consumes (start, end), despite its annotation declaring a one-item tuple.
        excluded = set(match_subgraphs(model, [(candidate["start"], candidate["end"])]))  # type: ignore[list-item]
        candidate["subgraph_form"] = {
            "closed": True,
            "excludes": len(excluded),
            "misses": sorted(set(nodes) - excluded),
            "extra": sorted(excluded - set(nodes)),
        }
    except ValueError as exc:
        candidate["subgraph_form"] = {"closed": False, "error": str(exc)[:300]}
    except Exception as exc:  # quark not importable: report, do not guess
        candidate["subgraph_form"] = {"closed": None, "error": f"not checked: {type(exc).__name__}"}
    return candidate


def inspect(path: str) -> dict[str, Any]:
    model_path = Path(path).resolve()
    model = onnx.load(str(model_path), load_external_data=False)
    graph = model.graph
    init = {i.name: i for i in graph.initializer}
    init_names = set(init)
    producers = {o: n for n in graph.node for o in n.output}
    consumers: dict[str, list[onnx.NodeProto]] = defaultdict(list)
    for n in graph.node:
        for i in n.input:
            consumers[i].append(n)

    ops = Counter(n.op_type for n in graph.node)
    domains = Counter(n.domain or "ai.onnx" for n in graph.node)
    quantized = {op: c for op, c in ops.items() if op in QUANTIZED_OPS}
    quark_nodes = sum(c for d, c in domains.items() if d in QUARK_DOMAINS)
    ext_files = sorted(
        {
            entry.value
            for t in graph.initializer
            if t.data_location == onnx.TensorProto.EXTERNAL
            for entry in t.external_data
            if entry.key == "location"
        }
    )
    init_types = Counter(ELEM_TYPES.get(t.data_type, str(t.data_type)) for t in graph.initializer)
    inputs, outputs = _io(graph.input, init_names), _io(graph.output, set())
    dynamic = any(not isinstance(d, int) for i in inputs for d in i["shape"])

    triggers: list[dict[str, Any]] = []

    silu = 0
    for n in graph.node:
        if n.op_type == "Mul" and len(n.input) == 2:
            a, b = n.input
            for x, y in ((a, b), (b, a)):
                p = producers.get(y)
                if p is not None and p.op_type == "Sigmoid" and p.input and p.input[0] == x:
                    silu += 1
                    break
    if silu or ops.get("HardSwish"):
        triggers.append({"id": "silu", "count": silu + ops.get("HardSwish", 0), "option": "RemoveQDQConvSilu"})
    gelu = ops.get("Gelu", 0) + ops.get("FastGelu", 0) + ops.get("Erf", 0)
    if gelu:
        triggers.append({"id": "gelu", "count": gelu, "option": "RemoveQDQConvGelu"})
    fan_in_concats = sum(
        1 for n in graph.node if n.op_type == "Concat" and sum(1 for i in n.input if i in producers) >= 2
    )
    if fan_in_concats >= 2:
        triggers.append({"id": "concat_fan_in", "count": fan_in_concats, "option": "AlignConcat"})
    depthwise = 0
    for n in graph.node:
        if n.op_type == "Conv" and (_attr(n, "group", 1) or 1) > 1 and len(n.input) > 1 and n.input[1] in init:
            dims = list(init[n.input[1]].dims)
            if len(dims) >= 2 and dims[1] == 1:
                depthwise += 1
    if depthwise:
        triggers.append({"id": "depthwise_conv", "count": depthwise, "option": "cle_algo"})
    if ops.get("BatchNormalization"):
        triggers.append({"id": "batchnorm", "count": ops["BatchNormalization"], "option": "OptimizeModel"})
    if init_types.get("float16") or any(i["dtype"] == "float16" for i in inputs):
        triggers.append({"id": "fp16_model", "count": init_types.get("float16", 0), "option": "ConvertFP16ToFP32"})
    shared = sum(
        1
        for name, users in consumers.items()
        if name in init
        and len([u for u in users if u.op_type in COMPUTE_OPS and len(u.input) > 1 and u.input[1] == name]) > 1
    )
    if shared:
        triggers.append({"id": "shared_initializer", "count": shared, "option": "CopySharedInit"})
    layout = _layout_guess(inputs)
    if layout == "NCHW":
        triggers.append({"id": "nchw_input", "count": 1, "option": "ConvertNCHWToNHWC"})
    if ops.get("Sigmoid") or ops.get("Softmax") or ops.get("HardSigmoid"):
        triggers.append(
            {
                "id": "dpu_approximated_ops",
                "count": ops.get("Sigmoid", 0) + ops.get("Softmax", 0) + ops.get("HardSigmoid", 0),
                "option": "SimulateDPU",
            }
        )
    if dynamic:
        triggers.append({"id": "dynamic_shapes", "count": 1, "option": "FixShapes"})
    default_opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), None)
    if default_opset is not None and default_opset < 13:
        # Per-channel QDQ weights need opset >= 13; the quantizer only raises mid-run.
        triggers.append({"id": "opset_below_13", "count": default_opset, "option": "ConvertOpsetVersion"})
    tail = _tail_candidate(model, producers)
    if tail:
        triggers.append({"id": "decode_tail", "count": len(tail["nodes"]), "option": "exclude"})

    return {
        "generated_at": now(),
        "model_path": str(model_path),
        "size_bytes": os.path.getsize(model_path),
        "external_data_files": ext_files,
        "external_data_present": all((model_path.parent / f).exists() for f in ext_files),
        "ir_version": model.ir_version,
        "opsets": {o.domain or "ai.onnx": o.version for o in model.opset_import},
        "inputs": inputs,
        "outputs": outputs,
        "dynamic_inputs": dynamic,
        "layout_guess": layout,
        "initializer_dtypes": dict(init_types),
        "float_dtype": "float16" if init_types.get("float16", 0) > init_types.get("float32", 0) else "float32",
        "node_count": len(graph.node),
        "op_histogram": dict(ops.most_common()),
        "quantizable_counts": {op: ops.get(op, 0) for op in sorted(COMPUTE_OPS)},
        "already_quantized": bool(quantized or quark_nodes),
        "quantized_ops": quantized,
        "quark_domain_nodes": quark_nodes,
        "triggers": triggers,
        "tail_candidate": tail,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="float .onnx model")
    parser.add_argument("--out", required=True, help="path of model_facts.json to write")
    args = parser.parse_args()
    facts = inspect(args.model)
    write_json(args.out, facts)
    print(f"wrote {args.out}")
    print(f"  opsets {facts['opsets']}, {facts['node_count']} nodes, {facts['size_bytes'] / 1e6:.1f} MB")
    print(f"  inputs  {[(i['name'], i['dtype'], i['shape']) for i in facts['inputs']]}")
    print(f"  outputs {[(o['name'], o['dtype'], o['shape']) for o in facts['outputs']]}")
    print(f"  compute ops {facts['quantizable_counts']}, layout {facts['layout_guess']}")
    if facts["external_data_files"] and not facts["external_data_present"]:
        print("  BLOCKER: external data file(s) missing next to the model:", facts["external_data_files"])
    if facts["already_quantized"]:
        print(f"  BLOCKER: already quantized ({facts['quantized_ops']}, quark nodes {facts['quark_domain_nodes']})")
        return 2
    for t in facts["triggers"]:
        print(f"  trigger {t['id']:<22} x{t['count']:<4} -> {t['option']}")
    if facts["tail_candidate"]:
        tc = facts["tail_candidate"]
        print(f"  decode tail: {len(tc['nodes'])} nodes, ops {tc['op_types']}")
        print(f"    start {tc['start'][:6]}{' …' if len(tc['start']) > 6 else ''}")
        print(f"    end   {tc['end']}")
        if tc.get("unnamed_nodes"):
            print(f"    {tc['unnamed_nodes']} tail node(s) have no name: they cannot be excluded by name as found")
        sf = tc.get("subgraph_form", {})
        if sf.get("closed") and sf.get("misses"):
            print(f"    (start,end) form would miss {len(sf['misses'])} tail node(s); use the nodes form")
    return 0


if __name__ == "__main__":
    sys.exit(main())
