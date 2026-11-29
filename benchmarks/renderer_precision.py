"""Generate CPU precision candidates from the published batch-one renderer for offline A/B gates.

Each child of the new output directory contains warp.onnx and decoder.onnx. To gate a
format, place its two graphs in web/ under a disposable copy of the original weights root.
Requires onnx, onnxruntime with quantization and transformer utilities, and the regular runtime.
"""
import argparse
import logging
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.transformers.float16 import convert_float_to_float16


def expanded_graph(path):
    model = onnx.load(path)
    graph = model.graph
    initializers = {item.name: item for item in graph.initializer}
    for node in list(graph.node):
        if node.op_type != "Cast" or node.input[0] not in initializers:
            continue
        target = next((attr.i for attr in node.attribute if attr.name == "to"), None)
        if target != TensorProto.FLOAT:
            continue
        weight = initializers[node.input[0]]
        if sum(weight.name in consumer.input for consumer in graph.node) != 1:
            continue
        expanded = numpy_helper.to_array(weight).astype(np.float32)
        graph.initializer.remove(weight)
        graph.initializer.append(numpy_helper.from_array(expanded, node.output[0]))
        graph.node.remove(node)
    onnx.checker.check_model(model)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    source = args.weights.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=False)
    for fmt in ("fp32", "fp16", "int8"):
        (args.out / fmt).mkdir()
    for name in ("warp.onnx", "decoder.onnx"):
        graph = expanded_graph(source / "web" / name)
        fp32 = args.out / "fp32" / name
        onnx.save(graph, fp32)
        quantize_dynamic(fp32, args.out / "int8" / name, weight_type=QuantType.QUInt8,
                         op_types_to_quantize=["Conv"])
        half = convert_float_to_float16(graph, keep_io_types=True)
        onnx.save(half, args.out / "fp16" / name)
        logging.info("wrote precision candidates for %s under %s", name, args.out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
