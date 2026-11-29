"""Generate CPU precision candidates from the published batch-one renderer for offline A/B gates.

Each child of the new output directory contains warp.onnx and decoder.onnx. To gate a
format, place its two graphs in web/ under a disposable copy of the original weights root.
Requires onnx, onnxruntime with quantization and transformer utilities, and the regular runtime.
"""
import argparse
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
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


def computed_filters(graph):
    initializers = {item.name for item in graph.graph.initializer}
    return [node.name for node in graph.graph.node if node.op_type == "Conv" and node.input[1] not in initializers]


def write_candidates(source, output):
    for fmt in ("fp32", "fp16", "int8"):
        (output / fmt).mkdir()
    for name in ("warp.onnx", "decoder.onnx"):
        graph = expanded_graph(source / "web" / name)
        quant_input = output / "fp32" / name
        onnx.save(graph, quant_input)
        if computed_filters(graph):
            # Spectral normalization in the full decoder computes fixed filters
            # from checkpoint constants. The dynamic quantizer needs initializers.
            options = ort.SessionOptions()
            options.intra_op_num_threads = 6
            options.inter_op_num_threads = 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            folded = output.parent / f"folded-{name}"
            options.optimized_model_filepath = str(folded)
            session = ort.InferenceSession(str(quant_input), options, providers=["CPUExecutionProvider"])
            del session
            remaining = computed_filters(onnx.load(folded))
            if remaining:
                raise ValueError(f"{name} still has dynamic convolution filters after constant folding: {remaining}")
            quant_input = folded
            logging.info("folded checkpoint constants before quantizing %s", name)
        quantize_dynamic(quant_input, output / "int8" / name, weight_type=QuantType.QUInt8,
                         op_types_to_quantize=["Conv"])
        half = convert_float_to_float16(graph, keep_io_types=True)
        onnx.save(half, output / "fp16" / name)
        logging.info("wrote precision candidates for %s", name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    source = args.weights.resolve(strict=True)
    output = args.out.resolve()
    if output.exists():
        parser.error(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "graphs"
        staged.mkdir()
        write_candidates(source, staged)
        staged.rename(output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
