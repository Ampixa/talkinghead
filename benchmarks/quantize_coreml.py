"""Compress an ML Program's constant weights and save a loadable package."""

import argparse
import shutil
from pathlib import Path

import coremltools as ct
from coremltools.optimize import coreml


def quantize(source, output, method, bits):
    if not source.is_dir():
        raise FileNotFoundError(f"Core ML package does not exist: {source}")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    try:
        model = ct.models.MLModel(str(source), skip_model_load=True)
        if method == "linear":
            if bits != 8:
                raise ValueError("Core ML linear weight quantization supports 8 bits here; use palette for 6 bits")
            op_config = coreml.OpLinearQuantizerConfig(
                mode="linear_symmetric", dtype="int8", granularity="per_channel"
            )
            compressed = coreml.linear_quantize_weights(
                model, config=coreml.OptimizationConfig(global_config=op_config)
            )
        else:
            op_config = coreml.OpPalettizerConfig(
                mode="kmeans", nbits=bits, granularity="per_tensor", num_kmeans_workers=1
            )
            compressed = coreml.palettize_weights(
                model, config=coreml.OptimizationConfig(global_config=op_config)
            )
        compressed.save(str(output))
    except Exception:
        if output.exists():
            shutil.rmtree(output)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=("linear", "palette"), required=True)
    parser.add_argument("--bits", type=int, choices=(6, 8), required=True)
    args = parser.parse_args()
    quantize(args.source, args.output, args.method, args.bits)


if __name__ == "__main__":
    main()
