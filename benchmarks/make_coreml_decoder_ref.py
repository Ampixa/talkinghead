"""Create the deterministic decoder reference used to validate Core ML compute units."""

import argparse
from pathlib import Path

import coremltools as ct
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not args.decoder.is_dir():
        raise FileNotFoundError(f"decoder package does not exist: {args.decoder}")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite decoder reference: {args.output}")

    try:
        model = ct.models.MLModel(str(args.decoder), compute_units=ct.ComputeUnit.CPU_AND_GPU)
        feat = np.random.default_rng(args.seed).standard_normal((1, 256, 64, 64)).astype(np.float32)
        image = next(iter(model.predict({"feat": feat}).values())).astype(np.float32)
    except Exception as exc:
        raise RuntimeError(f"cannot generate decoder reference from {args.decoder}: {exc}") from exc
    if image.shape != (1, 3, 512, 512):
        raise ValueError(f"unexpected decoder output shape: {image.shape}")
    if not np.isfinite(image).all():
        raise ValueError("decoder reference contains non-finite values")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, seed=np.array(args.seed), img=image.astype(np.float16))


if __name__ == "__main__":
    main()
