"""Benchmark compressed Core ML renderer packages and compare them to source exports."""

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import coremltools as ct
import numpy as np


def chip():
    completed = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False
    )
    if completed.returncode:
        raise RuntimeError(f"cannot identify CPU: {completed.stderr.strip()}")
    return completed.stdout.strip()


def feed_for(model, rng):
    return {
        item.name: rng.standard_normal(tuple(item.type.multiArrayType.shape)).astype(np.float32)
        for item in model.get_spec().description.input
    }


def predict(model, feed):
    output = next(iter(model.predict(feed).values()))
    if not np.isfinite(output).all():
        raise ValueError("Core ML model produced non-finite output")
    return output.astype(np.float32)


def median_ms(model, feed, iterations):
    for _ in range(5):
        predict(model, feed)
    samples = []
    for _ in range(iterations):
        started = time.perf_counter()
        predict(model, feed)
        samples.append(time.perf_counter() - started)
    return 1000.0 * float(np.median(samples))


def measure(name, source_path, candidate_path, units, rng, iterations):
    compute_units = getattr(ct.ComputeUnit, units)
    try:
        source = ct.models.MLModel(str(source_path), compute_units=compute_units)
        candidate = ct.models.MLModel(str(candidate_path), compute_units=compute_units)
    except Exception as exc:
        raise RuntimeError(f"cannot load {name} with {units}: {exc}") from exc
    feed = feed_for(source, rng)
    expected = predict(source, feed)
    actual = predict(candidate, feed)
    if expected.shape != actual.shape:
        raise ValueError(f"{name}/{units} output shape changed: {expected.shape} != {actual.shape}")
    mse = float(np.mean((expected - actual) ** 2, dtype=np.float64))
    peak = max(float(np.max(np.abs(expected))), 1e-12)
    return {
        "model": name,
        "compute_units": units,
        "ms": round(median_ms(candidate, feed, iterations), 2),
        "psnr_vs_source_db": round(float(10.0 * np.log10(peak * peak / max(mse, 1e-30))), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-warp", type=Path, required=True)
    parser.add_argument("--source-decoder", type=Path, required=True)
    parser.add_argument("--candidate-warp", type=Path, required=True)
    parser.add_argument("--candidate-decoder", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")

    rng = np.random.default_rng(1)
    results = [
        measure("warp", args.source_warp, args.candidate_warp, "ALL", rng, args.iterations),
        measure("decoder", args.source_decoder, args.candidate_decoder, "CPU_AND_NE", rng, args.iterations),
        measure("decoder", args.source_decoder, args.candidate_decoder, "CPU_AND_GPU", rng, args.iterations),
    ]
    report = {
        "chip": chip(),
        "macos": platform.mac_ver()[0],
        "coremltools": ct.__version__,
        "iterations": args.iterations,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
