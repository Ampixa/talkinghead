"""Export the full CPU reference renderer to an unused directory for offline qualification.

Run from a checkout with PyTorch, ONNX and ONNX Runtime installed:
    python -m benchmarks.export_full_onnx --out /path/to/new/graphs

Uses the same checkpoint loader as the package. AMPIXA_TH_WEIGHTS may point to
a local weights root. Exported graphs use the published batch-one input/output
names so the existing video gates can exercise them in a disposable weights root.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
import torch

from ampixa_talkinghead.onnx_renderer import _probe_inputs
from ampixa_talkinghead.renderers import TorchRenderer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    output = args.out.resolve()
    if output.exists():
        parser.error(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(6)
    renderer = TorchRenderer("full", "cpu")
    volumes, source, driven = _probe_inputs()
    inputs = (volumes[0], source, driven)
    tensors = tuple(torch.from_numpy(value) for value in inputs)
    with TemporaryDirectory(dir=output.parent) as temp, torch.inference_mode():
        graphs = Path(temp) / "graphs"
        graphs.mkdir()
        features = renderer.warp(*tensors)
        reference = renderer.dec(features).numpy()
        for name, model, model_inputs, names, result in [
            ("warp", renderer.warp, tensors, ["f_s", "kp_s", "kp_d"], "feat"),
            ("decoder", renderer.dec, (features,), ["feat"], "img"),
        ]:
            torch.onnx.export(model, model_inputs, str(graphs / f"{name}.onnx"), opset_version=20,
                              dynamo=False, input_names=names, output_names=[result])

        options = ort.SessionOptions()
        options.intra_op_num_threads = 6
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        warp, decoder = (ort.InferenceSession(str(graphs / f"{name}.onnx"), options,
                                               providers=["CPUExecutionProvider"]) for name in ("warp", "decoder"))
        feat, = warp.run(["feat"], dict(zip(("f_s", "kp_s", "kp_d"), inputs)))
        image, = decoder.run(["img"], {"feat": feat})
        if image.shape != reference.shape or not np.isfinite(image).all() or not np.isfinite(reference).all():
            raise RuntimeError("full ONNX export produced an invalid decoder output")
        psnr = -10 * np.log10(max(float(np.mean((image - reference) ** 2)), 1e-30))
        if not psnr >= 40:
            raise RuntimeError(f"full ONNX export scored {psnr:.2f} dB against the checkpoint")
        del warp, decoder
        graphs.rename(output)
    print(json.dumps({"output": str(output), "probe_psnr_db": float(psnr)}))


if __name__ == "__main__":
    main()
