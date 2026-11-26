"""Reference tensors for the browser model test (bench/models.html): fixed random inputs + onnxruntime-CPU outputs
(CPU outputs were checked against PyTorch by export_nets.py). Writes bench/refs/<model>.<tensor>.bin + <model>.json.

  python browser/export/make_refs.py
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
MODELS, OUT = ROOT / "web" / "models", ROOT / "bench" / "refs"
rng = np.random.default_rng(0)


def face256(path):
    import cv2
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    return (cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255).transpose(2, 0, 1)[None].copy()


INPUTS = {
    # a real face: the fp16-overflow emulation in this graph only triggers on real activations
    "motion_extractor": {"img256": face256(ROOT.parent / "examples/faces/face06.jpg")},
    "appearance": {"img256": rng.random((1, 3, 256, 256), np.float32)},
    "hubert_body": {"wav": (rng.standard_normal((1, 16000 * 5)) * 0.1).astype(np.float32)},
    "hubert_out": {"h25": rng.standard_normal((1, 125, 512)).astype(np.float32)},
    "lmdm": {"x": rng.standard_normal((1, 80, 265)).astype(np.float32), "kp_cond": rng.standard_normal((1, 265)).astype(np.float32),
             "aud_cond": rng.standard_normal((1, 80, 1103)).astype(np.float32), "t": np.full((1,), 999, np.int64)},
    "stitch": {"kp_s": (rng.standard_normal((1, 21, 3)) * 0.1).astype(np.float32), "kp_d": (rng.standard_normal((1, 21, 3)) * 0.1).astype(np.float32)},
}
OUT.mkdir(parents=True, exist_ok=True)
for name, feeds in INPUTS.items():
    s = ort.InferenceSession(str(MODELS / f"{name}.onnx"), providers=["CPUExecutionProvider"])
    assert {i.name for i in s.get_inputs()} == set(feeds), (name, [i.name for i in s.get_inputs()])
    outs = dict(zip([o.name for o in s.get_outputs()], s.run(None, feeds)))
    meta = {"inputs": {}, "outputs": {}}
    for kind, tensors in (("inputs", feeds), ("outputs", outs)):
        for k, a in tensors.items():
            a.tofile(OUT / f"{name}.{k}.bin")
            meta[kind][k] = {"shape": list(a.shape), "dtype": str(a.dtype)}
    (OUT / f"{name}.json").write_text(json.dumps(meta))
for name in ("warp", "decoder"):  # PyTorch fp32 references written alongside the warp/decoder export
    z = np.load(MODELS / f"{name}.onnx.ref.npz")
    s = ort.InferenceSession(str(MODELS / f"{name}.onnx"), providers=["CPUExecutionProvider"])
    ins, outn = [i.name for i in s.get_inputs()], s.get_outputs()[0].name
    meta = {"inputs": {}, "outputs": {}}
    for k in ins:
        z[k].astype(np.float32).tofile(OUT / f"{name}.{k}.bin"); meta["inputs"][k] = {"shape": list(z[k].shape), "dtype": "float32"}
    z[outn].astype(np.float32).tofile(OUT / f"{name}.{outn}.bin"); meta["outputs"][outn] = {"shape": list(z[outn].shape), "dtype": "float32"}
    (OUT / f"{name}.json").write_text(json.dumps(meta))
print("refs written:", sorted(p.name for p in OUT.glob("*.json")))
