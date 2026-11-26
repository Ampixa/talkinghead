"""Export the ampixa-talkinghead networks to ONNX for the browser build (onnxruntime-web).

  python browser/export/export_nets.py --out browser/web/models   # needs torch, onnx, onnxruntime, onnxscript

Weights come through ampixa_talkinghead/weights.py (the Hugging Face repo, or AMPIXA_TH_WEIGHTS);
the network code is imported from the package checkout so the graphs match what speak() runs. Every graph is checked
against PyTorch fp32 on a fixed random input with onnxruntime (CPU); the run fails if any error exceeds its tolerance.

Graphs (all fp32 in/out):
  motion_extractor   img256 [1,3,256,256] -> pitch, yaw, roll [1,66], t [1,3], exp [1,63], scale [1,1], kp [1,63]
                     (reproduces the package's fp16 autocast run, see _layer_norm_fp16_overflow)
  appearance         img256 [1,3,256,256] -> f_s [1,32,16,64,64]
  hubert_body        wav [1,S] (dynamic)  -> h50 [1,T50,d]       (front end + transformer, 50 fps)
  hubert_out         h25 [1,N,d] (dynamic) -> feat [1,N,1024]     (applied after the 50->25 fps pair mean, as speak())
  lmdm               x [1,80,265], kp_cond [1,265], aud_cond [1,80,1103], t [1] -> motion [1,80,265]
  stitch             kp_s [1,21,3], kp_d [1,21,3] -> kp_d_new [1,21,3] (stitched driving keypoints)
warp and decoder (slim512_sync renderer) were exported from the research repository's training checkpoint, which is not
public; the exported files are published at huggingface.co/ampixa/talkinghead/tree/main/web.
"""
import argparse
import copy
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).parent))
PKG = Path(__file__).resolve().parents[2]  # repository root (browser/export/ -> ../..)
sys.path.insert(0, str(PKG))

from ampixa_talkinghead import renderers, weights  # noqa: E402
from ampixa_talkinghead.nets.appearance_feature_extractor import AppearanceFeatureExtractor  # noqa: E402
from ampixa_talkinghead.nets.hubert_student import Student  # noqa: E402
from ampixa_talkinghead.nets.lmdm.model import MotionDecoder  # noqa: E402
from ampixa_talkinghead.nets import util  # noqa: E402
from ampixa_talkinghead.nets.motion_extractor import MotionExtractor  # noqa: E402
from ampixa_talkinghead.nets.stitching_network import StitchingNetwork  # noqa: E402
from compress_weights import compress  # noqa: E402

log = logging.getLogger("export")
OPSET = 17


class HubertBody(torch.nn.Module):
    """Student front end + transformer, with nn.TransformerEncoderLayer written out (same weights, same math:
    norm_first, gelu, no dropout at eval). nn.MultiheadAttention bakes the traced sequence length into its reshapes and
    its fast path has no ONNX export; here every reshape infers T, so the graph accepts any audio length."""

    def __init__(self, s):
        super().__init__()
        self.s = s
        self.heads = s.tf.layers[0].self_attn.num_heads
        assert s.tf.norm is None, "student transformer has a final norm; add it here"
        for l in s.tf.layers:
            assert l.norm_first and l.activation_relu_or_gelu == 2, "expected norm_first + gelu layers"

    def forward(self, wav):
        s = self.s
        h = s.proj_in(s.fe(wav))
        h = h + s.pos(h.transpose(1, 2)).transpose(1, 2)
        n = h.shape[1]
        i = torch.arange(n, device=h.device)
        rel = i[None, :] - i[:, None]
        masked = (rel < -s.past) | (rel > s.future)
        bias = torch.zeros(n, n, dtype=h.dtype).masked_fill(masked, float("-inf"))
        for l in s.tf.layers:
            a = l.self_attn
            x = l.norm1(h)
            q, k, v = torch.nn.functional.linear(x, a.in_proj_weight, a.in_proj_bias).chunk(3, dim=-1)
            b, d = x.shape[0], x.shape[2]
            q, k, v = (t.reshape(b, -1, self.heads, d // self.heads).transpose(1, 2) for t in (q, k, v))
            att = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(d // self.heads) + bias, dim=-1)
            o = (att @ v).transpose(1, 2).reshape(b, -1, d)
            h = h + a.out_proj(o)
            h = h + l.linear2(torch.nn.functional.gelu(l.linear1(l.norm2(h))))
        return h


F16_INF = 65520.0  # fp16 round-to-nearest: any |v| >= 65520 becomes inf


def _layer_norm_fp16_overflow(self, x):
    """ampixa_talkinghead.nets.util.LayerNorm.forward in fp32, reproducing what it does under CPU fp16 autocast.

    The package runs the motion extractor under fp16 autocast and the downstream models were trained on those outputs.
    The only fp16 effect that matters (measured per layer type on examples/faces: LayerNorm 37% rel, every other
    layer <= 0.14%) is that the channels_first branch's (x - u).pow(2) overflows to inf once |x - u| > ~256 (later
    stages carry activations > 1000), so s = inf and (x - u) / sqrt(s) = 0 at that position. Written without inf
    (WGSL leaves inf arithmetic unspecified): where any channel would overflow, the normalized value is exactly 0."""
    if self.data_format == "channels_last":
        return torch.nn.functional.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
    u = x.mean(1, keepdim=True)
    d = x - u
    sq = d * d
    over = (sq >= F16_INF).any(dim=1, keepdim=True)
    s = sq.mean(1, keepdim=True)
    y = torch.where(over, torch.zeros_like(d), d / torch.sqrt(s + self.eps))
    return self.weight[:, None, None] * y + self.bias[:, None, None]


class EmulatedMotionExtractor(torch.nn.Module):
    """fp32 graph that reproduces the package's fp16-autocast motion extractor (see _layer_norm_fp16_overflow).
    Measured in torch on the 14 example faces: <= 0.002 from autocast on every output (plain fp32: up to 1.1)."""

    def __init__(self, me):
        super().__init__()
        self.me = me

    def forward(self, img256):
        orig = util.LayerNorm.forward
        util.LayerNorm.forward = _layer_norm_fp16_overflow
        try:
            return self.me(img256)
        finally:
            util.LayerNorm.forward = orig


class AutocastMotionExtractor(torch.nn.Module):
    """Reference only: exactly what avatar.py runs."""

    def __init__(self, me):
        super().__init__()
        self.me = me

    def forward(self, img256):
        with torch.autocast("cpu", dtype=torch.float16):
            return tuple(o.float() for o in self.me(img256))


class LMDM(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, kp_cond, aud_cond, t):
        return self.net(x, kp_cond, aud_cond, t, cond_drop_prob=0)


def load_nets():
    me = MotionExtractor()
    me.load_state_dict(renderers.load_state(weights.path("common/motion_extractor.pth")))
    ae = AppearanceFeatureExtractor()
    ae.load_state_dict(renderers.load_state(weights.path("common/appearance_extractor.pth")))
    ck = torch.load(weights.path("common/hubert_student.pt"), map_location="cpu", weights_only=True)
    a = ck["args"]
    hs = Student(d=a["d"], layers=a["layers"], ff=a["ff"])
    hs.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    ck = torch.load(weights.path("common/lmdm_student.pt"), map_location="cpu", weights_only=True)
    a = ck["args"]
    lm = MotionDecoder(nfeats=265, seq_len=80, latent_dim=a["d"], ff_size=a["ff"], num_layers=a["layers"], num_heads=8,
                       dropout=0.1, cond_feature_dim=1103)
    lm.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    st = StitchingNetwork()
    sd = torch.load(weights.path("common/stitch_network.pth"), map_location="cpu", weights_only=True)["retarget_shoulder"]
    st.load_state_dict({k.replace("module.", ""): v.float() for k, v in sd.items()})
    return {k: m.float().eval() for k, m in
            dict(me=me, ae=ae, hs=hs, lm=lm, st=st).items()}


def export(model, inputs, names_in, names_out, path, dynamic=None, tol=1e-3, check_inputs=None, dynamo=False):
    """Export, then compare onnxruntime vs torch on `check_inputs` (default: the export inputs)."""
    check = check_inputs or inputs
    with torch.no_grad():
        # reference first: tracing can mutate module caches (the LMDM rotary embedding), which skews a later torch run
        ref = model(*check)
        torch.onnx.export(model, inputs, str(path), input_names=names_in, output_names=names_out, opset_version=OPSET,
                          dynamic_axes=dynamic or {}, do_constant_folding=True, dynamo=dynamo)
    ref = [ref] if torch.is_tensor(ref) else list(ref)
    compress(path)  # exact re-encoding of the weights (int8/fp16 storage); the check below runs on the result
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {n: t.numpy() for n, t in zip(names_in, check)})
    errs = {n: float(np.abs(g - r.float().numpy().reshape(g.shape)).max()) for n, g, r in zip(names_out, got, ref)}
    scale = {n: float(np.abs(r.float().numpy()).max()) for n, r in zip(names_out, ref)}
    bad = {n: e for n, e in errs.items() if e > tol * max(1.0, scale[n])}
    log.info("%s %.1f MB  max|err| %s", path.name, path.stat().st_size / 1e6, {n: f"{e:.2e}" for n, e in errs.items()})
    if bad:
        raise RuntimeError(f"{path.name}: onnxruntime differs from torch beyond tolerance: {bad} (output scale {scale})")
    return errs


def face_crops():
    """256 px RGB inputs from the package's example faces (real photos, not crops; enough to exercise the fp16 path)."""
    import cv2
    for f in sorted((PKG / "examples" / "faces").glob("*.jpg")):
        img = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        x = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        yield f.name, torch.from_numpy(x.transpose(2, 0, 1)[None].copy())


def export_motion_extractor(me, path, tol=0.01):
    """Overflow-emulating fp32 graph, checked against the package's autocast run on real faces (outputs are O(1))."""
    names = ["pitch", "yaw", "roll", "t", "exp", "scale", "kp"]
    with torch.no_grad():
        torch.onnx.export(EmulatedMotionExtractor(me), (torch.rand(1, 3, 256, 256),), str(path), input_names=["img256"],
                          output_names=names, opset_version=OPSET, do_constant_folding=True, dynamo=False)
    compress(path)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ref_net, worst = AutocastMotionExtractor(me), {}
    for fname, x in face_crops():
        with torch.no_grad():
            ref = [r.numpy() for r in ref_net(x)]
        got = sess.run(None, {"img256": x.numpy()})
        for n, g, r in zip(names, got, ref):
            worst[n] = max(worst.get(n, 0.0), float(np.abs(g - r.reshape(g.shape)).max()))
    log.info("%s %.1f MB  max|err| vs autocast on example faces %s", path.name, path.stat().st_size / 1e6,
             {n: f"{e:.2e}" for n, e in worst.items()})
    bad = {n: e for n, e in worst.items() if e > tol}
    if bad:
        raise RuntimeError(f"{path.name}: fp16 graph differs from the package's autocast run: {bad}")
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    # the fused eval fast path (aten::_transformer_encoder_layer_fwd) has no ONNX export; same math without it
    torch.backends.mha.set_fastpath_enabled(False)
    nets = load_nets()
    report = {}
    img = torch.rand(1, 3, 256, 256)
    report["motion_extractor"] = export_motion_extractor(nets["me"], out / "motion_extractor.onnx")
    report["appearance"] = export(nets["ae"], (img,), ["img256"], ["f_s"], out / "appearance.onnx")
    # hubert: export at one length, check at another to prove the dynamic axis (and the local mask) is not baked in
    report["hubert_body"] = export(HubertBody(nets["hs"]), (torch.randn(1, 16000 * 3) * 0.1,), ["wav"], ["h50"],
                                   out / "hubert_body.onnx", dynamic={"wav": {1: "S"}, "h50": {1: "T50"}},
                                   check_inputs=(torch.randn(1, 16000 * 7 + 1234) * 0.1,))
    d = nets["hs"].proj_in[1].out_features
    report["hubert_out"] = export(nets["hs"].out, (torch.randn(1, 75, d),), ["h25"], ["feat"], out / "hubert_out.onnx",
                                  dynamic={"h25": {1: "N"}, "feat": {1: "N"}}, check_inputs=(torch.randn(1, 213, d),))
    report["lmdm"] = export(LMDM(nets["lm"]), (torch.randn(1, 80, 265), torch.randn(1, 265), torch.randn(1, 80, 1103),
                                               torch.full((1,), 999)),
                            ["x", "kp_cond", "aud_cond", "t"], ["motion"], out / "lmdm.onnx")
    report["stitch"] = export(nets["st"], (torch.randn(1, 21, 3) * 0.1, torch.randn(1, 21, 3) * 0.1), ["kp_s", "kp_d"],
                              ["kp_d_new"], out / "stitch.onnx")
    (out / "export_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
