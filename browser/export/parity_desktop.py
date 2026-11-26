"""Desktop parity check of the browser driver (web/py/web_avatar.py) against the package's Avatar, stage by stage.

  python browser/export/parity_desktop.py [face.jpg] [audio.wav]   # from the repository root, package installed

web_avatar runs with its networks on onnxruntime-CPU (web/models) instead of onnxruntime-web, and MediaPipe from the
Python package instead of the JS one; the package's motion noise is recorded and injected so both sides sample the
same motion. Prints max abs differences of: crop landmarks, source keypoints, audio features, motion, per-frame kp.
"""
import math
import sys
import types
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parents[2]  # repository root (browser/export/ -> ../..)
sys.path[:0] = [str(PKG), str(ROOT / "web" / "py")]

# pyodide stand-ins, only so web_avatar imports; every function that used them is replaced below
sys.modules["js"] = types.SimpleNamespace(Object=types.SimpleNamespace(fromEntries=dict))
ffi = types.ModuleType("pyodide.ffi")
ffi.run_sync, ffi.to_js = (lambda x: x), (lambda x, **k: x)
sys.modules["pyodide"], sys.modules["pyodide.ffi"] = types.ModuleType("pyodide"), ffi

import librosa  # noqa: E402  (real modules first, so web_avatar's setdefault shims do not replace them)
import scipy.special  # noqa: E402,F401

from ampixa_talkinghead import avatar as A  # noqa: E402
from ampixa_talkinghead.detector import FaceLandmarks  # noqa: E402
import web_avatar as W  # noqa: E402

SESS = {}


def net(name, **feeds):
    if name not in SESS:
        SESS[name] = ort.InferenceSession(str(ROOT / "web" / "models" / f"{name}.onnx"), providers=["CPUExecutionProvider"])
    s = SESS[name]
    return dict(zip([o.name for o in s.get_outputs()], s.run(None, feeds)))


def main():
    face = sys.argv[1] if len(sys.argv) > 1 else str(PKG / "examples/faces/face06.jpg")
    audio = sys.argv[2] if len(sys.argv) > 2 else str(PKG / "examples/audio/english_female_1.wav")
    W.net = net
    real = FaceLandmarks()
    W.JSFaceLandmarks.mesh = lambda self, img: real.mesh(img)
    W.run_sync = lambda x: x
    W.js = types.SimpleNamespace(thAppearance=lambda x: None, Object=types.SimpleNamespace(fromEntries=dict))
    W.to_js = lambda x, **k: x

    # package side, recording its motion noise
    noise = []
    orig_call = A._OneStepMotion.__call__

    def rec(self, kp_cond, aud_cond, st):
        x = torch.randn((1, self.seq_frames, 265))
        noise.append(x.numpy().copy())
        t = torch.full((1,), A.T_MAX)
        with torch.no_grad():
            return self.net(x, torch.from_numpy(kp_cond), torch.from_numpy(aud_cond), t, cond_drop_prob=0).numpy()
    A._OneStepMotion.__call__ = rec
    pa = A.Avatar(face)
    wav, _ = librosa.load(audio, sr=A.SR)
    n = math.ceil(len(wav) / A.SR * A.FPS)
    p_feat = pa._audio_features(wav, n)
    pa._motion = A._OneStepMotion()
    A._seed(1)
    p_motion = pa._motion_seq(p_feat, A._emotion(None, pa.kw["emo"]))
    A._OneStepMotion.__call__ = orig_call

    # web driver side
    import cv2
    img = cv2.cvtColor(cv2.imread(face), cv2.COLOR_BGR2RGB)
    wa = W.WebAvatar(img, pa.kw)
    w_feat = wa._audio_features(wav, n)
    rng = np.random.default_rng(1)
    w_motion = wa._motion_seq(w_feat, W._emotion(None, pa.kw["emo"]), rng, noise)
    d = lambda a, b: float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max())
    pk, wk = pa.info["x_s_info_lst"][0], wa.info["x_s_info_lst"][0]
    print("M_c2o           ", d(pa.info["M_c2o_lst"][0], wa.info["M_c2o_lst"][0]))
    print("source kp       ", {k: round(d(pk[k], wk[k]), 5) for k in pk})
    print("eye open/ball   ", d(pa.info["eye_open_lst"][0], wa.info["eye_open_lst"][0]), d(pa.info["eye_ball_lst"][0], wa.info["eye_ball_lst"][0]))
    print("audio feat      ", d(p_feat, w_feat), "scale", float(np.abs(p_feat).max()), p_feat.shape, w_feat.shape)
    keys = sorted(p_motion[0])
    print("motion frames   ", len(p_motion), len(w_motion))
    ex_p = np.stack([np.asarray(m["exp"]).ravel() for m in p_motion]); ex_w = np.stack([np.asarray(m["exp"]).ravel() for m in w_motion])
    print("exp over time   ", "pkg std", float(ex_p.std(0).mean()), "web std", float(ex_w.std(0).mean()), "same object", p_motion[5]["exp"] is w_motion[5]["exp"],
          "raw diff", float(np.abs(ex_p - ex_w).max()), "lmdm calls (noise draws)", len(noise))
    print("audio16k        ", "samples", len(wav), "rms", float(np.sqrt(np.mean(wav.astype(np.float64) ** 2))))
    plan = wa.plan(wav, seed=1, noise=noise)
    kd = np.asarray(plan["kp_d"]).reshape(-1, 63)
    print("kp_d            ", "mean temporal std", float(kd.std(0).mean()), "kp_d[0..5]", np.round(kd[0, :6], 4))
    print("motion per key  ", {k: round(max(d(a[k], b[k]) for a, b in zip(p_motion, w_motion)), 5) for k in keys})


if __name__ == "__main__":
    main()
