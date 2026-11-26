"""Browser driver for ampixa-talkinghead (runs in Pyodide).

Mirrors ampixa_talkinghead/avatar.py for a single photo, using the package's own ops/, detector.py, gestures.py and
_compositor.PutBack unchanged (copied into the Pyodide filesystem by web/app.js). What differs from avatar.py:
  - networks run in onnxruntime-web; Python calls them through `net()` (JS, awaited with pyodide.ffi.run_sync);
  - MediaPipe runs as the JS face landmarker (same face_landmarker.task model); detector.FaceLandmarks.crop_landmarks
    is reused as is, only mesh() calls JS;
  - the per-frame render (warp + decoder + paste-back + encode) runs in JS; Python returns the per-frame keypoints
    and the paste-back maps.
  - the motion noise comes from numpy's generator, not torch.randn, so a seed gives a different (equally valid)
    sample than the Python package; `noise` lets a parity test inject the package's draws. Blink timing (`random`)
    is seeded exactly as avatar._seed, so it matches the package.
"""
import io
import json
import math
import random
import sys
import types

import numpy as np


def _install_shims():
    """Modules the package imports but the browser path never uses (or replaces)."""
    def softmax(x, axis=None):  # scipy.special.softmax, same arithmetic (only this function is used by ops/)
        x = np.asarray(x)
        e = np.exp(x - np.amax(x, axis=axis, keepdims=True))
        return e / np.sum(e, axis=axis, keepdims=True)

    def unavailable(mod):
        m = types.ModuleType(mod)

        def __getattr__(name):
            raise RuntimeError(f"{mod}.{name} is not available in the browser build")
        m.__getattr__ = __getattr__
        return m

    scipy, special = types.ModuleType("scipy"), types.ModuleType("scipy.special")
    special.softmax = softmax
    scipy.special = special
    mp, tasks, tasks_py = types.ModuleType("mediapipe"), types.ModuleType("mediapipe.tasks"), types.ModuleType("mediapipe.tasks.python")
    tasks_py.BaseOptions = tasks_py.vision = None  # detector.py imports these; JSFaceLandmarks never touches them
    mp.tasks, tasks.python = tasks, tasks_py
    mods = {"scipy": scipy, "scipy.special": special, "mediapipe": mp, "mediapipe.tasks": tasks,
            "mediapipe.tasks.python": tasks_py, "librosa": unavailable("librosa"), "imageio": unavailable("imageio")}
    for k, v in mods.items():
        sys.modules.setdefault(k, v)


_install_shims()

import cv2  # noqa: E402
import js  # noqa: E402
from pyodide.ffi import run_sync, to_js  # noqa: E402

from ampixa_talkinghead._compositor import PutBack  # noqa: E402
from ampixa_talkinghead.detector import FaceLandmarks  # noqa: E402
from ampixa_talkinghead.gestures import gesture_offsets  # noqa: E402
from ampixa_talkinghead.ops.audio2motion import Audio2Motion  # noqa: E402
from ampixa_talkinghead.ops.condition_handler import ConditionHandler  # noqa: E402
from ampixa_talkinghead.ops.crop import crop_image  # noqa: E402
from ampixa_talkinghead.ops.eye_info import EyeAttrUtilsByMP  # noqa: E402
from ampixa_talkinghead.ops.motion_stitch import MotionStitch  # noqa: E402

EMOTIONS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise", "contempt")  # as avatar.py
FPS, SR, HOP25 = 25, 16000, 640  # as avatar.py / nets/hubert_student.py
T_MAX = 999


def net(name, **feeds):
    """Run web/models/<name>.onnx in onnxruntime-web (JS thNet) and return its outputs as numpy arrays."""
    js_feeds = {k: {"data": to_js(np.ascontiguousarray(v).ravel()), "shape": list(v.shape)} for k, v in feeds.items()}
    res = run_sync(js.thNet(name, to_js(js_feeds, dict_converter=js.Object.fromEntries)))
    out = {}
    for k in res.object_keys():
        t = getattr(res, k)
        out[k] = np.asarray(t.data.to_py()).reshape(tuple(t.shape.to_py()))
    return out


def array(buf, dtype, shape):
    """JS TypedArray -> numpy array (copied) of the given dtype and shape."""
    return np.frombuffer(buf.to_py(), dtype=dtype).reshape(tuple(shape.to_py() if hasattr(shape, "to_py") else shape)).copy()


def load_defaults(meta_text, npz_bytes):
    """avatar.load_defaults, reading the two files' contents instead of paths."""
    raw = npz_bytes.to_py() if hasattr(npz_bytes, "to_py") else npz_bytes
    meta, arrays = json.loads(meta_text), np.load(io.BytesIO(bytes(raw)))

    def build(key):
        m = meta[key]
        if m["type"] == "array":
            return arrays[key]
        if m["type"] == "value":
            return m["value"]
        if m["type"] == "dict":
            return {k: build(f"{key}.{k}") for k in m["keys"]}
        return [build(f"{key}.{i}") for i in range(m["len"])]

    return build("kw")


class JSFaceLandmarks(FaceLandmarks):
    """detector.FaceLandmarks with mesh() answered by the JS MediaPipe face landmarker (CPU delegate)."""

    def __init__(self):
        pass

    def close(self):
        pass

    def mesh(self, img_rgb):
        img = np.ascontiguousarray(img_rgb, dtype=np.uint8)
        res = js.thMesh(to_js(img.ravel()), img.shape[1], img.shape[0])
        if res is None:
            return None
        return np.asarray(res.to_py(), dtype=np.float32).reshape(-1, 3)


class _OneStepMotion:
    """avatar._OneStepMotion with the network in onnxruntime-web and numpy noise."""

    seq_frames = 80

    def __init__(self, rng, noise=None):
        self.rng, self.noise = rng, list(noise) if noise is not None else None

    def setup(self, sampling_timesteps):
        pass

    def __call__(self, kp_cond, aud_cond, sampling_timesteps):
        x_T = self.noise.pop(0) if self.noise else self.rng.standard_normal((1, self.seq_frames, 265), dtype=np.float32)
        return net("lmdm", x=np.asarray(x_T, np.float32), kp_cond=np.asarray(kp_cond, np.float32),
                   aud_cond=np.asarray(aud_cond, np.float32), t=np.full((1,), T_MAX, np.int64))["motion"]


def _emotion(e, default):
    if e is None:
        return default
    if isinstance(e, str):
        if e.lower() not in EMOTIONS:
            raise ValueError(f"unknown emotion {e!r}; one of {EMOTIONS}")
        return EMOTIONS.index(e.lower())
    raise ValueError(f"emotion must be None or one of {EMOTIONS}, not {e!r}")


class WebAvatar:
    """WebAvatar(img_rgb, kw) registers the photo (the appearance features stay in JS); plan(wav) returns the per-frame
    keypoints for the JS render loop."""

    def __init__(self, img_rgb, kw):
        self.kw = kw
        self.info = self._register(np.asarray(img_rgb, dtype=np.uint8))

    def _register(self, img):
        kw = self.kw
        h, w = img.shape[:2]  # avatar._load_frames: longest side <= max_size, even sizes
        s = min(1.0, kw["max_size"] / max(h, w))
        nh, nw = int(round(h * s)), int(round(w * s))
        nh, nw = nh - nh % 2, nw - nw % 2
        if (nh, nw) != (h, w):
            img = cv2.resize(img, (nw, nh))
        face = JSFaceLandmarks()
        lmk = face.crop_landmarks(img)
        if lmk is None or not len(lmk):
            raise ValueError("no usable frontal face found in the photo (MediaPipe face landmarker found no face)")
        crop = crop_image(img, np.asarray(lmk, dtype=np.float32), dsize=512, scale=kw["crop_scale"],
                          vx_ratio=kw["crop_vx_ratio"], vy_ratio=kw["crop_vy_ratio"], flag_do_rot=kw["crop_flag_do_rot"],
                          pt_crop_flag=False)
        img_crop = crop["img_crop"]
        mesh = face.mesh(img_crop)
        if mesh is None:
            raise ValueError("no face found in the aligned crop (eye state); is the face occluded?")
        attr = EyeAttrUtilsByMP(mesh[None])
        eyes = (attr.LR_open().reshape(-1, 2), attr.LR_ball_move().reshape(-1, 6))
        rgb256 = cv2.resize(img_crop, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = rgb256.transpose(2, 0, 1)[None].copy()
        pred = net("motion_extractor", img256=x)
        kp = {k: pred[k].astype(np.float32) for k in ("pitch", "yaw", "roll", "t", "exp", "scale", "kp")}
        kp["exp"], kp["kp"] = kp["exp"].reshape(1, -1), kp["kp"].reshape(1, -1)
        run_sync(js.thAppearance(to_js(x.ravel())))  # f_s stays in JS for the render loop
        return {"x_s_info_lst": [kp], "M_c2o_lst": [crop["M_c2o"]], "eye_open_lst": [eyes[0]], "eye_ball_lst": [eyes[1]],
                "sc": kp["kp"].flatten(), "is_image_flag": True, "img_rgb_lst": [img]}

    def image(self):
        """The (possibly resized) photo the render composites onto, as (uint8 bytes, width, height)."""
        img = self.info["img_rgb_lst"][0]
        return to_js(np.ascontiguousarray(img).ravel()), img.shape[1], img.shape[0]

    def putback_maps(self):
        """_compositor.PutBack's cached paste-back for this photo: roi, mask and OpenCV fixed-point sampling maps."""
        img, M = self.info["img_rgb_lst"][0], self.info["M_c2o_lst"][0]
        pb = PutBack()
        pb._prepare(img.shape[0], img.shape[1], M[:2, :])
        if pb.roi is None:
            raise ValueError("the face crop maps outside the photo; nothing to paste back")
        x0, x1, y0, y1 = pb.roi
        return to_js({"roi": [x0, x1, y0, y1], "mask": to_js(pb.mask_roi.astype(np.float32).ravel()),
                      "map1": to_js(pb.map1.astype(np.int16).ravel()), "map2": to_js(pb.map2.astype(np.uint16).ravel())},
                     dict_converter=js.Object.fromEntries)

    def _audio_features(self, wav, n):
        y = np.pad(wav, (0, max(0, n * HOP25 + 400 - len(wav)))).astype(np.float32)
        h = net("hubert_body", wav=y[None])["h50"]
        t50 = 2 * n
        if h.shape[1] < t50:  # F.pad(..., mode="replicate") along time
            h = np.concatenate([h, np.repeat(h[:, -1:], t50 - h.shape[1], axis=1)], axis=1)
        h = h[:, :t50].reshape(h.shape[0], n, 2, -1).mean(2)
        return net("hubert_out", h25=h.astype(np.float32))["feat"][0]

    def _motion_seq(self, aud_feat, emo, rng, noise):
        kw = self.kw
        ch = ConditionHandler(use_emo=True, use_sc=True, use_eye_open=True, use_eye_ball=True, seq_frames=80)
        ch.setup(self.info, emo, eye_f0_mode=kw["eye_f0_mode"], ch_info=kw["ch_info"])
        a2m = Audio2Motion(_OneStepMotion(rng, noise))
        a2m.setup(ch.x_s_info_0, overlap_v2=kw["overlap_v2"], fix_kp_cond=kw["fix_kp_cond"],
                  fix_kp_cond_dim=kw["fix_kp_cond_dim"], sampling_timesteps=1, online_mode=False,
                  v_min_max_for_clip=kw["v_min_max_for_clip"], smo_k_d=kw["smo_k_d"])
        cond = ch(aud_feat, 0)
        n, res = len(cond), None
        for idx in range(0, n, a2m.valid_clip_len):
            c = cond[idx:idx + a2m.seq_frames][None]
            if c.shape[1] < a2m.seq_frames:
                c = np.concatenate([c, np.stack([c[:, -1]] * (a2m.seq_frames - c.shape[1]), 1)], 1)
            res = a2m(c, res)
        res = a2m._smo(res[:, :n], 0, n)
        return a2m.cvt_fmt(res)

    def plan(self, wav, emotion=None, head_motion=1.0, gestures=None, seed=1, noise=None):
        """wav: float32 mono at 16 kHz. Returns {"n", "kp_s", "kp_d"} (kp: n x 21 x 3 float32, flattened for JS)."""
        wav = np.asarray(wav, dtype=np.float32)
        if len(wav) == 0:
            raise ValueError("the audio contains no samples")
        n = math.ceil(len(wav) / SR * FPS)
        feat = self._audio_features(wav, n)
        rng = np.random.default_rng(seed)
        random.seed(seed)  # as avatar._seed: MotionStitch draws blink timing from `random` (identical to the package)
        np.random.seed(seed)
        motion = self._motion_seq(feat, _emotion(emotion, self.kw["emo"]), rng, noise)
        kw, info = self.kw, self.info
        ctrl = dict(kw["overall_ctrl_info"])
        if head_motion != 1.0:
            ctrl["pose_gain"] = float(head_motion)
        ms = MotionStitch(lambda kp_s, kp_d: net("stitch", kp_s=np.asarray(kp_s, np.float32).reshape(1, 21, 3),
                                                 kp_d=np.asarray(kp_d, np.float32).reshape(1, 21, 3))["kp_d_new"])
        ms.setup(N_d=kw["N_d"], use_d_keys=kw["use_d_keys"], relative_d=kw["relative_d"], drive_eye=kw["drive_eye"],
                 delta_eye_arr=kw["delta_eye_arr"], delta_eye_open_n=kw["delta_eye_open_n"],
                 fade_out_keys=tuple(kw["fade_out_keys"]), fade_type=kw["fade_type"], flag_stitching=kw["flag_stitching"],
                 is_image_flag=True, x_s_info=info["x_s_info_lst"][0], d0=None, ch_info=kw["ch_info"],
                 overall_ctrl_info=ctrl)
        ms.set_Nd(n)
        gest = gesture_offsets(list(gestures or []), len(motion))
        kp = [ms(info["x_s_info_lst"][0], motion[i], **gest[i]) for i in range(len(motion))]
        kp_s = np.concatenate([k[0] for k in kp]).astype(np.float32)
        kp_d = np.concatenate([k[1] for k in kp]).astype(np.float32)
        return to_js({"n": len(motion), "kp_s": to_js(kp_s.ravel()), "kp_d": to_js(kp_d.ravel())},
                     dict_converter=js.Object.fromEntries)
