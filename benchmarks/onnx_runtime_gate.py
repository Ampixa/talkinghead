"""Stage-level ONNX Runtime versus PyTorch gate.

Run from the repository root with the development environment, for example:
  PYTHONPATH=. ~/github/ditto/.venv/bin/python benchmarks/onnx_runtime_gate.py --output report.json
"""
import argparse
import json
import math
import time
from pathlib import Path

import librosa
import numpy as np
import torch

from ampixa_talkinghead import Avatar
from ampixa_talkinghead import renderers, weights
from ampixa_talkinghead.avatar import _TorchOneStepMotion, _emotion
from ampixa_talkinghead.nets.stitching_network import StitchingNetwork
from ampixa_talkinghead.onnx_runtime import OneStepMotion


class Recorder:
    def __init__(self, motion):
        self.motion = motion
        self.outputs = []

    @property
    def seq_frames(self):
        return self.motion.seq_frames

    def setup(self, sampling_timesteps):
        self.motion.setup(sampling_timesteps)

    def __call__(self, kp_cond, aud_cond, sampling_timesteps):
        output = self.motion(kp_cond, aud_cond, sampling_timesteps)
        self.outputs.append(output.copy())
        return output


def maximum_error(left, right):
    return float(np.max(np.abs(np.asarray(left, dtype=np.float32) - np.asarray(right, dtype=np.float32))))


def psnr(reference, candidate):
    reference = np.asarray(reference, dtype=np.float32)
    candidate = np.asarray(candidate, dtype=np.float32)
    mse = float(np.mean((reference - candidate) ** 2))
    peak = float(np.max(np.abs(reference)))
    return float(20 * np.log10(max(peak, 1e-12)) - 10 * np.log10(max(mse, 1e-30)))


def compare_faces(root):
    worst = {key: 0.0 for key in ("pitch", "yaw", "roll", "t", "exp", "scale", "kp")}
    appearance = {}
    started = time.perf_counter()
    for face in sorted((root / "examples" / "faces").glob("*.jpg")):
        onnx = Avatar(face, network_backend="onnx")
        pytorch = Avatar(face, network_backend="torch")
        for key in worst:
            worst[key] = max(worst[key], maximum_error(onnx.info["x_s_info_lst"][0][key],
                                                        pytorch.info["x_s_info_lst"][0][key]))
        appearance[face.name] = psnr(pytorch.info["f_s_lst"][0], onnx.info["f_s_lst"][0])
    return {
        "count": len(appearance),
        "motion_max_abs": worst,
        "appearance_psnr_db": appearance,
        "appearance_psnr_min_db": min(appearance.values()),
        "elapsed_s": round(time.perf_counter() - started, 3),
    }


def load_stitch():
    model = StitchingNetwork()
    checkpoint = torch.load(weights.path("common/stitch_network.pth"), map_location="cpu", weights_only=True)
    state = checkpoint["retarget_shoulder"]
    model.load_state_dict({key.replace("module.", ""): value.float() for key, value in state.items()})
    return model.eval()


def compare_clips(root):
    source = root / "examples" / "faces" / "face04.jpg"
    onnx = Avatar(source, network_backend="onnx")
    pytorch = Avatar(source, network_backend="torch")
    stitch = load_stitch()
    audio_cosine = {}
    lmdm_errors = {}
    motion_errors = {}
    stitch_error = 0.0
    started = time.perf_counter()

    for clip in sorted((root / "examples" / "audio").glob("*.wav")):
        wav, _ = librosa.load(str(clip), sr=16000)
        frames = math.ceil(len(wav) / 16000 * 25)
        onnx_features = onnx._audio_features(wav, frames)
        torch_features = pytorch._audio_features(wav, frames)
        cosine = np.sum(onnx_features * torch_features, axis=1) / (
            np.linalg.norm(onnx_features, axis=1) * np.linalg.norm(torch_features, axis=1)
        )
        audio_cosine[clip.name] = {"min": float(cosine.min()), "mean": float(cosine.mean())}

        onnx_rng = np.random.default_rng(1)
        torch_rng = np.random.default_rng(1)
        onnx_motion = Recorder(OneStepMotion(onnx._onnx_networks(), lambda: onnx_rng.standard_normal(
            (1, 80, 265), dtype=np.float32)))
        torch_motion = Recorder(_TorchOneStepMotion(lambda: torch_rng.standard_normal(
            (1, 80, 265), dtype=np.float32)))
        onnx._motion, pytorch._motion = onnx_motion, torch_motion
        emotion = _emotion(None, pytorch.kw["emo"])
        onnx_sequence = onnx._motion_seq(torch_features, emotion)
        torch_sequence = pytorch._motion_seq(torch_features, emotion)
        if len(onnx_motion.outputs) != len(torch_motion.outputs):
            raise RuntimeError(
                f"LMDM call count differs for {clip.name}: {len(onnx_motion.outputs)} vs {len(torch_motion.outputs)}"
            )
        lmdm_errors[clip.name] = max(
            maximum_error(left, right) for left, right in zip(onnx_motion.outputs, torch_motion.outputs)
        )
        motion_errors[clip.name] = max(
            maximum_error(left[key], right[key])
            for left, right in zip(onnx_sequence, torch_sequence)
            for key in ("pitch", "yaw", "roll", "t", "exp", "scale")
        )

        kp_s = pytorch.info["x_s_info_lst"][0]["kp"].reshape(1, 21, 3).astype(np.float32)
        kp_d = kp_s + np.asarray(torch_sequence[0]["exp"], dtype=np.float32).reshape(1, 21, 3)
        with torch.no_grad():
            torch_stitched = stitch(torch.from_numpy(kp_s), torch.from_numpy(kp_d)).numpy()
        stitch_error = max(stitch_error, maximum_error(onnx._onnx_networks().stitch(kp_s, kp_d), torch_stitched))

    return {
        "count": len(audio_cosine),
        "hubert_cosine": audio_cosine,
        "hubert_cosine_min": min(value["min"] for value in audio_cosine.values()),
        "lmdm_max_abs": lmdm_errors,
        "lmdm_max_abs_worst": max(lmdm_errors.values()),
        "motion_sequence_max_abs": motion_errors,
        "motion_sequence_max_abs_worst": max(motion_errors.values()),
        "stitch_max_abs": stitch_error,
        "elapsed_s": round(time.perf_counter() - started, 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    report = {
        "faces": compare_faces(root),
        "clips": compare_clips(root),
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.output:
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
