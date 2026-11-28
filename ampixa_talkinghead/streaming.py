"""Stateful low-latency rendering from 16 kHz mono PCM.

The audio encoder has four 50 fps frames (80 ms) of future context.  LMDM
predicts 80 video frames at a time and subsequent predictions overlap by ten
frames.  A session therefore refines the current prediction while PCM arrives,
commits it once all 80 conditions are stable, and carries Audio2Motion's
``res`` state into the next window.  Rendering is performed in batches of at
most four frames, which is the Core ML/TensorRT batch contract.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time
from typing import TYPE_CHECKING

import numpy as np

from ._compositor import PutBack
from .avatar import FPS, HOP25, SR, _emotion, _seed
from .gestures import gesture_offsets
from .ops.audio2motion import Audio2Motion
from .ops.condition_handler import ConditionHandler, _mirror_index
from .ops.motion_stitch import MotionStitch

if TYPE_CHECKING:
    from .avatar import Avatar


AUDIO_LOOKAHEAD_50FPS = 4
AUDIO_LOOKAHEAD_SAMPLES = AUDIO_LOOKAHEAD_50FPS * (SR // 50)
AUDIO_RECOMPUTE_CONTEXT = 20  # 25 fps frames; covers transformer + positional-convolution history
STREAM_OUTPUTS = ("crop", "pasteback", "both")
LIP_MODES = ("continuous", "chunk")


@dataclass(frozen=True)
class StreamFrame:
    """One rendered video frame.

    ``crop`` is a 512x512 RGB uint8 image when requested. ``frame`` is the
    source-sized RGB uint8 paste-back when requested.  ``index`` is zero-based
    on the session's 25 fps timeline.
    """

    index: int
    crop: np.ndarray | None
    frame: np.ndarray | None


class StreamSession:
    """A stateful stream created by :meth:`Avatar.stream`.

    ``push`` accepts little-endian signed int16 bytes or a one-dimensional
    numpy array containing int16 PCM or finite float PCM in [-1, 1].  It returns
    every newly available :class:`StreamFrame`.  ``flush`` pads only the final
    encoder/motion context and returns the tail. ``end`` is an alias for
    ``flush``.

    Scripted gestures are supported.  ``gestures='auto'`` is deliberately
    rejected: the file API's prosody detector depends on the complete clip and
    cannot be reproduced causally without changing already emitted frames.
    Blink timing, motion noise and caller-supplied gesture timing are stable for
    a given seed.  Pass ``expected_samples`` when known to make the blink
    timeline use the same final length as ``speak``; otherwise it uses a seeded
    long-running timeline.
    """

    def __init__(
        self,
        avatar: Avatar,
        *,
        emotion=None,
        head_motion: float | None = None,
        gestures=None,
        seed: int = 1,
        output: str = "crop",
        expected_samples: int | None = None,
        motion_lookahead_frames: int = 2,
        output_fps: int = FPS,
        stitching: bool = True,
        lip_mode: str = "continuous",
    ):
        if output not in STREAM_OUTPUTS:
            raise ValueError(f"output must be one of {STREAM_OUTPUTS}, not {output!r}")
        if gestures == "auto":
            raise ValueError("streaming gestures='auto' is not causal; pass a scripted gesture list or None")
        if expected_samples is not None and (
            isinstance(expected_samples, bool)
            or not isinstance(expected_samples, int)
            or expected_samples <= 0
        ):
            raise ValueError("expected_samples must be a positive integer or None")
        if (
            isinstance(motion_lookahead_frames, bool)
            or not isinstance(motion_lookahead_frames, int)
            or not 0 <= motion_lookahead_frames < 80
        ):
            raise ValueError("motion_lookahead_frames must be an integer from 0 through 79")
        if output_fps not in (20, FPS):
            raise ValueError(f"output_fps must be 20 or {FPS}, not {output_fps!r}")
        if not isinstance(stitching, bool):
            raise TypeError("stitching must be a boolean")
        if lip_mode not in LIP_MODES:
            raise ValueError(f"lip_mode must be one of {LIP_MODES}, not {lip_mode!r}")
        if getattr(avatar, "_stream_session", None) is not None:
            raise RuntimeError("this Avatar already has an active streaming session; flush or close it first")

        self.avatar = avatar
        self.output = output
        self.seed = int(seed)
        self.expected_samples = None if expected_samples is None else int(expected_samples)
        self.motion_lookahead_frames = motion_lookahead_frames
        self.output_fps = output_fps
        self.stitching = stitching
        self.lip_mode = lip_mode
        self._gesture_spec = list(gestures or [])
        self._pcm = np.empty(0, dtype=np.float32)
        self._feature_cache: np.ndarray | None = None
        self._feature_stable = 0
        self._emitted = 0
        self._rendered = 0
        self._closed = False
        self._failed = False
        self._in_call = threading.Lock()
        self._started_at: float | None = None
        self._first_frame_at: float | None = None
        self._push_ms: list[float] = []
        self._noise_rng = np.random.default_rng(self.seed)
        self._noises: list[np.ndarray] = []
        self._committed_result: np.ndarray | None = None
        self._next_window = 0
        self._lip_deltas: dict[int, np.ndarray] = {}
        self._continuous_d0_exp: np.ndarray | None = None
        self._putback = PutBack() if output in ("pasteback", "both") else None

        if head_motion is None:
            head_motion = 1.0 if avatar.info["is_image_flag"] else 0.0
        self._head_motion = float(head_motion)

        avatar._ensure_renderer()
        self._ensure_motion()
        self._condition = ConditionHandler(
            use_emo=True, use_sc=True, use_eye_open=True, use_eye_ball=True, seq_frames=80
        )
        self._emotion = _emotion(emotion, avatar.kw["emo"])
        self._condition.setup(
            avatar.info,
            self._emotion,
            eye_f0_mode=avatar.kw["eye_f0_mode"],
            ch_info=avatar.kw["ch_info"],
        )
        self._a2m = Audio2Motion(avatar._motion)
        self._a2m.setup(
            self._condition.x_s_info_0,
            overlap_v2=avatar.kw["overlap_v2"],
            fix_kp_cond=avatar.kw["fix_kp_cond"],
            fix_kp_cond_dim=avatar.kw["fix_kp_cond_dim"],
            sampling_timesteps=1,
            online_mode=False,
            v_min_max_for_clip=avatar.kw["v_min_max_for_clip"],
            smo_k_d=avatar.kw["smo_k_d"],
        )
        self._motion_stitch = self._new_motion_stitch()
        avatar._stream_session = self

    def _ensure_motion(self) -> None:
        avatar = self.avatar
        if avatar._motion is None:
            if avatar.network_backend == "onnx":
                from .onnx_runtime import OneStepMotion

                avatar._motion = OneStepMotion(avatar._onnx_networks(), lambda: avatar._noise())
            else:
                from .avatar import _TorchOneStepMotion

                avatar._motion = _TorchOneStepMotion(lambda: avatar._noise())

    def _new_motion_stitch(self) -> MotionStitch:
        avatar = self.avatar
        kw = avatar.kw
        control = dict(kw["overall_ctrl_info"])
        if self._head_motion != 1.0:
            control["pose_gain"] = self._head_motion
        motion_stitch = MotionStitch(avatar._stitch)
        _seed(self.seed)
        motion_stitch.setup(
            N_d=-1,
            use_d_keys=kw["use_d_keys"],
            relative_d=kw["relative_d"],
            drive_eye=kw["drive_eye"],
            delta_eye_arr=kw["delta_eye_arr"],
            delta_eye_open_n=kw["delta_eye_open_n"],
            fade_out_keys=tuple(kw["fade_out_keys"]),
            fade_type=kw["fade_type"],
            flag_stitching=kw["flag_stitching"] and self.stitching,
            is_image_flag=avatar.info["is_image_flag"],
            x_s_info=avatar.info["x_s_info_lst"][0],
            d0=None,
            ch_info=kw["ch_info"],
            overall_ctrl_info=control,
        )
        if self.expected_samples is not None:
            motion_stitch.set_Nd(math.ceil(self.expected_samples / SR * FPS))
        return motion_stitch

    @property
    def stats(self) -> dict[str, object]:
        first_ms = None
        if self._started_at is not None and self._first_frame_at is not None:
            first_ms = round(1000 * (self._first_frame_at - self._started_at), 1)
        steady = self._push_ms[1:] if len(self._push_ms) > 1 else []
        return {
            "frames": self._rendered,
            "timeline_frames": self._emitted,
            "samples": len(self._pcm),
            "first_frame_ms": first_ms,
            "mean_push_ms": round(float(np.mean(self._push_ms)), 1) if self._push_ms else None,
            "steady_push_ms": round(float(np.mean(steady)), 1) if steady else None,
            "backend": self.avatar.backend,
            "closed": self._closed,
        }

    def push(self, pcm_chunk) -> list[StreamFrame]:
        """Append PCM and return newly stable rendered frames."""
        if self._closed:
            raise RuntimeError("cannot push after the streaming session has ended")
        if self._failed:
            raise RuntimeError("cannot reuse a streaming session after an earlier push failed")
        if not self._in_call.acquire(blocking=False):
            raise RuntimeError("concurrent calls on one streaming session are not supported")
        started = time.perf_counter()
        if self._started_at is None:
            self._started_at = started
        try:
            chunk = self._convert_pcm(pcm_chunk)
            if not len(chunk):
                return []
            if self.lip_mode == "chunk":
                self._cache_chunk_lips(chunk)
            self._pcm = np.concatenate((self._pcm, chunk))
            encoder_stable = max(0, (len(self._pcm) - AUDIO_LOOKAHEAD_SAMPLES) // HOP25)
            stable = max(0, encoder_stable - self.motion_lookahead_frames)
            frames = self._produce(stable, encoder_stable=encoder_stable, final=False)
            if frames and self._first_frame_at is None:
                self._first_frame_at = time.perf_counter()
            return frames
        except Exception:
            self._failed = True
            self.close()
            raise
        finally:
            self._push_ms.append(1000 * (time.perf_counter() - started))
            self._in_call.release()

    def flush(self) -> list[StreamFrame]:
        """Render the remaining tail, close the session, and return tail frames."""
        if self._closed:
            return []
        if self._failed:
            self.close()
            raise RuntimeError("cannot flush a streaming session after an earlier push failed")
        if not self._in_call.acquire(blocking=False):
            raise RuntimeError("concurrent calls on one streaming session are not supported")
        started = time.perf_counter()
        try:
            if not len(self._pcm):
                raise ValueError("cannot flush an empty PCM stream")
            total = math.ceil(len(self._pcm) / HOP25)
            frames = self._produce(total, encoder_stable=total, final=True)
            if frames and self._first_frame_at is None:
                self._first_frame_at = time.perf_counter()
            return frames
        except Exception:
            self._failed = True
            raise
        finally:
            self._push_ms.append(1000 * (time.perf_counter() - started))
            self.close()
            self._in_call.release()

    end = flush

    def close(self) -> None:
        """Release session ownership without rendering a tail."""
        if self._closed:
            return
        self._closed = True
        if self._putback is not None and self._putback.pool is not None:
            self._putback.pool.shutdown(wait=True)
        if getattr(self.avatar, "_stream_session", None) is self:
            self.avatar._stream_session = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None and not self._closed:
            self.flush()
        else:
            self.close()

    @staticmethod
    def _convert_pcm(chunk) -> np.ndarray:
        if isinstance(chunk, (bytes, bytearray, memoryview)):
            raw = memoryview(chunk)
            if raw.nbytes % 2:
                raise ValueError("int16 PCM byte length must be even")
            return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        array = np.asarray(chunk)
        if array.ndim != 1:
            raise ValueError(f"PCM must be mono and one-dimensional, got shape {array.shape}")
        if array.dtype == np.int16:
            return array.astype(np.float32) / 32768.0
        if not np.issubdtype(array.dtype, np.floating):
            raise TypeError(f"PCM array must have int16 or floating dtype, got {array.dtype}")
        result = array.astype(np.float32, copy=False)
        if not np.all(np.isfinite(result)):
            raise ValueError("PCM contains NaN or infinity")
        if len(result) and (float(result.min()) < -1.0 or float(result.max()) > 1.0):
            raise ValueError("floating PCM samples must be in [-1, 1]")
        return result

    def _noise(self, window: int) -> np.ndarray:
        while len(self._noises) <= window:
            self._noises.append(self._noise_rng.standard_normal((1, 80, 265), dtype=np.float32))
        return self._noises[window]

    def _cache_chunk_lips(self, chunk: np.ndarray) -> None:
        if len(self._pcm) % HOP25 or len(chunk) % HOP25:
            raise ValueError("lip_mode='chunk' requires push boundaries aligned to 640-sample video frames")
        frames = len(chunk) // HOP25
        features = self.avatar._audio_features(chunk, frames)
        local_rng = np.random.default_rng(self.seed)
        self.avatar._noise = lambda: local_rng.standard_normal((1, 80, 265), dtype=np.float32)
        local = self.avatar._motion_seq(features, self._emotion)[:frames]
        first = local[0]["exp"]
        start = len(self._pcm) // HOP25
        for offset, item in enumerate(local):
            self._lip_deltas[start + offset] = item["exp"] - first

    def _window_condition(self, condition: np.ndarray, start: int) -> np.ndarray:
        window = condition[start:start + self._a2m.seq_frames]
        if not len(window):
            raise RuntimeError(f"motion window {start} has no audio conditions")
        if len(window) < self._a2m.seq_frames:
            window = np.concatenate(
                (window, np.repeat(window[-1:], self._a2m.seq_frames - len(window), axis=0)), axis=0
            )
        return window[None]

    def _call_window(self, condition: np.ndarray, start: int, result: np.ndarray | None) -> np.ndarray:
        window_index = start // self._a2m.valid_clip_len
        self.avatar._noise = lambda: self._noise(window_index)
        return self._a2m(self._window_condition(condition, start), result)

    def _motion_result(self, condition: np.ndarray, target: int, stable: int, final: bool) -> np.ndarray:
        commit_limit = len(condition) if final else stable
        while commit_limit >= self._next_window + self._a2m.seq_frames:
            self._committed_result = self._call_window(condition, self._next_window, self._committed_result)
            self._next_window += self._a2m.valid_clip_len

        saved_kp = self._a2m.kp_cond.copy()
        saved_clip = self._a2m.clip_idx
        result = None if self._committed_result is None else self._committed_result.copy()
        start = self._next_window
        try:
            while result is None or result.shape[1] < target:
                result = self._call_window(condition, start, result)
                start += self._a2m.valid_clip_len
        finally:
            self._a2m.kp_cond = saved_kp
            self._a2m.clip_idx = saved_clip
        return result

    def _audio_features(self, encoder_stable: int) -> np.ndarray:
        total = math.ceil(len(self._pcm) / HOP25)
        if self._feature_cache is None:
            features = self.avatar._audio_features(self._pcm, total)
        else:
            replace_from = min(self._feature_stable, total)
            start = max(0, replace_from - AUDIO_RECOMPUTE_CONTEXT)
            local = self.avatar._audio_features(self._pcm[start * HOP25:], total - start)
            offset = replace_from - start
            features = np.concatenate((self._feature_cache[:replace_from], local[offset:]), axis=0)
        if len(features) != total:
            raise RuntimeError(f"audio encoder returned {len(features)} frames, expected {total}")
        self._feature_cache = features
        self._feature_stable = max(self._feature_stable, encoder_stable)
        return features

    def _produce(self, target: int, encoder_stable: int, final: bool) -> list[StreamFrame]:
        if target <= self._emitted:
            return []
        features = self._audio_features(encoder_stable)
        condition = self._condition(features, 0)
        result = self._motion_result(condition, target, target, final)
        motion = self._a2m.cvt_fmt(result[:, self._emitted:target])
        frames = self._render(motion, self._emitted)
        self._emitted = target
        self._rendered += len(frames)
        return frames

    def _render(self, motion: list[dict], first_index: int) -> list[StreamFrame]:
        avatar = self.avatar
        info = avatar.info
        renderer = avatar._render
        source_count = len(info["x_s_info_lst"])
        photo = info["is_image_flag"]
        all_gestures = gesture_offsets(self._gesture_spec, first_index + len(motion))
        prepared = []
        for offset, item in enumerate(motion):
            index = first_index + offset
            if self.lip_mode == "chunk" and index in self._lip_deltas:
                if self._continuous_d0_exp is None:
                    self._continuous_d0_exp = item["exp"].copy()
                item = dict(item)
                item["exp"] = self._continuous_d0_exp + self._lip_deltas.pop(index)
            source = _mirror_index(index, source_count)
            keypoints = self._motion_stitch(
                info["x_s_info_lst"][source], item, **all_gestures[index]
            )
            if self.output_fps == FPS or (index + 1) % 5:
                prepared.append((index, source, keypoints))

        output: list[StreamFrame] = []
        for offset in range(0, len(prepared), renderer.batch):
            batch = prepared[offset:offset + renderer.batch]
            indices = [item[0] for item in batch]
            sources = [item[1] for item in batch]
            keypoints = [item[2] for item in batch]
            appearances = (
                [info["f_s_lst"][0]] * len(sources)
                if photo
                else [info["f_s_lst"][source].astype(np.float32) for source in sources]
            )
            images = renderer(
                appearances,
                np.concatenate([item[0] for item in keypoints]).astype(np.float32),
                np.concatenate([item[1] for item in keypoints]).astype(np.float32),
            )
            for index, source, image in zip(indices, sources, images):
                crop = np.rint(np.transpose(image, (1, 2, 0)).clip(0, 1) * 255).astype(np.uint8)
                pasted = None
                if self._putback is not None:
                    pasted = self._putback(
                        info["img_rgb_lst"][source], crop.astype(np.float32), info["M_c2o_lst"][source]
                    )
                output.append(
                    StreamFrame(
                        index=index,
                        crop=crop if self.output in ("crop", "both") else None,
                        frame=pasted if self.output in ("pasteback", "both") else None,
                    )
                )
        return output
