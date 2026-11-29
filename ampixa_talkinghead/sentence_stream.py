"""Render independently playable sentences on one continuous audio and motion clock."""
from __future__ import annotations

import copy
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import librosa
import numpy as np
from scipy.io import wavfile

from ._compositor import PutBack
from .avatar import FPS, SR, _emotion
from .gestures import _prosody_gestures, gesture_offsets
from .ops.condition_handler import _mirror_index


@dataclass(frozen=True)
class SentencePiece:
    mp4: bytes
    first_frame: int
    frame_count: int
    duration_s: float
    first_frame_s: float


# Four local attention layers plus the positional convolution, in 50 Hz features:
# 4*20+15 left, 4*4+15 right. Allow for the convolutional front end and resampler.
_ENCODER_LEFT = 52
_ENCODER_RIGHT = 19
_RAW = {"int16": "s16le", "int32": "s32le", "float32": "f32le", "float64": "f64le", "uint8": "u8"}


def _read_audio(segment):
    if isinstance(segment, (str, os.PathLike)):
        rate, pcm = wavfile.read(segment)
    elif isinstance(segment, tuple):
        pcm, rate = segment
    else:
        pcm, rate = segment, SR
    if not isinstance(rate, (int, np.integer)) or isinstance(rate, bool) or rate <= 0:
        raise ValueError("sample rate must be a positive integer")
    if isinstance(pcm, (bytes, bytearray, memoryview)):
        pcm = np.frombuffer(pcm, dtype="<i2")
    pcm = np.asarray(pcm)
    if pcm.ndim not in (1, 2) or not pcm.size:
        raise ValueError("a segment must contain samples in (samples,) or (samples, channels) order")
    if pcm.dtype.name not in _RAW:
        raise TypeError(f"unsupported PCM dtype {pcm.dtype}")
    if pcm.dtype.kind == "f" and not np.isfinite(pcm).all():
        raise ValueError("PCM contains non-finite samples")
    pcm = np.ascontiguousarray(pcm.reshape(len(pcm), -1), dtype=pcm.dtype.newbyteorder("<"))
    mono = pcm.mean(axis=1, dtype=np.float64)
    if pcm.dtype.kind in "iu":
        scale = 2 ** (8 * pcm.itemsize - 1)
        if pcm.dtype.kind == "u":
            mono -= scale
        mono /= scale
    return pcm, int(rate), mono.astype(np.float32)


class _SentenceMotion:
    """Checkpoint complete global 80-frame windows. Revisit only the unfinished suffix."""
    def __init__(self, avatar, emotion, seed):
        self.avatar = avatar
        avatar._ensure_motion()
        self.ch, self.driver = avatar._motion_driver(_emotion(emotion, avatar.kw["emo"]))
        self.rng = np.random.default_rng(seed)
        self.next_window = self.base = self.audio_start = self.frames = 0
        self.overlap = self.previous = None
        self.history = np.empty(0, np.float32)

    def advance(self, mono, rate, total):
        audio = np.concatenate((self.history, mono))
        y = audio if rate == SR else librosa.resample(audio, orig_sr=rate, target_sr=SR)
        feat = self.avatar._audio_features(y, total - self.audio_start)
        cond = self.ch(feat, self.audio_start)
        a2m = self.driver
        start, base = self.next_window, self.base
        result = None if self.overlap is None else self.overlap.copy()
        # The model uses the same random draw when a provisional window gains context.
        state = (a2m.kp_cond.copy(), a2m.clip_idx, copy.deepcopy(self.rng.bit_generator.state))
        old_noise = self.avatar._noise
        self.avatar._noise = lambda: self.rng.standard_normal((1, a2m.seq_frames, 265), dtype=np.float32)
        try:
            while start < total:
                idx = start - self.audio_start
                window = cond[idx:idx + a2m.seq_frames]
                window = np.pad(window, ((0, a2m.seq_frames - len(window)), (0, 0)), mode="edge")
                result = a2m(window[None], result)
                stable = start + a2m.seq_frames + _ENCODER_RIGHT <= total
                start += a2m.valid_clip_len
                if stable:
                    self.next_window = start
                    self.base = max(0, start - a2m.smo_k_d)
                    self.overlap = result[:, self.base - base:].copy()
                    state = (a2m.kp_cond.copy(), a2m.clip_idx, copy.deepcopy(self.rng.bit_generator.state))
        finally:
            self.avatar._noise = old_noise
            a2m.kp_cond, a2m.clip_idx, self.rng.bit_generator.state = state
        result = a2m._smo(result[:, :total - base], 0, total - base)
        new = result[:, self.frames - base:].copy()
        # Correct the boundary discrepancy between the old prediction and the one
        # with new right context. Release the correction over the model's overlap.
        if self.previous is not None and new.shape[1]:
            length = min(new.shape[1], a2m.overlap_v2)
            u = np.arange(1, length + 1, dtype=np.float32) / a2m.overlap_v2
            fade = (0.5 + 0.5 * np.cos(np.pi * u))[None, :, None]
            new[:, :length] += (self.previous - new[:, :1]) * fade
        if new.shape[1]:
            self.previous = new[:, -1:].copy()
        # Keep a frame-aligned native-rate suffix, including resampler history.
        period = FPS // math.gcd(FPS, rate)
        keep_from = max(0, self.next_window - _ENCODER_LEFT) // period * period
        self.history = audio[(keep_from - self.audio_start) * rate // FPS:].copy()
        self.audio_start, self.frames = keep_from, total
        return a2m.cvt_fmt(new), y


def _ffmpeg(*args):
    return [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-y", *map(str, args)]


class SentenceStream:
    def __init__(self, avatar, out, emotion, head_motion, gestures, seed):
        self.avatar = avatar
        self.out = None if out is None else Path(out)
        self.auto = gestures == "auto"
        self.gestures = [] if self.auto or gestures is None else list(gestures)
        self.gesture_rng = random.Random(seed)
        self.last_auto = {}
        self.closed = False
        self.samples = self.frames = self.pieces = 0
        self.audio_format = None
        self.last_image = None
        self.putback = PutBack()
        with avatar._render_lock:
            self.motion = _SentenceMotion(avatar, emotion, seed)
            avatar._ensure_renderer()
            gain = float(avatar.info["is_image_flag"]) if head_motion is None else float(head_motion)
            self.stitch = avatar._motion_stitch(gain, random.Random(seed))
        self.tmp = tempfile.TemporaryDirectory(prefix="speak-stream-")
        self.dir = Path(self.tmp.name)

    def _controls(self, y, n, rate):
        if self.auto:
            duration = self.samples / rate
            for g in _prosody_gestures(y, 1.0, self.gesture_rng):
                g["t"] += duration
                kind = "nod" if g["type"] == "nod" else "phrase"
                spacing = 1.2 if kind == "nod" else 2.5
                if g["t"] >= self.last_auto.get(kind, -math.inf) + spacing:
                    self.last_auto[kind] = g["t"]
                    self.gestures.append(g)
            self.gestures = [g for g in self.gestures if g["t"] + g["dur"] >= duration - 1 / FPS]
        return gesture_offsets(self.gestures, n, first_frame=self.frames)

    def _images(self, motion, controls):
        av, info = self.avatar, self.avatar.info
        render = av._render
        for i in range(0, len(motion), render.batch):
            source = [_mirror_index(self.frames + j, len(info["f_s_lst"]))
                      for j in range(i, min(i + render.batch, len(motion)))]
            pairs = [self.stitch(info["x_s_info_lst"][k], motion[i + j], **controls[i + j])
                     for j, k in enumerate(source)]
            appearance = [info["f_s_lst"][k].astype(np.float32, copy=False) for k in source]
            images = render(appearance, *(np.concatenate(x).astype(np.float32) for x in zip(*pairs)))
            for k, image in zip(source, images):
                crop = self.putback.to_hwc(image.astype(np.float16, copy=False))
                yield self.putback(info["img_rgb_lst"][k], crop, info["M_c2o_lst"][k])

    def _encode(self, images, audio_args, path, started):
        h, w = self.avatar.info["img_rgb_lst"][0].shape[:2]
        codec = ["h264_videotoolbox", "-b:v", "10M"] if sys.platform == "darwin" else ["libx264", "-crf", "18"]
        command = _ffmpeg("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", FPS,
                          "-i", "pipe:0", *audio_args, "-c:v", *codec, "-pix_fmt", "yuv420p",
                          "-c:a", self.audio_codec, "-movflags", "+faststart", path)
        with tempfile.TemporaryFile() as log, subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log) as proc:
            first = None
            try:
                for frame in images:
                    if first is None:
                        first = time.perf_counter() - started
                    proc.stdin.write(memoryview(frame))
                    self.last_image = frame
                proc.stdin.close()
            except BrokenPipeError:
                proc.wait()
                log.seek(0)
                raise RuntimeError(f"segment encoder closed its pipe: {log.read().decode(errors='replace')}")
            except BaseException:
                proc.kill()
                raise
            if proc.wait():
                log.seek(0)
                raise RuntimeError(f"segment encoder failed: {log.read().decode(errors='replace')}")
        return first

    def push(self, segment):
        """Render one WAV path, PCM array/bytes, or (PCM, sample_rate) pair."""
        started = time.perf_counter()
        with self.avatar._render_lock:
            if self.closed:
                raise RuntimeError("the sentence stream is closed")
            pcm, rate, mono = _read_audio(segment)
            fmt = (_RAW[pcm.dtype.name], rate, pcm.shape[1])
            if self.audio_format is not None and fmt != self.audio_format:
                raise ValueError(f"PCM format changed from {self.audio_format} to {fmt}")
            try:
                self.audio_format = fmt
                self.audio_codec = "alac" if pcm.dtype.name in ("int16", "uint8") else "pcm_" + fmt[0]
                total_samples = self.samples + len(pcm)
                total = (total_samples * FPS + rate - 1) // rate
                n = total - self.frames
                motion, y = self.motion.advance(mono, rate, total)
                controls = self._controls(y[-math.ceil(len(mono) * SR / rate):], n, rate)
                raw = self.dir / "segment.pcm"
                pcm.tofile(raw)
                args = ["-f", fmt[0], "-ar", rate, "-ac", fmt[2], "-i", raw]
                path = self.dir / f"{self.pieces}.mp4"
                first = self._encode(self._images(motion, controls) if n else (self.last_image,), args, path, started)
                piece = SentencePiece(path.read_bytes(), self.frames, n, len(pcm) / rate, first)
                if self.out is not None:
                    with (self.dir / "audio.pcm").open("ab") as track:
                        pcm.tofile(track)
                    if n:
                        with (self.dir / "video.txt").open("a") as files:
                            files.write(f"file '{path.name}'\nduration {n / FPS:.8f}\n")
                if self.out is None or not n:
                    path.unlink()
                raw.unlink()
                self.samples, self.frames = total_samples, total
                self.pieces += 1
                return piece
            except BaseException:
                self.close()
                raise

    def end(self):
        """Finalize out atomically, then release the stream. Return its path or None."""
        with self.avatar._render_lock:
            if self.closed:
                raise RuntimeError("the sentence stream is closed")
            try:
                if not self.samples:
                    raise ValueError("cannot end an empty sentence stream")
                if self.out is not None:
                    self._join()
                return self.out
            finally:
                self.close()

    def _join(self):
        self.out.parent.mkdir(parents=True, exist_ok=True)
        fmt, rate, channels = self.audio_format
        with tempfile.NamedTemporaryFile(dir=self.out.parent, suffix=".mp4", delete=False) as f:
            dest = Path(f.name)
        try:
            cmd = _ffmpeg("-f", "concat", "-safe", 1, "-i", self.dir / "video.txt", "-f", fmt, "-ar", rate,
                          "-ac", channels, "-i", self.dir / "audio.pcm", "-map", "0:v", "-map", "1:a",
                          "-c:v", "copy", "-c:a", self.audio_codec, "-movflags", "+faststart", dest)
            res = subprocess.run(cmd, capture_output=True)
            if res.returncode:
                raise RuntimeError(f"joining sentences failed: {res.stderr.decode(errors='replace')}")
            os.replace(dest, self.out)
        finally:
            dest.unlink(missing_ok=True)

    def close(self):
        """Discard unfinished output and release temporary files."""
        with self.avatar._render_lock:
            if not self.closed:
                self.closed = True
                if self.putback.pool:
                    self.putback.pool.shutdown()
                self.tmp.cleanup()
                self.last_image = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None and not self.closed:
            self.end()
        else:
            self.close()
