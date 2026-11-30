"""Render independently playable sentences on one continuous audio and motion clock."""
from __future__ import annotations

import copy
import io
import importlib.util
import math
import os
import random
import subprocess
import sys
import tempfile
import time
import weakref
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soxr
from scipy.io import wavfile

from ._compositor import Compositor
from .avatar import FPS, SR, VIDEO_COMMENT, _emotion
from .gestures import _prosody_gestures, gesture_offsets
from .ops.condition_handler import _mirror_index
from .renderers import CoreMLRenderer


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
_DEFAULT_MASK = {1: 0x4, 2: 0x3}  # front center, or front left + front right


def _speaker_mask(wav):
    """Read dwChannelMask from WAVEFORMATEXTENSIBLE. scipy returns only rate and samples."""
    start = wav.tell()
    try:
        header = wav.read(12)
        order = "big" if header[:4] == b"RIFX" else "little"
        while len(chunk := wav.read(8)) == 8:
            size = int.from_bytes(chunk[4:], order)
            if chunk[:4] == b"fmt ":
                fmt = wav.read(min(size, 24))
                if int.from_bytes(fmt[:2], order) == 0xfffe:
                    if len(fmt) < 24:
                        raise ValueError("truncated extensible WAV format")
                    return int.from_bytes(fmt[20:24], order) or None
                return None
            wav.seek(size + size % 2, io.SEEK_CUR)
        raise ValueError("missing WAV format chunk")
    finally:
        wav.seek(start)


def _read_audio(segment):
    mask = None
    if isinstance(segment, (bytes, bytearray, memoryview)):
        header = bytes(memoryview(segment).cast("B")[:12])
        if header[:4] in (b"RIFF", b"RIFX", b"RF64") and header[8:] == b"WAVE":
            segment = io.BytesIO(segment)
    if isinstance(segment, (str, os.PathLike)) or callable(getattr(segment, "read", None)):
        source = nullcontext(segment) if hasattr(segment, "read") else open(segment, "rb")
        with source as wav:
            mask = _speaker_mask(wav)
            rate, pcm = wavfile.read(wav)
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
    if pcm.dtype.kind == "f" and not (np.isfinite(pcm).all() and pcm.min() >= -1 and pcm.max() <= 1):
        raise ValueError("floating PCM must be finite and normalized to [-1, 1]")
    pcm = np.ascontiguousarray(pcm.reshape(len(pcm), -1), dtype=pcm.dtype.newbyteorder("<"))
    mono = pcm.mean(axis=1, dtype=np.float64)
    if pcm.dtype.kind in "iu":
        scale = 2 ** (8 * pcm.itemsize - 1)
        if pcm.dtype.kind == "u":
            mono -= scale
        mono /= scale
    if mask is not None and mask.bit_count() != pcm.shape[1]:
        raise ValueError("WAV speaker mask does not match the channel count")
    return pcm, int(rate), mono.astype(np.float32), mask


def _model_audio(audio, rate):
    if rate == SR:
        return audio
    # Same HQ kernel and ceiling-length contract as librosa.load(..., sr=SR).
    samples = soxr.resample(audio, rate, SR, quality="HQ")
    length = math.ceil(len(audio) * (SR / rate))
    if len(samples) < length:
        samples = np.pad(samples, (0, length - len(samples)))
    return samples[:length]


class _SentenceMotion:
    """Checkpoint complete global 80-frame windows. Revisit only the unfinished suffix."""
    def __init__(self, avatar, emotion, seed):
        self.avatar = avatar
        avatar._ensure_motion()
        self.ch, self.driver = avatar._motion_driver(_emotion(emotion, avatar.kw["emo"]))
        self.rng = np.random.default_rng(seed)
        self.next_window = self.base = self.audio_start = self.frames = 0
        self.blend_next = False
        self.overlap = self.previous = None
        self.history = np.empty(0, np.float32)

    def advance(self, mono, rate, total, preview=None):
        audio = np.concatenate((self.history, mono))
        # Only windows touching an emitted frame (or its smoothing neighbour)
        # need future samples. Never checkpoint predicted audio as committed input.
        a2m = self.driver
        available = total
        model_input = audio
        if preview is not None:
            last = (total - 1 + a2m.smo_k_d // 2) // a2m.valid_clip_len * a2m.valid_clip_len
            horizon = last + a2m.seq_frames + _ENCODER_RIGHT
            # Keep feature extraction on whole model-window boundaries. Shifting
            # its input shape at each cut changes ONNX rounding even in the interior.
            horizon = math.ceil(horizon / a2m.seq_frames) * a2m.seq_frames
            limit = math.ceil((horizon - self.audio_start) * rate / FPS)
            model_input = np.concatenate((audio, preview[:max(0, limit - len(audio))]))
            available = self.audio_start + (len(model_input) * FPS + rate - 1) // rate
        y = _model_audio(model_input, rate)
        feat = self.avatar._audio_features(y, available - self.audio_start)
        cond = self.ch(feat, self.audio_start)
        start, base = self.next_window, self.base
        result = None if self.overlap is None else self.overlap.copy()
        # The model uses the same random draw when a provisional window gains context.
        state = (a2m.kp_cond.copy(), a2m.clip_idx, copy.deepcopy(self.rng.bit_generator.state))
        old_noise = self.avatar._noise
        self.avatar._noise = lambda: self.rng.standard_normal((1, a2m.seq_frames, 265), dtype=np.float32)
        try:
            while start < min(available, total + a2m.smo_k_d // 2):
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
        end = min(result.shape[1], available - base)
        result = a2m._smo(result[:, :end], max(0, self.frames - 1 - base), min(end, total - base + 1))
        new = result[:, self.frames - base:total - base].copy()
        # Correct the boundary discrepancy between the old prediction and the one
        # with new right context. Release the correction over the model's overlap.
        if self.previous is not None and new.shape[1]:
            length = min(new.shape[1], a2m.overlap_v2)
            u = np.arange(1, length + 1, dtype=np.float32) / a2m.overlap_v2
            fade = (0.5 + 0.5 * np.cos(np.pi * u))[None, :, None]
            # Match the previously emitted prediction at the same instant. When
            # both windows already had enough context, retain the natural change.
            anchor = (result[:, self.frames - 1 - base:self.frames - base]
                      if self.had_preview else new[:, :1])
            new[:, :length] += (self.previous - anchor) * fade
            if self.blend_next:
                new[:, :1] += 0.25 * (self.previous - new[:, :1])
        if new.shape[1]:
            self.had_preview = preview is not None
            self.blend_next = False
            self.previous = new[:, -1:].copy()
            if end > total - base:
                # Preserve a natural transition. Blend the two boundary frames only
                # when the predicted step is faster than this piece's usual motion.
                step = result[:, total-base:total-base+1] - self.previous
                self.blend_next = (new.shape[1] == 1 or
                                   np.mean(step**2) > np.mean(np.diff(new, axis=1)**2))
                if self.blend_next:
                    new[:, -1:] += 0.25 * step
        # Keep a frame-aligned native-rate suffix, including resampler history.
        period = FPS // math.gcd(FPS, rate)
        keep_from = max(0, self.next_window - _ENCODER_LEFT) // a2m.seq_frames * a2m.seq_frames
        keep_from -= keep_from % period
        self.history = audio[(keep_from - self.audio_start) * rate // FPS:].copy()
        self.audio_start, self.frames = keep_from, total
        return a2m.cvt_fmt(new), y[:math.ceil(len(audio) * SR / rate)]


def _ffmpeg(*args):
    return [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-y", *map(str, args)]


class SentenceStream:
    def __init__(self, avatar, out, emotion, head_motion, gestures, seed, timeout):
        required = ("av", "VideoToolbox") if sys.platform == "darwin" else ("av",)
        if any(importlib.util.find_spec(module) is None for module in required):
            raise ImportError("install ampixa-talkinghead[stream] to use experimental sentence streaming")
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("timeout must be positive and finite")
        self.timeout = timeout
        self.avatar = avatar
        self.out = None if out is None else Path(out)
        self.auto = gestures == "auto"
        self.gestures = [] if self.auto or gestures is None else list(gestures)
        self.gesture_rng = random.Random(seed)
        self.last_auto = {}
        self.closed = self.final_pushed = False
        self.samples = self.frames = self.pieces = 0
        self.audio_format = None
        self.writer = None
        self._abort_writer = None
        with avatar._render_lock:
            self.motion = _SentenceMotion(avatar, emotion, seed)
            avatar._ensure_renderer()
            render = getattr(avatar, "_render", None)
            native = getattr(render, "active", render)  # renderers.create() wraps the backend in a fallback chain
            self.decoder_worker = (isinstance(native, CoreMLRenderer) and native.decoder_units == "CPU_AND_NE"
                                   and avatar.info["is_image_flag"])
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

    def _render_crops(self, motion, controls):
        av, info = self.avatar, self.avatar.info
        render = av._render
        for i in range(0, len(motion), render.batch):
            source = [_mirror_index(self.frames + j, len(info["f_s_lst"]))
                      for j in range(i, min(i + render.batch, len(motion)))]
            pairs = [self.stitch(info["x_s_info_lst"][k], motion[i + j], **controls[i + j])
                     for j, k in enumerate(source)]
            appearance = [info["f_s_lst"][k].astype(np.float32, copy=False) for k in source]
            keys = [np.concatenate(x).astype(np.float32) for x in zip(*pairs)]
            if self.decoder_worker:
                # Core ML's Python bridge holds the GIL during prediction. Run the
                # NE decoder with the compositor while the parent warps the next batch.
                features = render.warp_batch(appearance, *keys)
                self.writer.decode_batch(features, source)
                continue
            images = render(appearance, *keys)
            for k, image in zip(source, images):
                src = None if info["is_image_flag"] else (info["img_rgb_lst"][k], info["M_c2o_lst"][k])
                self.writer.composite(k, image, src)

    def _segment_settings(self, path, pcm, frames):
        h, w = self.avatar.info["img_rgb_lst"][0].shape[:2]
        _, rate, channels, mask = self.audio_format
        layout = hex(mask) if mask is not None else f"{channels}c"
        spool = str(self.dir / "video.h264") if self.out is not None and frames else None
        return (w, h), (str(path), pcm, rate, layout, self.audio_codec, spool, FPS, VIDEO_COMMENT)

    def _audio_input(self, path):
        fmt, rate, channels, mask = self.audio_format
        layout = ["-ac", channels] if mask == _DEFAULT_MASK.get(channels) else ["-ch_layout", hex(mask)]
        return ["-f", fmt, "-ar", rate, *layout, "-i", path]

    @contextmanager
    def _push_lock(self):
        lock = self.avatar._render_lock
        if not lock.acquire(timeout=self.timeout or 30.0):
            raise TimeoutError("timed out waiting for the avatar render lock")
        try:
            yield
        finally:
            lock.release()

    def push(self, segment, *, next_segment=None, final=False):
        """Render one sentence. Optional already-available next audio supplies motion context only."""
        started = time.perf_counter()
        entered = time.monotonic()
        with self._push_lock():
            if self.closed:
                raise RuntimeError("the sentence stream is closed")
            if self.final_pushed:
                raise RuntimeError("the final sentence has already been pushed")
            if final and next_segment is not None:
                raise ValueError("the final sentence cannot have a next segment")
            pcm, rate, mono, mask = _read_audio(segment)
            if mask is None:
                mask = self.audio_format[3] if self.audio_format is not None else _DEFAULT_MASK.get(pcm.shape[1])
            fmt = (_RAW[pcm.dtype.name], rate, pcm.shape[1], mask)
            if self.audio_format is not None and fmt != self.audio_format:
                raise ValueError(f"PCM format changed from {self.audio_format} to {fmt}")
            preview = None
            if next_segment is not None:
                # Peeking must not consume a seekable file that the caller pushes next.
                pos = next_segment.tell() if callable(getattr(next_segment, "read", None)) else None
                try:
                    future, future_rate, preview, future_mask = _read_audio(next_segment)
                finally:
                    if pos is not None:
                        next_segment.seek(pos)
                if (future_rate != rate or future.shape[1] != pcm.shape[1] or future.dtype != pcm.dtype
                        or (future_mask is not None and future_mask != mask)):
                    raise ValueError("preview PCM format differs from the current segment")
            try:
                self.audio_format = fmt
                if pcm.dtype.name in ("int16", "uint8"):
                    # FFmpeg's ALAC encoder silently remixes some multichannel layouts.
                    # Signed 16-bit PCM also represents every unsigned 8-bit sample exactly.
                    self.audio_codec = "alac" if mask in _DEFAULT_MASK.values() else "pcm_s16le"
                else:
                    self.audio_codec = "pcm_" + fmt[0]
                total_samples = self.samples + len(pcm)
                total = (total_samples * FPS + rate - 1) // rate
                if final:
                    self.stitch.stream_end = total
                    self.final_pushed = True
                n = total - self.frames
                path = self.dir / f"{self.pieces}.mp4"
                if self.writer is None:
                    idle = getattr(self.avatar, "_idle_sentence_worker", None)
                    if idle is None:
                        info = self.avatar.info
                        sources = [(info["img_rgb_lst"][0], info["M_c2o_lst"][0])] if info["is_image_flag"] else []
                        decoder = None
                        if self.decoder_worker:
                            render = self.avatar._render
                            decoder = (render.decoder.proxy.get_compiled_model_path(), render.decoder_units)
                        self.writer = Compositor(None, (sources, decoder), sentences=True)
                    else:
                        self.writer, idle_finalizer = idle
                        self.avatar._idle_sentence_worker = None
                        idle_finalizer.detach()
                    self._abort_writer = weakref.finalize(self, self.writer.abort)
                deadline = entered + (self.timeout or max(30.0, 5.0 * len(pcm) / rate))
                self.writer.start_segment(self._segment_settings(path, pcm, n), deadline)
                motion, y = self.motion.advance(mono, rate, total, preview)
                controls = self._controls(y[-math.ceil(len(mono) * SR / rate):], n, rate)
                if n:
                    self._render_crops(motion, controls)
                else:
                    self.writer.hold_frame()
                first = self.writer.finish_segment() - started
                piece = SentencePiece(path.read_bytes(), self.frames, n, len(pcm) / rate, first)
                if self.out is not None:
                    with (self.dir / "audio.pcm").open("ab") as track:
                        pcm.tofile(track)
                path.unlink()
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
                self.writer.deadline = time.monotonic() + (self.timeout or 30.0)
                cache_worker = getattr(self.avatar, "_idle_sentence_worker", None) is None
                if cache_worker:
                    # Keep at most one warm process per avatar. Reset H.264 rate
                    # control and held frames so a new reply is deterministic.
                    self.writer.reset()
                else:
                    self.writer.close()
                if self.out is not None:
                    self._join()
                if cache_worker:
                    finalizer = weakref.finalize(self.avatar, self.writer.abort)
                    self.avatar._idle_sentence_worker = (self.writer, finalizer)
                self._abort_writer.detach()
                self.writer = None
                return self.out
            finally:
                self.close()

    def _join(self):
        self.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.out.parent, suffix=".mp4", delete=False) as f:
            dest = Path(f.name)
        try:
            cmd = _ffmpeg("-f", "h264", "-r", FPS, "-i", self.dir / "video.h264",
                          *self._audio_input(self.dir / "audio.pcm"), "-map", "0:v", "-map", "1:a",
                          "-c:v", "copy", "-c:a", self.audio_codec, "-metadata", f"comment={VIDEO_COMMENT}",
                          "-movflags", "+faststart", dest)
            res = subprocess.run(cmd, capture_output=True, timeout=self.timeout or max(30.0, self.samples / self.audio_format[1]))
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
                try:
                    if self._abort_writer is not None:
                        self._abort_writer()
                finally:
                    self.writer = None
                    self.tmp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None and not self.closed:
            self.end()
        else:
            self.close()
