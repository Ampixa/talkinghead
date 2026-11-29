"""Paste rendered 512 px face crops back into the photo and encode the video, in a child process.

Why a child process and not a thread: Core ML predict holds the GIL, so a writer thread cannot overlap it (measured on
M3 Pro: thread overlap gave no gain, the child process made the render loop real time). Started with
`python -m ampixa_talkinghead._compositor` rather than multiprocessing "spawn", which would re-import the caller's
__main__ (an unguarded user script would run again). This module imports only numpy / cv2 / imageio, not torch.

Protocol on stdin (pickle stream): [(img_rgb, M_c2o)] for a photo (sent once) or [] for a video, then per output
frame (source_index, chw, source) with chw = (3, 512, 512) float16 in [0, 1] and source = (img_rgb, M_c2o) for a
video frame (sent with each job so a long video is never held twice) or None for the photo; then None.
"""
import os
import pickle
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import imageio
import numpy as np

from .ops.get_mask import get_mask


BLEND_THREADS = max(1, min(6, os.cpu_count() or 1))


def _thread_pool():
    """BLEND_THREADS workers for the paste-back blend, or False where threads are unavailable (Pyodide)."""
    if sys.platform == "emscripten":
        return False
    return ThreadPoolExecutor(max_workers=BLEND_THREADS, thread_name_prefix="putback")


def blend(mask, warped, base):
    """mask * warped + (1 - mask) * base in float32, clipped, truncated to uint8 (same arithmetic as the C blend)."""
    m = mask[..., None]
    return np.clip(m * warped + (1.0 - m) * base, 0, 255).astype(np.uint8)


class PutBack:
    """Paste-back restricted to the face's bounding box, with OpenCV's fixed-point sampling map cached per affine.
    Equivalent to warpAffine of the whole crop + full-frame blend (warpAffine computes these same fixed-point maps)."""

    def __init__(self):
        self.mask = np.ascontiguousarray(get_mask(512, 512, 0.9, 0.9)[:, :, 0])
        self.key = None
        self.pool = None  # created on first paste-back (the browser build only uses _prepare)

    def _prepare(self, h, w, M):
        mask = cv2.warpAffine(self.mask, M, dsize=(w, h), flags=cv2.INTER_LINEAR).clip(0, 1)
        yy, xx = np.nonzero(mask)
        if not len(xx):
            self.roi = None
            return
        x0, x1, y0, y1 = int(xx.min()), int(xx.max()) + 1, int(yy.min()), int(yy.max()) + 1
        self.roi = (x0, x1, y0, y1)
        self.mask_roi = np.ascontiguousarray(mask[y0:y1, x0:x1])
        inv = cv2.invertAffineTransform(M.astype(np.float64))
        xs = np.arange(x0, x1, dtype=np.float64)[None, :]
        ys = np.arange(y0, y1, dtype=np.float64)[:, None]
        fx = (np.rint(inv[0, 0] * xs * 1024).astype(np.int64) + np.rint((inv[0, 1] * ys + inv[0, 2]) * 1024).astype(np.int64) + 16) >> 5
        fy = (np.rint(inv[1, 0] * xs * 1024).astype(np.int64) + np.rint((inv[1, 1] * ys + inv[1, 2]) * 1024).astype(np.int64) + 16) >> 5
        self.map1 = np.stack([fx >> 5, fy >> 5], axis=-1).clip(-32768, 32767).astype(np.int16)
        self.map2 = (((fy & 31) << 5) | (fx & 31)).astype(np.uint16)

    def __call__(self, frame_rgb, render, M_c2o):
        h, w = frame_rgb.shape[:2]
        M = M_c2o[:2, :]
        key = (h, w, M.tobytes())
        if key != self.key:
            self._prepare(h, w, M)
            self.key = key
        out = frame_rgb.copy()
        if self.roi is None:
            return out
        x0, x1, y0, y1 = self.roi
        warped = cv2.remap(render, self.map1, self.map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        self._blend_into(out[y0:y1, x0:x1], warped, frame_rgb[y0:y1, x0:x1])
        return out

    def to_hwc(self, chw):
        """(3, 512, 512) float16 in [0, 1] -> (512, 512, 3) float32 in [0, 255]; the same values as
        np.transpose(chw.astype(np.float32), (1, 2, 0)).clip(0, 1) * 255, in row bands on the thread pool."""
        if self.pool is None:
            self.pool = _thread_pool()
        if not self.pool:
            return np.transpose(chw.astype(np.float32), (1, 2, 0)).clip(0, 1) * 255
        out = np.empty(chw.shape[1:] + chw.shape[:1], np.float32)

        def band(rows):
            x = out[rows]
            x[:] = np.transpose(chw[:, rows], (1, 2, 0))
            np.clip(x, 0, 1, out=x)
            x *= 255

        self._bands(band, len(out))
        return out

    def _bands(self, fn, n):
        edges = np.linspace(0, n, BLEND_THREADS + 1).astype(int)
        list(self.pool.map(fn, [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]))

    def _blend_into(self, dst, warped, base):
        """blend() written into dst, split into row bands on a thread pool (numpy releases the GIL). Bit-identical to
        blend(): the same float32 operations in the same order. One thread took ~52 ms for a 764 px face on a Ryzen 5
        5600H, which kept the TensorRT render loop at ~80 ms/frame; 6 threads take ~10 ms (render loop 44 ms/frame there; 40 with to_hwc threaded too)."""
        if self.pool is None:
            self.pool = _thread_pool()
        if not self.pool:
            dst[:] = blend(self.mask_roi, warped, base)
            return
        m = self.mask_roi[..., None]

        def band(rows):
            a = warped[rows] * m[rows]
            b = base[rows].astype(np.float32)
            b *= 1.0 - m[rows]
            a += b
            np.clip(a, 0, 255, out=a)
            dst[rows] = a  # float32 -> uint8 assignment truncates, as astype(np.uint8) does

        self._bands(band, len(dst))


def video_writer(path):
    if sys.platform == "darwin":  # hardware encoder: keeps the CPU free for Core ML (libx264 competed with it on M3 Pro)
        codec, params = "h264_videotoolbox", ["-b:v", "10M"]
    else:
        codec, params = "libx264", ["-crf", "18"]
    return imageio.get_writer(path, fps=25, format="mp4", codec=codec, quality=None, ffmpeg_params=params,
                              pixelformat="yuv420p", macro_block_size=2)


def main(path):
    stream = sys.stdin.buffer
    sources = pickle.load(stream)
    pb, writer = PutBack(), video_writer(path)
    try:
        while (job := pickle.load(stream)) is not None:
            fi, chw, src = job
            img = pb.to_hwc(chw)
            frame_rgb, M = src if src is not None else sources[fi]
            writer.append_data(pb(frame_rgb, img, M))
    finally:
        writer.close()


class Compositor:
    """Parent side. composite() queues a frame; a feeder thread pickles it into the child's stdin (the same mechanics
    as multiprocessing.Queue, without re-importing __main__). Child failures surface on the next call / close()."""

    def __init__(self, path, sources, depth=4, *, sentences=False):
        module = "ampixa_talkinghead._sentence_writer" if sentences else "ampixa_talkinghead._compositor"
        args = [] if sentences else [str(path)]
        self.proc = subprocess.Popen([sys.executable, "-m", module, *args], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE if sentences else None)
        self.deadline = None
        self.replies = None
        if sentences:
            self.replies = queue.Queue()
            self.reader = threading.Thread(target=self._read_replies, daemon=True)
            self.reader.start()
        self.jobs = queue.Queue(maxsize=depth)
        self.error = None
        self.thread = threading.Thread(target=self._feed, args=(sources,), daemon=True)
        self.thread.start()

    def _feed(self, sources):
        try:
            with self.proc.stdin as pipe:
                pickle.dump(sources, pipe, protocol=pickle.HIGHEST_PROTOCOL)
                while True:
                    job = self.jobs.get()
                    pickle.dump(job, pipe, protocol=pickle.HIGHEST_PROTOCOL)
                    if job in ("finish", "reset"):
                        pipe.flush()  # parent is waiting for the MP4 acknowledgement
                    if job is None:
                        break
        except Exception as exc:
            # Closing stdin also wakes a child waiting for a partially serialized job.
            self.error = exc

    def _read_replies(self):
        try:
            for line in self.proc.stdout:
                self.replies.put(line)
        finally:
            self.replies.put(None)

    def _remaining(self):
        if self.deadline is None:
            return None
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("sentence compositor exceeded the push deadline")
        return remaining

    def _check(self):
        if self.error is not None or self.proc.poll() is not None:
            raise RuntimeError(f"compositor process failed (exit code {self.proc.returncode}, {self.error!r}); "
                               "its traceback is on stderr above")

    def _put(self, item):
        while True:  # never block forever on a dead child: re-check it every second while the queue is full
            self._check()
            try:
                self.jobs.put(item, timeout=min(1.0, self._remaining() or 1.0))
                return
            except queue.Full:
                continue

    def composite(self, source_index, chw, source=None):
        self._put((source_index, chw.astype(np.float16), source))  # half the bytes of fp32, < 0.25 LSB after x255

    def decode_batch(self, features, source):
        self._put((features, source))

    def start_segment(self, settings, deadline):
        self.deadline = deadline
        self._put(settings)

    def hold_frame(self):
        self._put("hold")

    def _reply(self):
        try:
            reply = self.replies.get(timeout=self._remaining())
        except queue.Empty as exc:
            raise TimeoutError("sentence compositor timed out finishing the MP4") from exc
        if not reply:
            raise RuntimeError(f"sentence compositor exited before completing MP4 (exit {self.proc.poll()})") from self.error
        return reply

    def finish_segment(self):
        self._put("finish")
        return float(self._reply())

    def reset(self):
        self._put("reset")
        if self._reply() != b"ready\n":
            raise RuntimeError("sentence compositor did not reset the encoder")

    def abort(self):
        # The sentence encoder lives inside this process. Killing it also wakes
        # a feeder blocked writing pixels and a reader waiting for an acknowledgement.
        self.proc.kill()
        self.proc.wait(timeout=5)
        try:
            self.jobs.put_nowait(None)
        except queue.Full:
            # The feeder already has work that will encounter the closed pipe.
            pass
        self.thread.join(timeout=5)
        if self.replies is not None:
            self.reader.join(timeout=5)
            self.proc.stdout.close()
        if self.thread.is_alive():
            raise RuntimeError("compositor feeder failed to stop after process exit")

    def close(self):
        self._put(None)
        timeout = self._remaining()
        self.thread.join(timeout=timeout)
        if self.thread.is_alive():
            raise TimeoutError("compositor feeder timed out during close")
        status = self.proc.wait(timeout=self._remaining())
        if self.proc.stdout is not None:
            self.reader.join(timeout=self._remaining())
            self.proc.stdout.close()
        if status != 0 or self.error is not None:
            raise RuntimeError(f"compositor process failed (exit code {self.proc.returncode}, {self.error!r})")

    def abort(self):
        """Release the writer and its feeder when the producer cannot finish the clip."""
        self.proc.kill()
        self.proc.wait()
        while True:
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                break
        self.jobs.put_nowait(None)  # wake a feeder waiting on an empty queue
        self.thread.join()
        self.proc.stdin.close()


if __name__ == "__main__":
    main(sys.argv[1])
