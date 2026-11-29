"""ONNX Runtime implementations of the small inference networks.

The renderer remains separate: Apple silicon uses the existing Core ML renderer.
These sessions deliberately use the CPU execution provider. On an M4 Pro it was
faster than CoreMLExecutionProvider for motion extraction, HuBERT, LMDM and
stitching, tied for appearance extraction, and avoided Core ML compilation time.
"""
import logging
import platform
import subprocess
import threading

import numpy as np
import onnxruntime as ort

from . import weights

log = logging.getLogger(__name__)

HOP25 = 640
T_MAX = 999
_PROVIDERS = ("CPUExecutionProvider",)
_GLOBAL_POOL_LOCK = threading.Lock()
_GLOBAL_POOL_READY = False
_GLOBAL_POOL_SHARED = False  # True once the shared ORT pool exists; older onnxruntime has no global-pool API


def _performance_cores():
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        result = subprocess.run(
            ["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True, check=False
        )
        if result.returncode == 0:
            try:
                performance_cores = int(result.stdout.strip())
            except ValueError:
                log.warning("cannot parse performance-core count from sysctl output %r", result.stdout.strip())
            else:
                if performance_cores > 0:
                    return performance_cores
        else:
            log.warning("cannot query performance-core count with sysctl: %s", result.stderr.strip())
    return 0


def _ensure_global_pool():
    """Share one ORT pool across sessions instead of creating a competing pool per logical stage."""
    global _GLOBAL_POOL_READY
    with _GLOBAL_POOL_LOCK:
        global _GLOBAL_POOL_SHARED
        if _GLOBAL_POOL_READY:
            return
        if not hasattr(ort, "set_global_thread_pool_sizes"):  # e.g. an older onnxruntime already in the user's env
            log.warning("onnxruntime %s has no global thread pool API; using per-session threads (slower). "
                        "pip install --upgrade onnxruntime for full speed.", getattr(ort, "__version__", "?"))
            _GLOBAL_POOL_READY = True
            return
        # Limiting Apple silicon to its performance cores is 20-30% faster than spilling onto efficiency cores.
        try:
            ort.set_global_thread_pool_sizes(_performance_cores(), 1)
        except Exception as exc:
            # The native ORT Fail type does not inherit RuntimeError on every wheel.
            if "Global thread pools have already been created" not in str(exc):
                raise RuntimeError(f"cannot configure ONNX Runtime global thread pools: {exc}") from exc
            log.info("using the ONNX Runtime global thread pool configured by the host application")
        _GLOBAL_POOL_SHARED = True
        _GLOBAL_POOL_READY = True


def _session_options():
    options = ort.SessionOptions()
    if _GLOBAL_POOL_SHARED or hasattr(options, "use_per_session_threads"):
        options.use_per_session_threads = not _GLOBAL_POOL_SHARED
    return options


class Networks:
    """Lazy, validated ONNX Runtime sessions for the desktop pipeline."""

    def __init__(self):
        _ensure_global_pool()
        available = set(ort.get_available_providers())
        missing = set(_PROVIDERS) - available
        if missing:
            raise RuntimeError(f"ONNX Runtime is missing required execution providers: {sorted(missing)}")
        self._sessions = {}

    def _session(self, name):
        session = self._sessions.get(name)
        if session is None:
            path = weights.path(f"web/{name}.onnx")
            try:
                session = ort.InferenceSession(str(path), sess_options=_session_options(), providers=list(_PROVIDERS))
            except (OSError, ValueError, RuntimeError) as exc:
                raise RuntimeError(f"cannot load ONNX network {name!r} from {path}: {exc}") from exc
            actual = tuple(session.get_providers())
            if not actual or actual[0] != _PROVIDERS[0]:
                raise RuntimeError(f"ONNX network {name!r} selected unexpected providers {actual}")
            self._sessions[name] = session
        return session

    def _run(self, name, feeds):
        contiguous = {key: np.ascontiguousarray(value) for key, value in feeds.items()}
        try:
            session = self._session(name)
            names = [output.name for output in session.get_outputs()]
            values = session.run(names, contiguous)
        except (ValueError, RuntimeError) as exc:
            shapes = {key: tuple(value.shape) for key, value in contiguous.items()}
            raise RuntimeError(f"ONNX network {name!r} failed for input shapes {shapes}: {exc}") from exc
        return dict(zip(names, values))

    def release(self, *names):
        """Release setup-only sessions after face registration."""
        for name in names:
            self._sessions.pop(name, None)

    def extract_source(self, img256):
        image = np.ascontiguousarray(img256, dtype=np.float32)
        motion = self._run("motion_extractor", {"img256": image})
        expected = ("pitch", "yaw", "roll", "t", "exp", "scale", "kp")
        missing = set(expected) - set(motion)
        if missing:
            raise RuntimeError(f"motion extractor omitted outputs {sorted(missing)}")
        appearance = self._run("appearance", {"img256": image})
        if "f_s" not in appearance:
            raise RuntimeError("appearance extractor omitted output 'f_s'")
        return {key: np.asarray(motion[key], dtype=np.float32) for key in expected}, np.asarray(
            appearance["f_s"], dtype=np.float32
        )

    def audio_features(self, wav, frames):
        y = np.pad(wav, (0, max(0, frames * HOP25 + 400 - len(wav)))).astype(np.float32, copy=False)
        body = self._run("hubert_body", {"wav": y[None]})
        if "h50" not in body:
            raise RuntimeError("HuBERT body omitted output 'h50'")
        h = np.asarray(body["h50"], dtype=np.float32)
        t50 = 2 * frames
        if h.shape[1] < t50:
            if h.shape[1] == 0:
                raise RuntimeError("HuBERT body returned an empty time dimension")
            h = np.concatenate([h, np.repeat(h[:, -1:], t50 - h.shape[1], axis=1)], axis=1)
        h25 = h[:, :t50].reshape(h.shape[0], frames, 2, -1).mean(2, dtype=np.float32)
        output = self._run("hubert_out", {"h25": h25})
        if "feat" not in output:
            raise RuntimeError("HuBERT output network omitted output 'feat'")
        return np.asarray(output["feat"][0], dtype=np.float32)

    def lmdm(self, noise, kp_cond, aud_cond):
        output = self._run(
            "lmdm",
            {
                "x": np.asarray(noise, dtype=np.float32),
                "kp_cond": np.asarray(kp_cond, dtype=np.float32),
                "aud_cond": np.asarray(aud_cond, dtype=np.float32),
                "t": np.full((1,), T_MAX, dtype=np.int64),
            },
        )
        if "motion" not in output:
            raise RuntimeError("LMDM omitted output 'motion'")
        return np.asarray(output["motion"], dtype=np.float32)

    def stitch(self, kp_s, kp_d):
        output = self._run(
            "stitch",
            {
                "kp_s": np.asarray(kp_s, dtype=np.float32).reshape(1, 21, 3),
                "kp_d": np.asarray(kp_d, dtype=np.float32).reshape(1, 21, 3),
            },
        )
        if "kp_d_new" not in output:
            raise RuntimeError("stitching network omitted output 'kp_d_new'")
        return np.asarray(output["kp_d_new"], dtype=np.float32)


class OneStepMotion:
    """Adapter from Audio2Motion's callable contract to the ONNX LMDM."""

    seq_frames = 80

    def __init__(self, networks, noise):
        self._networks = networks
        self._noise = noise

    def setup(self, sampling_timesteps):
        if sampling_timesteps != 1:
            raise ValueError(f"one-step ONNX LMDM requires sampling_timesteps=1, got {sampling_timesteps}")

    def __call__(self, kp_cond, aud_cond, sampling_timesteps):
        if sampling_timesteps != 1:
            raise ValueError(f"one-step ONNX LMDM requires sampling_timesteps=1, got {sampling_timesteps}")
        return self._networks.lmdm(self._noise(), kp_cond, aud_cond)
