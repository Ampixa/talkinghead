"""Batch-one realtime warp and decoder exported with fp32 inputs and outputs."""
import importlib.util
import json
import logging
import platform
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import weights

log = logging.getLogger(__name__)

PROVIDERS = {
    "cuda": ("CUDAExecutionProvider", {}),
    "directml": ("DmlExecutionProvider", {}),
    "openvino-gpu": ("OpenVINOExecutionProvider", {"device_type": "GPU"}),
    "openvino-cpu": ("OpenVINOExecutionProvider", {"device_type": "CPU"}),
    "cpu": ("CPUExecutionProvider", {}),
}


class OnnxRenderer:
    batch = 1

    def __init__(self, name):
        import onnxruntime as ort

        from .onnx_runtime import _ensure_global_pool, _performance_cores, _session_options

        ep, settings = PROVIDERS[name]
        if ep not in ort.get_available_providers():
            raise RuntimeError(f"{ep} is unavailable in ONNX Runtime {ort.__version__}")
        if name == "cuda" and platform.system() == "Windows" and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        if name.startswith("openvino-") and platform.system() == "Windows" and importlib.util.find_spec("openvino"):
            # The runtime locates DLLs relative to its package, including --target
            # installs. ORT's separate helper only searches the base site-packages.
            try:
                importlib.import_module("openvino")
            except SystemExit as exc:
                raise RuntimeError(f"OpenVINO could not locate its runtime libraries: {exc}") from exc
        _ensure_global_pool()
        options = _session_options()
        if getattr(options, "use_per_session_threads", True):
            options.intra_op_num_threads = _performance_cores()
            options.inter_op_num_threads = 1
        # Avoid contention with audio, stitching, and the compositor between calls.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        if name == "directml":
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            # The fused warp hung the RTX 3050 Ti device with ORT 1.24.4.
            options.add_session_config_entry("ep.dml.disable_graph_fusion", "1")

        def session(model, directory=None):
            path = weights.path(f"web/{model}.onnx")
            if directory is not None:
                options.enable_profiling = True
                options.profile_file_prefix = str(Path(directory) / model)
            result = ort.InferenceSession(str(path), sess_options=options, providers=[(ep, settings)])
            if result.get_providers()[0] != ep:
                raise RuntimeError(f"{model} requested {ep}, ORT loaded {result.get_providers()}")
            result.disable_fallback()
            return result

        self.placement = {}
        if name == "cpu":
            self.warp = session("warp")
            self.decoder = session("decoder")
        else:
            # ORT may register a GPU provider but assign an entire graph to CPU.
            # The trace includes the executing provider of each kernel and can be
            # closed before timing. Keep CPU shape/control kernels permissible.
            with TemporaryDirectory(prefix="talkinghead-ort-") as tmp:
                self.warp = session("warp", tmp)
                self.decoder = session("decoder", tmp)
                fs, source, driven = _probe_inputs()
                try:
                    self(fs, source, driven)
                finally:
                    profiles = {model: Path(getattr(self, model).end_profiling()) for model in ("warp", "decoder")}
                for model, profile in profiles.items():
                    counts = {}
                    for event in json.loads(profile.read_text(encoding="utf-8")):
                        args = event.get("args", {})
                        provider = args.get("provider")
                        if provider and not args.get("op_name", "").startswith("Memcpy"):
                            counts[provider] = counts.get(provider, 0) + 1
                    if not counts.get(ep):
                        raise RuntimeError(f"{model} has no compute kernels on {ep}: {counts}")
                    self.placement[model] = counts

    def __call__(self, f_s, kp_s, kp_d):
        # Fixed batch-one graphs, including when retrying a failed native batch.
        frames = []
        for i, volume in enumerate(f_s):
            feat, = self.warp.run(["feat"], {"f_s": volume, "kp_s": kp_s[i:i + 1], "kp_d": kp_d[i:i + 1]})
            img, = self.decoder.run(["img"], {"feat": feat})
            if img.shape != (1, 3, 512, 512) or not np.isfinite(img).all():
                raise RuntimeError("invalid output from ONNX renderer")
            frames.append(img)
        return frames[0] if len(frames) == 1 else np.concatenate(frames)


def _probe_inputs():
    rng = np.random.default_rng(1)
    fs = [rng.standard_normal((1, 32, 16, 64, 64), dtype=np.float32)]
    kp = rng.uniform(-0.6, 0.6, (1, 21, 3)).astype(np.float32)
    driven = kp + rng.normal(0, 0.03, kp.shape).astype(np.float32)
    return fs, kp, driven


def ranked(names, attempts):
    """Measure both networks with host transfers. Release probe sessions between EPs for 4 GB GPUs."""
    fs, kp, driven = _probe_inputs()
    # A finite but incorrect GPU result must not win on speed. Compare the complete
    # pair of graphs to the fp32 CPU result on the same inputs before ranking it.
    reference = None
    timings = []
    for name in dict.fromkeys(("cpu", *names)):
        label = f"onnx-{name}"
        try:
            render = OnnxRenderer(name)
            try:
                result = render(fs, kp, driven)
                if name == "cpu":
                    reference = result
                elif reference is None:
                    raise RuntimeError("CPU reference inference failed; cannot verify this provider")
                else:
                    mse = float(np.square(result - reference).mean())
                    psnr = -10 * np.log10(max(mse, 1e-30))
                    if not psnr >= 40:
                        raise RuntimeError(f"warp and decoder scored {psnr:.2f} dB against CPU; minimum 40 dB")
                if name not in names:
                    continue
                times = []
                for _ in range(3):
                    start = time.perf_counter()
                    render(fs, kp, driven)
                    times.append((time.perf_counter() - start) * 1000)
            finally:
                del render
        except (Exception, SystemExit) as exc:  # some provider DLL loaders call sys.exit()
            attempts.append({"backend": label, "probe_error": str(exc)})
            log.warning("%s probe failed: %s", label, exc)
        else:
            ms = float(np.median(times))
            attempts.append({"backend": label, "probe_ms": round(ms, 2)})
            timings.append((ms, name))
    return [name for _, name in sorted(timings)]
