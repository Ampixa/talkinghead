"""Selection regressions with no vendor libraries, weights, or network access."""
from types import SimpleNamespace

import numpy as np
import onnxruntime
import pytest

from ampixa_talkinghead import onnx_renderer, renderers
from ampixa_talkinghead.avatar import Avatar


def test_missing_openvino_dlls_cannot_exit_the_application(monkeypatch):
    def broken_runtime(name):
        assert name == "openvino"
        raise SystemExit("missing DLL path")

    monkeypatch.setattr(onnx_renderer.platform, "system", lambda: "Windows")
    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: ["OpenVINOExecutionProvider"])
    monkeypatch.setattr(onnx_renderer.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(onnx_renderer.importlib, "import_module", broken_runtime)
    with pytest.raises(RuntimeError, match="missing DLL path"):
        onnx_renderer.OnnxRenderer("openvino-cpu")


def test_opt_in_recovers_before_registration_with_broken_torch(monkeypatch, caplog):
    def broken():
        raise OSError("missing runtime DLL")

    monkeypatch.setattr(renderers, "apple_silicon", lambda: False)
    monkeypatch.setattr(onnx_renderer.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(renderers, "_torch", broken)
    monkeypatch.setenv("AMPIXA_TH_ORT_FALLBACK", "auto")
    assert Avatar._select_network_backend("auto", "auto") == "onnx"
    assert "missing runtime DLL" in caplog.text


def test_absent_tensorrt_selects_onnx_networks_only_on_opt_in(monkeypatch):
    monkeypatch.setattr(renderers, "apple_silicon", lambda: False)
    monkeypatch.setattr(onnx_renderer.importlib.util, "find_spec", lambda name: None)
    monkeypatch.delenv("AMPIXA_TH_ORT_FALLBACK", raising=False)
    assert Avatar._select_network_backend("auto", "auto") == "torch"
    monkeypatch.setenv("AMPIXA_TH_ORT_FALLBACK", "directml")
    assert Avatar._select_network_backend("auto", "auto") == "onnx"
    assert Avatar._select_network_backend("torch", "auto") == "torch"
    monkeypatch.setattr(renderers, "torch_device", lambda *_: pytest.fail("unexpected CUDA context"))
    monkeypatch.setattr(onnx_renderer, "OnnxRenderer", lambda _: object())
    chain, selected = renderers.create()
    assert selected == "onnx-directml"
    assert chain.attempts[0] == {"backend": "tensorrt", "status": "skipped", "reason": "TensorRT is not installed"}


def test_device_report_times_at_least_one_batch(monkeypatch):
    class Probe:
        batch = 1
        backend = "onnx-cpu"
        active = None
        attempts = []

        def __call__(self, *_):
            pass

    monkeypatch.setattr(renderers, "create", lambda _: (Probe(), "onnx-cpu"))
    assert renderers.device_report(seconds=1e-15)["ms_per_frame"] >= 0


@pytest.mark.parametrize("failure", [RuntimeError("lost GPU"), SystemExit("lost GPU")])
def test_runtime_failure_replays_whole_batch(monkeypatch, caplog, failure):
    class Native:
        batch = 4

        def __call__(self, *args):
            raise failure

    class Cpu:
        batch = 1

        def __call__(self, fs, kp, driven):
            assert len(fs) == len(kp) == len(driven) == 1
            return np.array(fs)

    monkeypatch.setattr(renderers, "apple_silicon", lambda: True)
    monkeypatch.setattr(renderers, "CoreMLRenderer", Native)
    monkeypatch.setattr(renderers, "torch_device", lambda attempts=None: "cpu")
    monkeypatch.setattr(renderers, "TorchRenderer", lambda kind, device: Cpu())
    chain, backend = renderers.create()
    assert backend == "coreml"
    frames = np.arange(4)
    np.testing.assert_array_equal(chain(frames, frames, frames), frames)
    assert chain.backend == "torch-cpu"
    assert "lost GPU" in caplog.text
    np.testing.assert_array_equal(chain(frames[:3], frames[:3], frames[:3]), frames[:3])


def test_pascal_is_skipped_before_a_kernel_launch(monkeypatch, caplog):
    fake = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, get_device_capability=lambda: (6, 1),
                             get_arch_list=lambda: ["sm_75", "sm_80", "compute_90", "sm_90a", "compute_100f"]),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(renderers, "_torch", lambda: fake)
    assert renderers.torch_device() == "cpu"
    assert "sm_61" in caplog.text


def test_bad_output_disqualifies_fast_provider(monkeypatch):
    def fake(name):
        return lambda *_: np.full(1, 1.0 if name == "cuda" else 0.0, dtype=np.float32)
    monkeypatch.setattr(onnx_renderer, "OnnxRenderer", fake)
    attempts = []
    assert onnx_renderer.ranked(["cuda", "cpu"], attempts) == ["cpu"]
    assert "minimum 40 dB" in attempts[-1]["probe_error"]


def test_opt_in_fallback_preserves_native_priority(monkeypatch):
    class Cpu:
        batch = 1

    class Native:
        batch = 4

        def __init__(self):
            raise OSError("native engine could not load")

    monkeypatch.setenv("AMPIXA_TH_ORT_FALLBACK", "cpu")
    monkeypatch.setattr(renderers.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(renderers, "apple_silicon", lambda: False)
    monkeypatch.setattr(renderers, "torch_device", lambda attempts=None: "cuda")
    monkeypatch.setattr(renderers, "TensorRTRenderer", Native)
    monkeypatch.setattr(onnx_renderer, "OnnxRenderer", lambda name: Cpu())
    chain, name = renderers.create("auto")
    assert name == "onnx-cpu"
    assert [(entry["backend"], entry.get("stage")) for entry in chain.attempts] == [
        ("tensorrt", "init"), ("onnx-cpu", None)]


def test_aborting_before_first_frame_releases_the_compositor(tmp_path):
    from ampixa_talkinghead._compositor import Compositor

    compositor = Compositor(tmp_path / "partial.mp4", [])
    compositor.abort()
    assert compositor.proc.poll() is not None
    assert not compositor.thread.is_alive()
    assert compositor.proc.stdin.closed
