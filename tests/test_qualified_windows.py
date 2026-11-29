"""The automatic DirectML policy is specific to the measured clean installation."""
import json
import subprocess
from types import SimpleNamespace

import onnxruntime
import pytest

from ampixa_talkinghead import onnx_renderer


@pytest.fixture
def windows_runtime(monkeypatch):
    qualified = onnx_renderer.qualified_windows_providers
    monkeypatch.setattr(onnx_renderer.platform, "system", lambda: "Windows")
    monkeypatch.setattr(onnx_renderer.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(onnx_renderer.sys, "version_info", (3, 11, 15))
    monkeypatch.setattr(onnx_renderer.importlib.util, "find_spec", lambda _: None)
    monkeypatch.setattr(onnx_renderer.importlib.metadata, "version", lambda _: "1.24.4")
    monkeypatch.setattr(onnxruntime, "__version__", "1.24.4")
    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(onnx_renderer, "_windows_host_verified", False)
    return qualified


@pytest.mark.parametrize(("controllers", "eligible"), [
    (r"PCI\VEN_10DE&DEV_25E0&SUBSYS_0000", True),
    (r"PCI\VEN_10DE&DEV_25E01&SUBSYS_0000", False),
    (r"PCI\VEN_1002&DEV_25E0&SUBSYS_0000", False),
    ("PCI\\VEN_10DE&DEV_25E0&SUBSYS_0000\nPCI\\VEN_1002&DEV_0000", False),
])
def test_qualified_adapter_must_be_the_only_controller(windows_runtime, monkeypatch, controllers, eligible):
    data = {"cpu": ["AMD Ryzen 5 5600H with Radeon Graphics"],
            "adapters": [{"PNPDeviceID": name, "ConfigManagerErrorCode": 0, "Status": "OK"}
                         for name in controllers.splitlines()]}
    monkeypatch.setattr(onnx_renderer.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=json.dumps(data)))
    assert windows_runtime() == (("directml", "cpu") if eligible else ())


def test_torch_install_preserves_normal_native_selection(windows_runtime, monkeypatch):
    monkeypatch.setattr(onnx_renderer.importlib.util, "find_spec", lambda _: object())
    monkeypatch.setattr(onnx_renderer.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected adapter query"))
    assert windows_runtime() == ()


def test_active_provider_matters_even_when_the_vendor_wheel_is_installed(windows_runtime, monkeypatch, caplog):
    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: ["CPUExecutionProvider"])
    assert windows_runtime() == ()
    assert "DirectML wheel is not active" in caplog.text

@pytest.mark.parametrize(("cpu", "status", "code"), [
    ("Different CPU", "OK", 0),
    ("AMD Ryzen 5 5600H with Radeon Graphics", "Error", 0),
    ("AMD Ryzen 5 5600H with Radeon Graphics", "OK", 22),
])
def test_qualified_recovery_requires_both_healthy_devices(windows_runtime, monkeypatch, cpu, status, code):
    data = {"cpu": [cpu], "adapters": [{"PNPDeviceID": r"PCI\VEN_10DE&DEV_25E0&SUBSYS_0000",
            "ConfigManagerErrorCode": code, "Status": status}]}
    monkeypatch.setattr(onnx_renderer.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=json.dumps(data)))
    assert windows_runtime() == ()


def test_both_providers_required(windows_runtime, monkeypatch):
    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: ["DmlExecutionProvider"])
    assert windows_runtime() == ()


def test_adapter_query_recovers_from_timeout_and_caches_success(windows_runtime, monkeypatch, caplog):
    healthy = {"cpu": ["AMD Ryzen 5 5600H with Radeon Graphics"],
               "adapters": [{"PNPDeviceID": r"PCI\VEN_10DE&DEV_25E0&SUBSYS_0000",
                             "ConfigManagerErrorCode": 0, "Status": "OK"}]}
    responses = iter([subprocess.TimeoutExpired("powershell", 6), SimpleNamespace(stdout=json.dumps(healthy))])

    def query(*args, **kwargs):
        response = next(responses)
        if isinstance(response, BaseException):
            raise response
        return response

    monkeypatch.setattr(onnx_renderer.subprocess, "run", query)
    assert windows_runtime() == ()
    assert "could not verify" in caplog.text
    assert windows_runtime() == ("directml", "cpu")
    assert windows_runtime() == ("directml", "cpu")


def test_other_interpreter_declines_before_hardware_query(windows_runtime, monkeypatch):
    monkeypatch.setattr(onnx_renderer.sys, "implementation", SimpleNamespace(name="pypy"))
    monkeypatch.setattr(onnx_renderer.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected adapter query"))
    assert windows_runtime() == ()


def test_invalid_hardware_query_reports_why_auto_declined(windows_runtime, monkeypatch, caplog):
    monkeypatch.setattr(onnx_renderer.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="invalid"))
    assert windows_runtime() == ()
    assert "could not verify" in caplog.text
