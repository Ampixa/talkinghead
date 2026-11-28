"""Core ML interoperability tests use a tiny local model and never fetch weights."""
import subprocess
import sys

import pytest

from ampixa_talkinghead import renderers


@pytest.mark.skipif(not renderers.apple_silicon(), reason="requires the native Apple silicon Core ML runtime")
@pytest.mark.parametrize("first", ["talkinghead", "coremltools"])
def test_coreml_import_order(first, tmp_path):
    import coremltools as ct
    from coremltools.models import datatypes
    from coremltools.models.neural_network import NeuralNetworkBuilder

    builder = NeuralNetworkBuilder([("x", datatypes.Array(1))], [("y", datatypes.Array(1))])
    builder.add_activation("double", "LINEAR", "x", "y", [2.0, 0.0])
    path = tmp_path / "double.mlmodel"
    ct.utils.save_spec(builder.spec, str(path))

    # Each ordering needs a fresh interpreter. Exercise both public and native prediction in it.
    program = """
import sys
import numpy as np
from ampixa_talkinghead.renderers import _CoreMLModel

first, path = sys.argv[1:]
if first == "talkinghead":
    native = _CoreMLModel(path, "CPU_ONLY")
    assert "coremltools" not in sys.modules
import coremltools as ct
public = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
if first == "coremltools":
    native = _CoreMLModel(path, "CPU_ONLY")
for model in (public, native):
    np.testing.assert_array_equal(model.predict({"x": np.array([3.0])})["y"], [6.0])
"""
    subprocess.run([sys.executable, "-c", program, first, str(path)], check=True, timeout=90)
