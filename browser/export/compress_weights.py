"""Shrink exported ONNX graphs for download without changing a single weight value.

  python browser/export/compress_weights.py [--lossy-fp16 | --lossy-int8] web/models/*.onnx

The package ships its weights as int8 x per-channel fp16 scale ("__q8__", see renderers.load_state) or as fp16, and
expands them to fp32 at load. torch.onnx.export stores those fp32 expansions (2-4x larger). For every fp32 initializer
this re-encodes it in the smallest form that reproduces it bit for bit in fp32:
  int8 + per-channel scale -> DequantizeLinear   (w == q * s exactly, along axis 0 or the last axis)
  fp16 -> Cast to fp32                           (w == fp16(w) exactly)
  otherwise left as fp32.
Every conversion is verified exactly before it is written, so graph outputs are unchanged by construction;
export_nets.py additionally re-runs its torch parity check on the compressed graph.
"""
import logging
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

log = logging.getLogger("compress")
MIN_ELEMS = 1024  # tiny tensors are not worth an extra node


def as_q8(w, axis):
    """(q int8, s fp32) with q * s == w exactly in fp32, scale per index of `axis`, or None."""
    moved = np.moveaxis(w, axis, 0).reshape(w.shape[axis], -1)
    absmax = np.abs(moved).max(1)
    s = (absmax / 127).astype(np.float16).astype(np.float32)  # the package's scales are fp16
    s[s == 0] = 1.0
    q = np.round(moved / s[:, None])
    if np.abs(q).max() > 127:
        return None
    if not np.array_equal((q.astype(np.float32) * s[:, None]).astype(np.float32), moved):
        return None
    q = np.moveaxis(q.reshape(np.moveaxis(w, axis, 0).shape), 0, axis).astype(np.int8)
    return q, s


def quantize_int8(w):
    """Return the lowest-MSE symmetric per-axis int8 approximation of ``w``."""
    best = None
    for axis in sorted({0, w.ndim - 1}):
        moved = np.moveaxis(w, axis, 0)
        flat = moved.reshape(w.shape[axis], -1)
        scale = np.max(np.abs(flat), axis=1).astype(np.float32) / 127.0
        scale[scale == 0] = 1.0
        q_flat = np.clip(np.rint(flat / scale[:, None]), -127, 127).astype(np.int8)
        restored = q_flat.astype(np.float32) * scale[:, None]
        mse = float(np.mean((restored - flat) ** 2, dtype=np.float64))
        q = np.moveaxis(q_flat.reshape(moved.shape), 0, axis)
        if best is None or mse < best[0]:
            best = (mse, q, scale, axis)
    return best[1:]


def compress(path, lossy_fp16=False, lossy_int8=False):
    """Compress weights, optionally rounding all remaining large fp32 weights.

    ``lossy_fp16`` stores unmatched weights as fp16. ``lossy_int8`` instead uses
    symmetric per-axis int8 weights with a float32 DequantizeLinear scale. The
    caller must measure end-to-end error for either lossy mode.
    """
    if lossy_fp16 and lossy_int8:
        raise ValueError("lossy_fp16 and lossy_int8 are mutually exclusive")
    m = onnx.load(str(path))
    g = m.graph
    new_inits, new_nodes, stats = [], [], {"q8": 0, "fp16": 0, "fp32": 0}
    before = sum(i.ByteSize() for i in g.initializer)
    for init in list(g.initializer):
        if init.data_type != TensorProto.FLOAT:
            new_inits.append(init)
            continue
        w = numpy_helper.to_array(init)
        if w.size < MIN_ELEMS:
            new_inits.append(init)
            stats["fp32"] += 1
            continue
        name = init.name
        done = False
        for axis in sorted({0, w.ndim - 1}):
            r = as_q8(w, axis)
            if r is None:
                continue
            q, s = r
            new_inits += [numpy_helper.from_array(q, name + "__q"), numpy_helper.from_array(s, name + "__s")]
            new_nodes.append(helper.make_node("DequantizeLinear", [name + "__q", name + "__s"], [name], axis=axis,
                                              name=name + "__dq"))
            stats["q8"] += 1
            done = True
            break
        if done:
            continue
        if lossy_int8:
            q, s, axis = quantize_int8(w)
            new_inits += [numpy_helper.from_array(q, name + "__q"), numpy_helper.from_array(s, name + "__s")]
            new_nodes.append(helper.make_node("DequantizeLinear", [name + "__q", name + "__s"], [name], axis=axis,
                                              name=name + "__dq"))
            stats["q8"] += 1
            continue
        h = w.astype(np.float16)
        if lossy_fp16 and not np.isfinite(h).all():
            raise ValueError(f"{name}: fp16 overflow, cannot store lossy fp16")
        if lossy_fp16 or np.array_equal(h.astype(np.float32), w):
            new_inits.append(numpy_helper.from_array(h, name + "__h"))
            new_nodes.append(helper.make_node("Cast", [name + "__h"], [name], to=TensorProto.FLOAT, name=name + "__cast"))
            stats["fp16"] += 1
        else:
            new_inits.append(init)
            stats["fp32"] += 1
    del g.initializer[:]
    g.initializer.extend(new_inits)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(new_nodes + nodes)  # producers first: the graph stays topologically sorted
    onnx.checker.check_model(m)
    after = sum(i.ByteSize() for i in g.initializer)
    onnx.save(m, str(path))
    log.info("%s: %.1f -> %.1f MB  %s", path.name, before / 1e6, after / 1e6, stats)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if len(sys.argv) < 2:
        sys.exit("usage: compress_weights.py [--lossy-fp16 | --lossy-int8] model.onnx [...]")
    lossy = "--lossy-fp16" in sys.argv
    lossy_int8 = "--lossy-int8" in sys.argv
    if lossy and lossy_int8:
        sys.exit("--lossy-fp16 and --lossy-int8 are mutually exclusive")
    options = {"--lossy-fp16", "--lossy-int8"}
    paths = [a for a in sys.argv[1:] if a not in options]
    if not paths:
        sys.exit("at least one model path is required")
    for p in paths:
        compress(Path(p), lossy_fp16=lossy, lossy_int8=lossy_int8)
