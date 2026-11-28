"""Model weights: a local folder (env AMPIXA_TH_WEIGHTS) or, lazily, the Hugging Face repo below (same layout).

Layout (see MANIFEST.json in the weights folder):
  common/    avatar setup, audio and motion models (every platform)
  coreml/    real-time renderer for Apple silicon (+ decoder_ref.npz for the compute-unit check)
  onnx/      real-time renderer for TensorRT (engines are built from these on first use; *.ref.npz not downloaded)
  web/       small pipeline networks for ONNX Runtime and the browser (plus browser-only warp/decoder)
  realtime/  real-time renderer as PyTorch weights (fallback when Core ML / TensorRT are unavailable)
  full/      full-quality renderer (PyTorch)
"""
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

ENV = "AMPIXA_TH_WEIGHTS"
HF_REPO = "ampixa/talkinghead"  # public: https://huggingface.co/ampixa/talkinghead
HF_REVISION = "4b65dd2b5df7c69264302a086d09dd999f26a185"  # the published weights; bump deliberately with each release


def path(rel):
    """Absolute path of one weights file / package, e.g. path("common/lmdm_student.pt")."""
    group = rel.split("/", 1)[0]
    p = _root(group) / rel
    if not p.exists():
        raise FileNotFoundError(f"weights file {rel} not found under {p.parent} (set {ENV} to a complete weights folder)")
    return p


def _root(group):
    local = os.environ.get(ENV)
    if local:
        root = Path(local).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(f"{ENV}={local} is not a directory")
        return root
    return _download(group)


def _download(group):
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise RuntimeError(f"no local weights ({ENV} unset) and huggingface_hub is not installed: "
                           "pip install huggingface_hub, or point AMPIXA_TH_WEIGHTS at a weights folder") from e
    # local_dir = real files, not the HF cache's symlinks: Core ML cannot compile an .mlpackage whose weight.bin is a
    # symlink ("weight.bin doesn't exist"), found on the first clean install from GitHub + HF (2026-11-26).
    local_dir = Path(os.environ.get("AMPIXA_TH_CACHE", Path.home() / ".cache" / "ampixa_talkinghead" / "weights"))
    log.info("fetching %s/* from Hugging Face %s into %s", group, HF_REPO, local_dir)
    return Path(snapshot_download(HF_REPO, revision=HF_REVISION, allow_patterns=[f"{group}/*", "MANIFEST.json"],
                                  ignore_patterns=["*.ref.npz"],  # ONNX accuracy references: export checks only
                                  local_dir=local_dir))
