"""Copy the ampixa-talkinghead Python sources the browser driver imports into web/py/pkg, plus the non-network model
files into web/models, and record the package revision they came from.

  python3 browser/scripts/sync_pkg.py [--pkg <repo root>] [--weights ~/.cache/ampixa_talkinghead/weights]

Refuses to run if the package checkout has uncommitted changes to the copied files (the manifest's revision must
describe exactly what was copied).
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["__init__.py", "_compositor.py", "detector.py", "gestures.py", "weights.py", "mp203_index.json",
         "ops/__init__.py", "ops/audio2motion.py", "ops/condition_handler.py", "ops/crop.py", "ops/eye_info.py",
         "ops/get_mask.py", "ops/motion_stitch.py", "ops/smooth.py"]
MODEL_FILES = ["common/defaults.json", "common/defaults.npz", "common/face_landmarker.task"]


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default=str(ROOT.parent))
    ap.add_argument("--weights", default=str(Path.home() / ".cache" / "ampixa_talkinghead" / "weights"))
    a = ap.parse_args()
    pkg, src = Path(a.pkg), Path(a.pkg) / "ampixa_talkinghead"
    rels = [f"ampixa_talkinghead/{f}" for f in FILES]
    dirty = subprocess.run(["git", "-C", str(pkg), "status", "--porcelain", "--", *rels], capture_output=True, text=True,
                           check=True).stdout.strip()
    if dirty:
        sys.exit(f"package has uncommitted changes in copied files:\n{dirty}")
    rev = subprocess.run(["git", "-C", str(pkg), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    out = ROOT / "web" / "py" / "pkg"
    if out.exists():
        shutil.rmtree(out)
    manifest = {"package_revision": rev, "files": {}}
    for f in FILES:
        dst = out / "ampixa_talkinghead" / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / f, dst)
        manifest["files"][f"ampixa_talkinghead/{f}"] = sha256(dst)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    models = ROOT / "web" / "models"
    models.mkdir(parents=True, exist_ok=True)
    for f in MODEL_FILES:
        shutil.copy2(Path(a.weights) / f, models / Path(f).name)
    print(f"copied {len(FILES)} package files at {rev[:9]} and {len(MODEL_FILES)} model files")


if __name__ == "__main__":
    main()
