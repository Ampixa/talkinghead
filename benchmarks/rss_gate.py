"""Measure parent RSS and pipeline timings with 3 ms sampling."""
import argparse
import gc
import json
import threading
import time
from pathlib import Path

import psutil


def rss_mb(process):
    gc.collect()
    return process.memory_info().rss / 1e6


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("onnx", "torch"), required=True)
    parser.add_argument("--face", type=Path, default=Path("examples/faces/face04.jpg"))
    parser.add_argument("--audio", type=Path, default=Path("examples/audio/nepali_male_1.wav"))
    parser.add_argument("--output-video", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    import cv2  # noqa: F401
    import librosa  # noqa: F401
    import mediapipe  # noqa: F401
    import numpy  # noqa: F401
    if args.backend == "torch":
        import torch  # noqa: F401
    from ampixa_talkinghead import Avatar

    process = psutil.Process()
    imported = rss_mb(process)
    started = time.perf_counter()
    avatar = Avatar(args.face, network_backend=args.backend)
    setup_s = time.perf_counter() - started
    setup_rss = rss_mb(process)

    peak = setup_rss
    stop = threading.Event()

    def sample():
        nonlocal peak
        while not stop.wait(0.003):
            peak = max(peak, process.memory_info().rss / 1e6)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    try:
        avatar.speak(args.audio, args.output_video, seed=1)
    finally:
        stop.set()
        monitor.join()
    result = {
        "backend": args.backend,
        "import_rss_mb": round(imported),
        "avatar_rss_mb": round(setup_rss),
        "speak_peak_rss_mb": round(peak),
        "setup_s": round(setup_s, 3),
        **avatar.last_stats,
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.output_json:
        args.output_json.write_text(text + "\n")


if __name__ == "__main__":
    main()
