"""Measure streaming latency, file-render parity, SyncNet and chunk seams.

Example:
  PYTHONPATH=. python benchmarks/streaming_gate.py \
    --face examples/faces/face04.jpg --audio examples/audio/nepali_male_1.wav \
    --output-dir /tmp/talkinghead-stream --chunk-ms 120,200,400 \
    --syncnet /path/to/syncnet_score.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from pathlib import Path
import subprocess
import sys
import time

import cv2
import imageio
import imageio_ffmpeg
import librosa
import numpy as np
from scipy.io import wavfile

from ampixa_talkinghead import Avatar


LOG = logging.getLogger("streaming_gate")
FPS = 25
SR = 16000


def _run(command: list[str]) -> subprocess.CompletedProcess:
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode:
        raise RuntimeError(
            f"command failed with exit {completed.returncode}: {command!r}\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    return completed


def _mux(video: Path, wav: Path, output: Path) -> None:
    _run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video),
            "-i",
            str(wav),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            str(output),
        ]
    )


def _frames(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    result = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result.append(frame)
    finally:
        capture.release()
    if not result:
        raise RuntimeError(f"video contains no decodable frames: {path}")
    return result


def _quality(reference: Path, candidate: Path, chunk_samples: int) -> dict[str, object]:
    expected = _frames(reference)
    actual = _frames(candidate)
    if len(expected) != len(actual):
        raise RuntimeError(f"frame count differs: reference={len(expected)}, stream={len(actual)}")
    psnr = []
    reference_delta = []
    stream_delta = []
    for index, (left, right) in enumerate(zip(expected, actual)):
        error = np.mean((left.astype(np.float32) - right.astype(np.float32)) ** 2)
        psnr.append(10 * np.log10(255**2 / max(float(error), 1e-12)))
        if index:
            reference_delta.append(float(np.mean(np.abs(left.astype(np.float32) - expected[index - 1]))))
            stream_delta.append(float(np.mean(np.abs(right.astype(np.float32) - actual[index - 1]))))
    seam_frames = sorted(
        {
            math.floor(sample / SR * FPS)
            for sample in range(chunk_samples, round(len(actual) / FPS * SR), chunk_samples)
            if 0 < math.floor(sample / SR * FPS) < len(actual)
        }
    )
    seams = []
    for frame in seam_frames:
        transition = frame - 1
        seams.append(
            {
                "frame": frame,
                "stream_delta": stream_delta[transition],
                "whole_delta": reference_delta[transition],
                "excess": stream_delta[transition] - reference_delta[transition],
            }
        )
    return {
        "frames": len(actual),
        "frame_psnr_mean_db": float(np.mean(psnr)),
        "frame_psnr_min_db": float(np.min(psnr)),
        "motion_delta_mean": float(np.mean(stream_delta)),
        "whole_motion_delta_mean": float(np.mean(reference_delta)),
        "seam_max_excess": max((item["excess"] for item in seams), default=0.0),
        "seams": seams,
    }


def _syncnet(python: str, scorer: Path, video: Path, audio: Path) -> dict[str, object]:
    completed = _run([python, str(scorer), "--video", str(video), "--audio", str(audio)])
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"SyncNet produced no JSON for {video}")
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"SyncNet returned invalid JSON for {video}: {lines[-1]!r}") from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_manifest(output_dir: Path, face: Path, audio: Path, artifacts: list[Path]) -> None:
    revision = _run(["git", "rev-parse", "HEAD"]).stdout.strip()
    rows = []
    for path in artifacts:
        rows.append(f"- `{path.name}` — {path.stat().st_size} bytes; SHA-256 `{_sha256(path)}`.")
    text = f"""# Streaming benchmark artifacts

- Creator: Codex `/root` (GPT-5), session `/root`
- Created: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
- Original host/path: `mbp2:{output_dir}`
- Source revision: `{revision}`
- Inputs: `{face}` and `{audio}`
- Purpose: measure streaming latency, whole-file frame parity, SyncNet LSE-C, and motion continuity at chunk seams.
- Status: disposable
- Owner: talkinghead streaming task
- Last review: 2026-11-28
- Next review/expiry: delete after metrics are retained in the branch/deployment record, no later than 2026-11-29.
- Deletion condition: the task owner has accepted the recorded metrics and no rerun comparison needs these videos.
- Reproduction: rerun `benchmarks/streaming_gate.py` with the arguments recorded in `report.json`.
- Hugging Face: not uploaded.
- Licence/usage: repository and input attribution terms apply; no caller audio is present.

## Inventory

{chr(10).join(rows)}
"""
    (output_dir / "README.md").write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--face", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk-ms", default="120,200,400")
    parser.add_argument("--motion-lookahead-frames", type=int, default=2)
    parser.add_argument("--syncnet", type=Path)
    parser.add_argument("--syncnet-python", default="/Users/cdjk/github/ditto/.venv/bin/python")
    args = parser.parse_args()
    if not args.face.is_file() or not args.audio.is_file():
        parser.error(f"inputs must exist: face={args.face}, audio={args.audio}")
    chunks = [int(item) for item in args.chunk_ms.split(",")]
    if not chunks or any(item <= 0 for item in chunks):
        parser.error("--chunk-ms must be a comma-separated list of positive integers")
    if args.syncnet is not None and not args.syncnet.is_file():
        parser.error(f"SyncNet scorer does not exist: {args.syncnet}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "README.md").write_text(
        "# Active streaming benchmark\n\n"
        "Created by Codex `/root` on 2026-11-28 UTC. Disposable outputs are being generated by "
        "`benchmarks/streaming_gate.py`; the final inventory, checksums, source inputs, retention value, "
        "and deletion conditions replace this note when the run completes. Delete this directory if the run fails.\n"
    )
    audio, _ = librosa.load(str(args.audio), sr=SR)
    if not len(audio):
        raise ValueError(f"audio is empty: {args.audio}")
    pcm_path = args.output_dir / "input.wav"
    wavfile.write(pcm_path, SR, np.rint(np.clip(audio, -1, 1) * 32767).astype(np.int16))
    avatar = Avatar(args.face, renderer="realtime", network_backend="onnx")
    whole = args.output_dir / "whole.mp4"
    avatar.speak(args.audio, whole, seed=1)

    report: dict[str, object] = {
        "face": str(args.face.resolve()),
        "audio": str(args.audio.resolve()),
        "motion_lookahead_frames": args.motion_lookahead_frames,
        "chunks": {},
    }
    artifacts = [pcm_path, whole]
    whole_sync = None
    if args.syncnet is not None:
        whole_sync = _syncnet(args.syncnet_python, args.syncnet, whole, pcm_path)
        report["whole_syncnet"] = whole_sync

    for chunk_ms in chunks:
        chunk_samples = round(chunk_ms / 1000 * SR)
        session = avatar.stream(
            seed=1,
            output="pasteback",
            expected_samples=len(audio),
            motion_lookahead_frames=args.motion_lookahead_frames,
        )
        frames = []
        push_ms = []
        push_counts = []
        samples_at_first = None
        for start in range(0, len(audio), chunk_samples):
            began = time.perf_counter()
            produced = session.push(audio[start:start + chunk_samples])
            elapsed = 1000 * (time.perf_counter() - began)
            push_ms.append(elapsed)
            push_counts.append(len(produced))
            if produced and samples_at_first is None:
                samples_at_first = min(start + chunk_samples, len(audio))
            frames.extend(produced)
        began = time.perf_counter()
        frames.extend(session.flush())
        flush_ms = 1000 * (time.perf_counter() - began)
        silent = args.output_dir / f"stream_{chunk_ms}ms.silent.mp4"
        video = args.output_dir / f"stream_{chunk_ms}ms.mp4"
        with imageio.get_writer(
            silent,
            fps=FPS,
            format="mp4",
            codec="h264_videotoolbox" if sys.platform == "darwin" else "libx264",
            quality=None,
            ffmpeg_params=["-b:v", "10M"],
            pixelformat="yuv420p",
            macro_block_size=2,
        ) as writer:
            for frame in frames:
                writer.append_data(frame.frame)
        _mux(silent, pcm_path, video)
        silent.unlink()
        quality = _quality(whole, video, chunk_samples)
        entry = {
            "chunk_ms": chunk_ms,
            "chunk_samples": chunk_samples,
            "first_frame_audio_available_ms": None
            if samples_at_first is None
            else 1000 * samples_at_first / SR,
            "first_nonempty_push_compute_ms": next(
                (elapsed for elapsed, count in zip(push_ms, push_counts) if count), None
            ),
            "steady_push_compute_ms_mean": float(np.mean(push_ms[1:])) if len(push_ms) > 1 else None,
            "steady_push_compute_ms_p95": float(np.percentile(push_ms[1:], 95)) if len(push_ms) > 1 else None,
            "flush_ms": flush_ms,
            "rendered_fps_per_compute_second": len(frames) / max(sum(push_ms) + flush_ms, 1e-9) * 1000,
            "session": session.stats,
            "quality": quality,
        }
        if samples_at_first is not None:
            entry["first_frame_realtime_feed_ms"] = (
                entry["first_frame_audio_available_ms"] + entry["first_nonempty_push_compute_ms"]
            )
        if args.syncnet is not None:
            score = _syncnet(args.syncnet_python, args.syncnet, video, pcm_path)
            entry["syncnet"] = score
            entry["lse_c_delta"] = score["lse_c"] - whole_sync["lse_c"]
        report["chunks"][str(chunk_ms)] = entry
        artifacts.append(video)
        LOG.info("%d ms: %s", chunk_ms, json.dumps(entry, sort_keys=True))

    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    artifacts.append(report_path)
    _write_manifest(args.output_dir, args.face, args.audio, artifacts)
    print(json.dumps(report, indent=2, sort_keys=True))
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
