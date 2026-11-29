"""Render and compare the eight required ONNX/PyTorch end-to-end cases."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import imageio
import numpy as np


def render_worker(args):
    from ampixa_talkinghead import Avatar, renderers

    expected_root = os.environ.get("AMPIXA_GATE_SOURCE")
    if expected_root and Path(renderers.__file__).resolve().parents[1] != Path(expected_root):
        raise RuntimeError(f"expected source {expected_root}, imported {renderers.__file__}")

    started = time.perf_counter()
    avatar = Avatar(args.face, network_backend=args.backend, renderer=args.renderer)
    setup_s = time.perf_counter() - started
    avatar.speak(args.audio, args.video, seed=1)
    if args.backend != avatar.network_backend:
        raise RuntimeError(f"requested small networks {args.backend}, got {avatar.network_backend}")
    attempts = getattr(avatar._render, "attempts", ())
    if any("error" in attempt for attempt in attempts) or (args.expect and avatar.backend != args.expect):
        raise RuntimeError(f"requested {args.expect}, got {avatar.backend}, attempts={attempts}")
    print(json.dumps({"setup_s": round(setup_s, 3), "network_backend": avatar.network_backend, **avatar.last_stats}, separators=(",", ":")))


def video_psnr(reference, candidate):
    left = imageio.get_reader(reference)
    right = imageio.get_reader(candidate)
    count = 0
    squared_error = 0.0
    frame_psnr = []
    try:
        while True:
            try:
                a = left.get_next_data().astype(np.float32) / 255.0
            except (IndexError, StopIteration):
                try:
                    right.get_next_data()
                except (IndexError, StopIteration):
                    break
                raise RuntimeError(f"candidate {candidate} has more frames than reference {reference}")
            try:
                b = right.get_next_data().astype(np.float32) / 255.0
            except (IndexError, StopIteration) as exc:
                raise RuntimeError(f"candidate {candidate} has fewer frames than reference {reference}") from exc
            if a.shape != b.shape:
                raise RuntimeError(f"frame {count} shape differs: {a.shape} vs {b.shape}")
            mse = float(np.mean((a - b) ** 2))
            squared_error += mse
            frame_psnr.append(float(-10 * np.log10(max(mse, 1e-30))))
            count += 1
    finally:
        left.close()
        right.close()
    if not count:
        raise RuntimeError(f"reference video {reference} contains no frames")
    return {
        "frames": count,
        "global_db": float(-10 * np.log10(max(squared_error / count, 1e-30))),
        "frame_mean_db": float(np.mean(frame_psnr)),
        "frame_min_db": float(np.min(frame_psnr)),
    }


def checkout_revision(root):
    def git(*command):
        return subprocess.check_output(["git", "-C", str(root), *command], text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
        raise ValueError(f"{root} must be the root of a Git checkout")
    if git("status", "--porcelain", "--untracked-files=all", "--", "ampixa_talkinghead"):
        raise ValueError(f"the renderer source under {root} differs from its Git revision")
    return git("rev-parse", "HEAD")


def orchestrate(args):
    root = Path(__file__).resolve().parents[1]
    checkouts = {side: (getattr(args, side + "_root") or root).resolve(strict=True)
                 for side in ("reference", "candidate")}
    revisions = {}
    if not args.same_checkout_networks:
        if checkouts["reference"] == checkouts["candidate"]:
            raise ValueError("renderer qualification requires separate reference and candidate checkouts")
        revisions = {side: checkout_revision(path) for side, path in checkouts.items()}
        if revisions["reference"] != args.reference_revision:
            raise ValueError(f"expected reference {args.reference_revision}, found {revisions['reference']}")
    elif checkouts["reference"] != checkouts["candidate"]:
        raise ValueError("--same-checkout-networks requires one checkout for both workers")
    faces = {name: root / "examples/faces" / f"{name}.jpg" for name in ("face04", "face15", "face06")}
    faces["monalisa"] = args.monalisa.resolve()
    cases = {f"{name}_{clip}": (face, root / "examples/audio" / f"{clip}.wav")
             for name, face in faces.items() for clip in ("nepali_male_1", "english_female_2")}
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    env = os.environ.copy()
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    for name, (face, audio) in cases.items():
        if not face.is_file() or not audio.is_file():
            raise FileNotFoundError(f"missing input for {name}: face={face}, audio={audio}")
        entry = {"face": str(face), "audio": str(audio),
                 "comparison": "small-networks" if args.same_checkout_networks else "renderer"}
        videos = {}
        entry["video_sha256"] = {}
        variants = (
            ("torch", args.reference_backend, args.reference_weights),
            ("onnx", args.candidate_backend, args.candidate_weights),
        )
        for label, backend, weight_root in variants:
            video = args.output_dir / f"{name}_{label}.mp4"
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--backend", backend,
                       "--face", str(face), "--audio", str(audio), "--video", str(video)]
            prefix = "reference" if label == "torch" else "candidate"
            command.extend(["--renderer", getattr(args, prefix + "_renderer")])
            expected = getattr(args, prefix + "_expect")
            if expected:
                command.extend(["--expect", expected])
            worker_env = env.copy()
            worker_root = checkouts[prefix]
            paths = [str(worker_root)]
            provider_dir = getattr(args, prefix + "_provider_dir")
            if provider_dir:
                paths.append(str(provider_dir.resolve(strict=True)))
            if env.get("PYTHONPATH"):
                paths.append(env["PYTHONPATH"])
            worker_env["PYTHONPATH"] = os.pathsep.join(paths)
            worker_env["AMPIXA_GATE_SOURCE"] = str(worker_root)
            if weight_root is not None:
                worker_env["AMPIXA_TH_WEIGHTS"] = str(weight_root.resolve())
            completed = subprocess.run(command, cwd=worker_root, env=worker_env, capture_output=True, text=True, check=False)
            if completed.returncode:
                raise RuntimeError(
                    f"{name}/{label} ({backend}) failed with exit {completed.returncode}:\n"
                    f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
                )
            if revisions and checkout_revision(worker_root) != revisions[prefix]:
                raise RuntimeError(f"{prefix} source revision changed while rendering {name}")
            lines = [line for line in completed.stdout.splitlines() if line.strip()]
            if not lines:
                raise RuntimeError(f"{name}/{label} ({backend}) produced no worker result")
            try:
                entry[label] = {"requested_network_backend": backend, "weights": str(weight_root) if weight_root else None,
                                "source_revision": revisions.get(prefix),
                                **json.loads(lines[-1])}
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"invalid worker result for {name}/{label} ({backend}): {lines[-1]!r}") from exc
            videos[label] = video
            entry["video_sha256"][label] = hashlib.sha256(video.read_bytes()).hexdigest()
        entry["psnr"] = video_psnr(videos["torch"], videos["onnx"])
        for side, video in videos.items():
            if hashlib.sha256(video.read_bytes()).hexdigest() != entry["video_sha256"][side]:
                raise RuntimeError(f"{video} changed during the frame comparison")
            if entry[side]["frames"] != entry["psnr"]["frames"]:
                raise RuntimeError(f"{name}/{side}: decoded {entry['psnr']['frames']} frames, "
                                   f"renderer reported {entry[side]['frames']}")
        result[name] = entry
        print(name, json.dumps(entry["psnr"], sort_keys=True), flush=True)
    text = json.dumps(result, indent=2, sort_keys=True)
    args.output_json.write_text(text + "\n")
    print(text)
    failed = [name for name, row in result.items() if not row["psnr"]["frame_min_db"] >= 40]
    if failed:
        raise SystemExit(f"frame PSNR below 40 dB: {failed}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--renderer", default="auto")
    parser.add_argument("--expect")
    parser.add_argument("--reference-revision", help="full frozen reference Git commit for renderer qualification")
    parser.add_argument("--same-checkout-networks", action="store_true",
                        help="compare small-network backends within one checkout; never qualifies a renderer release")
    parser.add_argument("--monalisa", type=Path, default=Path.home() / "github/ditto/runs/showcase/faces/monalisa.jpg")
    for prefix in ("reference", "candidate"):
        parser.add_argument(f"--{prefix}-root", type=Path)
        parser.add_argument(f"--{prefix}-provider-dir", type=Path)
        parser.add_argument(f"--{prefix}-renderer", default="auto")
        parser.add_argument(f"--{prefix}-expect")
    parser.add_argument("--backend", choices=("onnx", "torch"))
    parser.add_argument("--face", type=Path)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--reference-backend", choices=("onnx", "torch"), default="torch")
    parser.add_argument("--candidate-backend", choices=("onnx", "torch"), default="onnx")
    parser.add_argument("--reference-weights", type=Path)
    parser.add_argument("--candidate-weights", type=Path)
    args = parser.parse_args()
    if args.worker:
        if not all((args.backend, args.face, args.audio, args.video)):
            parser.error("--worker requires --backend, --face, --audio and --video")
        render_worker(args)
    else:
        if not args.output_dir or not args.output_json:
            parser.error("comparison mode requires --output-dir and --output-json")
        if not args.same_checkout_networks and not all((args.reference_root, args.reference_revision,
                                                        args.reference_expect, args.candidate_expect)):
            parser.error("renderer qualification requires --reference-root, --reference-revision, --reference-expect "
                         "and --candidate-expect; use --same-checkout-networks for the small-network diagnostic")
        orchestrate(args)


if __name__ == "__main__":
    main()
