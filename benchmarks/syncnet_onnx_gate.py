"""Run Ditto's exact SyncNet CLI over an e2e_onnx_gate.py report."""
import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--e2e-report", type=Path, required=True)
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--python", default="/Users/cdjk/github/ditto/.venv/bin/python")
    parser.add_argument("--scorer", default="/Users/cdjk/github/ditto/tools/syncnet_score.py")
    args = parser.parse_args()
    cases = json.loads(args.e2e_report.read_text())
    expected = {f"{face}_{audio}" for face in ("face04", "face15", "face06", "monalisa")
                for audio in ("nepali_male_1", "english_female_2")}
    if set(cases) != expected:
        raise ValueError(f"incomplete or unexpected cases: missing={expected - set(cases)}, extra={set(cases) - expected}")
    result = {}
    deltas = []
    for name, case in cases.items():
        scores = {}
        digests = case.get("video_sha256")
        if not isinstance(digests, dict) or set(digests) != {"torch", "onnx"}:
            raise ValueError(f"{name} lacks the two MP4 hashes; regenerate the report with e2e_onnx_gate.py")
        for backend in ("torch", "onnx"):
            video = args.video_dir / f"{name}_{backend}.mp4"
            if hashlib.sha256(video.read_bytes()).hexdigest() != digests[backend]:
                raise ValueError(f"{video} does not match the MP4 in the frame gate report")
            command = [args.python, args.scorer, "--video", str(video), "--audio", case["audio"]]
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
            if completed.returncode:
                raise RuntimeError(
                    f"SyncNet failed for {name}/{backend} with exit {completed.returncode}:\n"
                    f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
                )
            if hashlib.sha256(video.read_bytes()).hexdigest() != digests[backend]:
                raise RuntimeError(f"{video} changed during SyncNet scoring")
            lines = [line for line in completed.stdout.splitlines() if line.strip()]
            if not lines:
                raise RuntimeError(f"SyncNet produced no result for {name}/{backend}")
            try:
                scores[backend] = json.loads(lines[-1])
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"invalid SyncNet result for {name}/{backend}: {lines[-1]!r}") from exc
        if scores["torch"]["frames"] != scores["onnx"]["frames"]:
            raise RuntimeError(f"SyncNet compared different numbers of audio/video frames for {name}")
        if not all(math.isfinite(scores[side]["lse_c"]) for side in ("onnx", "torch")):
            raise RuntimeError(f"non-finite SyncNet LSE-C for {name}")
        delta = scores["onnx"]["lse_c"] - scores["torch"]["lse_c"]
        scores["lse_c_delta"] = delta
        scores["video_sha256"] = digests
        result[name] = scores
        deltas.append(delta)
        print(name, json.dumps(scores, sort_keys=True), flush=True)
    result["gate"] = {
        "mean_lse_c_delta": sum(deltas) / len(deltas),
        "minimum_lse_c_delta": min(deltas),
        "passes": sum(deltas) / len(deltas) >= -0.1 and min(deltas) >= -0.3,
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["gate"], sort_keys=True))
    if not result["gate"]["passes"]:
        raise SystemExit("SyncNet gate failed")


if __name__ == "__main__":
    main()
