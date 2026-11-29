import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks import syncnet_onnx_gate


@pytest.mark.parametrize("change", ["none", "before", "during", "missing_hashes"])
def test_sync_scores_belong_to_the_frame_gate_videos(tmp_path, monkeypatch, change):
    cases = {}
    for face in ("face04", "face15", "face06", "monalisa"):
        for audio in ("nepali_male_1", "english_female_2"):
            name = f"{face}_{audio}"
            digests = {}
            for backend in ("torch", "onnx"):
                video = tmp_path / f"{name}_{backend}.mp4"
                video.write_bytes(video.name.encode())
                digests[backend] = hashlib.sha256(video.read_bytes()).hexdigest()
            cases[name] = {"audio": f"{audio}.wav", "video_sha256": digests}

    first = "face04_nepali_male_1"
    if change == "before":
        (tmp_path / f"{first}_torch.mp4").write_bytes(b"other run")
    if change == "missing_hashes":
        del cases[first]["video_sha256"]
    report = tmp_path / "frames.json"
    report.write_text(json.dumps(cases))
    output = tmp_path / "sync.json"
    monkeypatch.setattr(sys, "argv", ["gate", "--video-dir", str(tmp_path), "--e2e-report", str(report),
                                       "--output", str(output)])

    def run_scorer(command, **kwargs):
        if change == "during":
            Path(command[command.index("--video") + 1]).write_bytes(b"changed during scoring")
        return subprocess.CompletedProcess(command, 0, '{"frames": 213, "lse_c": 4.0}', "")

    monkeypatch.setattr(syncnet_onnx_gate.subprocess, "run", run_scorer)
    if change == "none":
        syncnet_onnx_gate.main()
        result = json.loads(output.read_text())
        assert result["gate"]["passes"]
        assert all(result[name]["video_sha256"] == case["video_sha256"] for name, case in cases.items())
    else:
        error = {"before": "does not match", "during": "changed during", "missing_hashes": "lacks the two"}[change]
        with pytest.raises((ValueError, RuntimeError), match=error):
            syncnet_onnx_gate.main()
        assert not output.exists()
