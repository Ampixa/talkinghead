"""M4 Pro sentence-stream gate. Outputs per-frame traces, media and per-push observations.

Supply the native-rate Kokoro WAV and Mona Lisa photo. Score each joined and
whole-file MP4 separately with the Ditto syncnet_score.py CLI on its source WAV.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import imageio_ffmpeg
import numpy as np
from scipy.io import wavfile

from ampixa_talkinghead import Avatar
from ampixa_talkinghead.ops import motion_stitch


def pause_cuts(pcm, rate):
    """Choose a local 80-ms RMS minimum near each roughly 3-second boundary."""
    power = np.square(pcm.astype(np.float64)).reshape(len(pcm), -1).mean(1)
    prefix = np.concatenate(([0.], np.cumsum(power)))
    count = min(5, max(2, round(len(pcm) / rate / 3)))
    centers = np.arange(1, count) * len(pcm) / count
    cuts = []
    for center in centers:
        radius = min(rate * .8, len(pcm) / count / 3)
        candidates = np.arange(int(center - radius), int(center + radius), max(1, rate // 100))
        half = round(rate * .04)
        energies = prefix[candidates + half] - prefix[candidates - half]
        cuts.append(int(candidates[energies.argmin()]))
    return cuts


def inspect_pcm(path, pcm):
    decoded = subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
                                       "-map", "0:a", "-f", "s16le", "-"])
    expected = pcm.astype("<i2", copy=False).tobytes()
    if decoded != expected:
        raise AssertionError(f"PCM mismatch in {path}: {len(decoded)} vs {len(expected)} bytes")
    return hashlib.sha256(decoded).hexdigest()


def queued_segments(pcm, rate, cuts):
    """The producer already has these samples. Bound its view of the future."""
    first = 0
    for end in [*cuts, len(pcm)]:
        preview = (pcm[end:end + 4 * rate], rate) if end < len(pcm) else None
        yield pcm[first:end], preview
        first = end


def evaluate(avatar, audio, case, args):
    rate, pcm = wavfile.read(audio)
    if pcm.dtype != np.int16:
        raise ValueError("this benchmark's audio oracle expects signed PCM16")
    cuts = pause_cuts(pcm, rate)
    pose, exp, kp = [], [], []
    original = motion_stitch.transform_keypoint

    def capture(info):
        pose.append([motion_stitch.bin66_to_degree(info[k]).item() for k in ("pitch", "yaw", "roll")])
        exp.append(info["exp"].ravel().copy())
        return original(info)

    path = args.media / f"{case}_stream.mp4"
    pieces = []
    returned = []
    started = time.perf_counter()
    with avatar.speak_stream(out=path, seed=1) as stream:
        setup = time.perf_counter() - started
        stitch = stream.stitch.stitch_net

        def capture_kp(x, y):
            result = stitch(x, y)
            kp.append(result.ravel().copy())
            return result

        stream.stitch.stitch_net = capture_kp
        with patch.object(motion_stitch, "transform_keypoint", capture):
            for segment, upcoming in queued_segments(pcm, rate, cuts):
                t0 = time.perf_counter()
                piece = stream.push((segment, rate), next_segment=upcoming, final=upcoming is None)
                t1 = time.perf_counter()
                returned.append((piece.mp4, segment))
                pieces.append(dict(start=piece.first_frame, frames=piece.frame_count, duration=piece.duration_s,
                                   first_frame=piece.first_frame_s, playable=t1-t0, arrived=t1-started))
        if stream.stitch.idx != stream.frames:
            raise AssertionError("stitch clock diverged")
        before_end = time.perf_counter()
    done = time.perf_counter()
    finalize = done - before_end
    temp = args.media / f"{case}_piece.mp4"
    for entry, (mp4, samples) in zip(pieces, returned):
        temp.write_bytes(mp4)
        entry["pcm_sha256"] = inspect_pcm(temp, samples)
        temp.unlink()
    digest = inspect_pcm(path, pcm)
    traces = dict(pose=np.asarray(pose), exp=np.asarray(exp), kp=np.asarray(kp))
    if {len(v) for v in traces.values()} != {sum(p["frames"] for p in pieces)}:
        raise AssertionError("incomplete motion trace")
    np.savez_compressed(args.traces / f"{case}.npz", **traces)
    seams = np.asarray([p["start"]-1 for p in pieces[1:]])
    metrics = {}
    for name, trace in traces.items():
        changes = np.linalg.norm(np.diff(trace, axis=0), axis=1)
        metrics[name] = dict(p95=float(np.percentile(np.delete(changes, seams), 95)),
                             seams=changes[seams].tolist())
    buffer = playback_buffer([p["playable"] for p in pieces], [p["duration"] for p in pieces])
    return dict(case=case, rate=rate, cuts=cuts, setup=setup, finalize=finalize, pcm_sha256=digest,
                metrics=metrics, pieces=pieces, buffer=buffer, elapsed=done-started)


def playback_buffer(pushes, durations):
    """Minimum extra delay after the first playable MP4, for sequential ready inputs."""
    render_time = audio_time = buffer = 0.0
    for push, previous_audio in zip(pushes[1:], durations[:-1]):
        render_time += push
        audio_time += previous_audio
        buffer = max(buffer, render_time - audio_time)
    return buffer


def time_reply(avatar, audio, case, directory):
    """Measure real consecutive push returns without pausing for verification or trace I/O."""
    rate, pcm = wavfile.read(audio)
    cuts = pause_cuts(pcm, rate)
    pieces = []
    path = directory / f"{case}_stream.mp4"
    started = time.perf_counter()
    with avatar.speak_stream(path, seed=1) as stream:
        created = time.perf_counter()
        ready = created
        for segment, upcoming in queued_segments(pcm, rate, cuts):
            previous = ready
            piece = stream.push((segment, rate), next_segment=upcoming, final=upcoming is None)
            ready = time.perf_counter()
            pieces.append(dict(duration=piece.duration_s, first_frame=piece.first_frame_s,
                               playable=ready-previous, arrived=ready-started))
    done = time.perf_counter()
    buffer = playback_buffer([p["playable"] for p in pieces], [p["duration"] for p in pieces])
    return dict(case=case, rate=rate, cuts=cuts, setup=created-started, finalize=done-ready,
                elapsed=done-started, pieces=pieces, buffer=buffer, pcm_sha256=inspect_pcm(path, pcm))


def duration_probes(avatar, face, audio, directory):
    rate, pcm = wavfile.read(audio)
    for seconds in (1, 2, 3, 4):
        segment = (pcm[:seconds * rate], rate)
        path = directory / "timing.mp4"
        started = time.perf_counter()
        with avatar.speak_stream(path, seed=1) as stream:
            created = time.perf_counter()
            first = stream.push(segment, next_segment=segment)
            ready = time.perf_counter()
            stream.push(segment, final=True)
            second = time.perf_counter()
        done = time.perf_counter()
        path.unlink()
        yield dict(face=face, seconds=seconds, first_frame=created-started+first.first_frame_s,
                   playable=ready-started, second=second-ready, finalize=done-second,
                   rtf=(done-started)/(2*seconds),
                   buffer=playback_buffer([ready-started, second-ready], [seconds, seconds]))


def main():
    p = argparse.ArgumentParser()
    for name in ("kokoro", "monalisa", "media", "traces", "report"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--duration-probes", action="store_true",
                   help="use two equal sentences of 1, 2, 3 and 4 seconds on each warm avatar")
    p.add_argument("--timing-only", action="store_true", help="run consecutive pushes without trace instrumentation")
    args = p.parse_args()
    if args.duration_probes and args.timing_only:
        p.error("choose one timing mode")
    args.traces.mkdir(parents=True, exist_ok=True)
    args.media.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1] / "examples"
    faces = [*(root/"faces"/f"{k}.jpg" for k in ("face04", "face15", "face06")), args.monalisa]
    with args.report.open("w", buffering=1) as out:
        for face in faces:
            avatar = Avatar(face)
            warm_rate, warm_pcm = wavfile.read(root / "audio" / "english_female_1.wav")
            with avatar.speak_stream() as warm:
                warm.push((warm_pcm[:warm_rate], warm_rate))
            if args.duration_probes:
                for row in duration_probes(avatar, face.stem, root / "audio" / "english_female_1.wav", args.media):
                    print(json.dumps(row), file=out)
                continue
            for audio in [*sorted((root/"audio").glob("*.wav")), args.kokoro]:
                case = f"{face.stem}_{audio.stem}"
                row = time_reply(avatar, audio, case, args.media) if args.timing_only else evaluate(avatar, audio, case, args)
                print(json.dumps(row), file=out)
                print(row["case"], row.get("metrics", row["buffer"]), flush=True)


if __name__ == "__main__":
    main()
