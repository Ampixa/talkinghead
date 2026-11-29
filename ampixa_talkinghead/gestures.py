"""Head gestures added on top of the speech-driven pose: scripted (nod, shake, tilt, look_*) or automatic from prosody."""
import math
import random

import librosa
import numpy as np


GESTURES = {  # type -> (angle, oscillations): added on top of the speech-driven pose, smooth start/end
    "nod": ("pitch", 1.0), "double_nod": ("pitch", 2.0), "shake": ("yaw", 1.5),
    "tilt": ("roll", 0.5), "look_left": ("yaw", 0.5), "look_right": ("yaw", 0.5), "look_up": ("pitch", 0.5),
}


def gesture_offsets(spec, n, fps=25, *, first_frame=0):
    """list of {"t": seconds, "type": GESTURES key, "dur": seconds, "amp": degrees} ->
    per-frame {"delta_pitch"/"delta_yaw"/"delta_roll": deg}. Oscillating types (nod, shake) are sines under a Hann
    envelope; one-way types (tilt, look_*) are a Hann bump (go there and come back). Frames without gestures get {}."""
    out = [dict() for _ in range(n)]
    for g in spec:
        if g["type"] not in GESTURES:
            raise ValueError(f"unknown gesture {g['type']!r}; known: {sorted(GESTURES)}")
        ang, osc = GESTURES[g["type"]]
        s0, m = int(round(g["t"] * fps)), max(2, int(round(g.get("dur", 0.8) * fps)))
        amp = g.get("amp", 8.0) * (-1 if g["type"] in ("look_left", "look_up") else 1)
        for j in range(m):
            i = s0 + j - first_frame
            if not 0 <= i < n:
                continue
            u = j / (m - 1)
            env = 0.5 - 0.5 * math.cos(2 * math.pi * u)
            val = amp * env * (math.sin(2 * math.pi * osc * u) if osc >= 1 else 1.0)
            out[i][f"delta_{ang}"] = out[i].get(f"delta_{ang}", 0.0) + val
    return out


def auto_gestures(wav, strength=1.0, seed=0):
    """Speech-prosody gestures (no model): small nods on emphasised syllables, a tilt / glance at phrase ends.
    Emphasis = local maxima of the 25 fps RMS envelope (dB) that stand >= 6 dB above the clip median, >= 1.2 s apart;
    every other one gets a nod (alternating keeps it from looking metronomic). Phrase end = speech followed by >= 0.3 s
    below the speech floor. Amplitudes in degrees x strength, jittered by a seeded RNG. Returns a gesture list."""
    y, sr = librosa.load(wav, sr=16000)
    return _prosody_gestures(y, strength, random.Random(seed))


def _prosody_gestures(y, strength, rng):
    hop = 16000 // 25
    db = librosa.amplitude_to_db(librosa.feature.rms(y=y, frame_length=2 * hop, hop_length=hop)[0], ref=np.max)
    speech = db > np.median(db) - 3
    out, last = [], -10.0
    peaks = [i for i in range(2, len(db) - 2) if db[i] == db[i - 2:i + 3].max() and db[i] > np.median(db) + 6]
    for k, i in enumerate(sorted(peaks, key=lambda i: -db[i])):
        t = i / 25
        if all(abs(t - g["t"] - 0.15) >= 1.2 for g in out) and k % 2 == 0:
            out.append({"t": max(0.0, t - 0.15), "type": "nod", "dur": rng.uniform(0.45, 0.6), "amp": strength * rng.uniform(2.5, 4.5)})
    run = 0
    for i in range(len(db)):
        run = run + 1 if not speech[i] else 0
        if run == 8 and i > 25 and speech[max(0, i - 20):i - 7].mean() > 0.6 and i / 25 - last > 2.5:
            last = i / 25
            out.append({"t": max(0.0, last - 0.5), "type": rng.choice(["tilt", "look_left", "look_right", "nod"]),
                        "dur": rng.uniform(0.8, 1.1), "amp": strength * rng.uniform(2.0, 4.0)})
    return sorted(out, key=lambda g: g["t"])
