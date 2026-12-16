"""Procedural keypoints for silent photo loops, independent of the speech models."""
import math
import random

import numpy as np

from .ops.motion_stitch import EYE_KEYPOINTS, bin66_to_degree, transform_keypoint


def ambient_keypoints(source, blink_curve, n, fps, seed, *, idle):
    """Return keypoints for frame i; the first and last frames use the source pose."""
    source_kp = transform_keypoint(source)
    # Use only the eyelid channels from the renderer's shipped blink calibration.
    curve = np.zeros_like(blink_curve).reshape(-1, 21, 3)
    curve[:, EYE_KEYPOINTS, :] = blink_curve.reshape(-1, 21, 3)[:, EYE_KEYPOINTS, :]
    # The calibration ends slightly open; taper the tail back to the source exactly.
    tail = min(4, len(curve))
    curve[-tail:] *= np.linspace(1, 0, tail, dtype=curve.dtype)[:, None, None]
    curve = curve.reshape(-1, 63)

    rng = random.Random(seed)
    last_start = n - len(curve) - 1
    start = min(last_start, max(1, round(min(1.5 * fps, last_start / 2) * rng.uniform(0.8, 1.2))))
    blinks = {}
    while start <= last_start:
        blinks.update(enumerate(curve, start))
        start += max(len(curve), round(rng.uniform(2.4, 4.0) * fps))

    duration = n / fps
    cycles = max(1, round(duration / 5))
    strength = min(1.0, duration / 3)
    pose = {k: bin66_to_degree(source[k]) for k in ("pitch", "yaw", "roll")}
    phase = rng.uniform(0, math.tau)

    def frame(i):
        if i == 0 or i == n - 1 or (not idle and i not in blinks):
            return source_kp, source_kp
        driven = dict(source)
        if i in blinks:
            driven["exp"] = source["exp"] + blinks[i]
        if idle:
            u = i / (n - 1)
            angle = math.tau * cycles * u
            envelope = strength * math.sin(math.pi * u) ** 2
            driven["yaw"] = pose["yaw"] + 1.4 * envelope * math.sin(angle + phase)
            driven["pitch"] = pose["pitch"] + 0.8 * envelope * math.sin(angle - phase)
            driven["roll"] = pose["roll"] + 0.5 * envelope * math.cos(angle + phase)
        return source_kp, transform_keypoint(driven)

    return frame
