"""No weights needed: python -m pytest tests (or python tests/test_basics.py)."""
import cv2
import numpy as np

from ampixa_talkinghead._compositor import PutBack
from ampixa_talkinghead.gestures import gesture_offsets
from ampixa_talkinghead.ops.get_mask import get_mask
from ampixa_talkinghead.streaming import StreamSession


def test_putback_matches_full_frame_blend():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, (720, 600, 3), dtype=np.uint8)
    render = rng.uniform(0, 255, (512, 512, 3)).astype(np.float32)
    a = np.deg2rad(7)
    M = np.array([[0.6 * np.cos(a), -0.6 * np.sin(a), 120.3], [0.6 * np.sin(a), 0.6 * np.cos(a), 90.7]], dtype=np.float32)
    mask = cv2.warpAffine(get_mask(512, 512)[:, :, 0], M, (600, 720), flags=cv2.INTER_LINEAR).clip(0, 1)[..., None]
    warped = cv2.warpAffine(render, M, (600, 720), flags=cv2.INTER_LINEAR)
    ref = np.clip(mask * warped + (1 - mask) * frame, 0, 255).astype(np.uint8)
    got = PutBack()(frame, render, M)
    assert np.abs(got.astype(int) - ref.astype(int)).max() <= 1


def test_gestures():
    g = gesture_offsets([{"t": 1.0, "type": "nod", "dur": 0.8, "amp": 8}], 100)
    assert len(g) == 100 and not g[0] and "delta_pitch" in g[30]


def test_stream_pcm_validation():
    got = StreamSession._convert_pcm(np.array([-32768, 0, 32767], dtype=np.int16))
    np.testing.assert_allclose(got, [-1.0, 0.0, 32767 / 32768])
    np.testing.assert_allclose(StreamSession._convert_pcm(b"\x00\x80\xff\x7f"), got[[0, 2]])
    with np.testing.assert_raises_regex(ValueError, "even"):
        StreamSession._convert_pcm(b"x")
    with np.testing.assert_raises_regex(ValueError, "mono"):
        StreamSession._convert_pcm(np.zeros((2, 2), dtype=np.float32))
    with np.testing.assert_raises_regex(ValueError, r"\[-1, 1\]"):
        StreamSession._convert_pcm(np.array([1.1], dtype=np.float32))


if __name__ == "__main__":
    test_putback_matches_full_frame_blend()
    test_gestures()
    print("ok")
