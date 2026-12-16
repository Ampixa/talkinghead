import random

import imageio
import numpy as np
import pytest

from ampixa_talkinghead._ambient import ambient_keypoints
from ampixa_talkinghead.avatar import Avatar, FPS
from ampixa_talkinghead.ops.motion_stitch import EYE_KEYPOINTS, transform_keypoint


@pytest.fixture
def portrait():
    rng = np.random.default_rng(2)
    source = {
        "kp": rng.uniform(-0.5, 0.5, (1, 63)).astype(np.float32),
        "exp": rng.uniform(-0.01, 0.01, (1, 63)).astype(np.float32),
        "scale": np.ones((1, 1), np.float32),
        "t": np.zeros((1, 3), np.float32),
        "pitch": rng.normal(size=(1, 66)).astype(np.float32),
        "yaw": np.array([8], np.float32),
        "roll": np.array([-3], np.float32),
    }
    blink = 0.02 * np.sin(np.linspace(0, np.pi, 15, dtype=np.float32))[:, None] * np.ones((1, 63), np.float32)
    return source, blink


def test_blink_changes_only_eyes_and_returns_to_source(portrait):
    source, curve = portrait
    original = {k: v.copy() for k, v in source.items()}
    base = transform_keypoint(source)
    n = FPS  # even the shortest supported clip has a blink
    before = random.getstate()
    plan = ambient_keypoints(source, curve, n, FPS, seed=1, idle=False)
    frames = np.concatenate([plan(i)[1] for i in range(n)])
    assert random.getstate() == before
    assert np.array_equal(frames[[0, -1]], np.repeat(base, 2, axis=0))
    changed = (frames != base).any(axis=(0, 2))
    assert set(np.flatnonzero(changed)) == set(EYE_KEYPOINTS)
    for k in source:
        np.testing.assert_array_equal(source[k], original[k])


def test_idle_moves_head_smoothly_and_seed_is_repeatable(portrait):
    source, curve = portrait
    n = 10 * FPS

    def frames(seed, *, idle):
        plan = ambient_keypoints(source, curve, n, FPS, seed, idle=idle)
        return np.concatenate([plan(i)[1] for i in range(n)])

    idle = frames(1, idle=True)
    np.testing.assert_array_equal(idle, frames(1, idle=True))
    np.testing.assert_array_equal(idle[0], idle[-1])
    np.testing.assert_allclose(idle[[1, -2]], idle[[0, -1]], atol=1e-5, rtol=0)
    blink = frames(1, idle=False)
    assert not np.array_equal(blink, frames(2, idle=False))
    assert not np.array_equal(idle[:, 0], blink[:, 0])  # head motion affects non-eye keypoints


@pytest.mark.parametrize("mode", ["blink", "idle"])
def test_silent_video_encoding(mode, portrait, tmp_path):
    source, curve = portrait

    class Renderer:
        batch, attempts, backend = 4, [], "test"

        def __call__(self, features, kp_s, kp_d):
            return np.zeros((len(features), 3, 512, 512), dtype=np.float32)

    avatar = Avatar.__new__(Avatar)  # no detector or model weights in this test
    avatar.kw = {"delta_eye_arr": curve}
    avatar._render = Renderer()
    avatar.info = {
        "is_image_flag": True, "x_s_info_lst": [source], "f_s_lst": [None],
        "img_rgb_lst": [np.zeros((32, 32, 3), dtype=np.uint8)],
        "M_c2o_lst": [np.array([[1 / 16, 0, 0], [0, 1 / 16, 0]], dtype=np.float32)],
    }
    out = tmp_path / "clips" / f"{mode}.mp4"
    assert getattr(avatar, mode)(out, duration=1.01) == out
    assert avatar.last_stats["frames"] == 26
    with imageio.get_reader(out, "ffmpeg") as video:
        assert video.get_meta_data()["fps"] == FPS
        assert not video.get_meta_data().get("audio_codec")
        assert video.count_frames() == 26


@pytest.mark.parametrize("duration", [0, 0.99, float("inf"), float("nan")])
def test_rejects_invalid_duration(duration):
    avatar = Avatar.__new__(Avatar)
    avatar.info = {"is_image_flag": True}
    with pytest.raises(ValueError, match="duration"):
        avatar.blink("out.mp4", duration)


def test_rejects_video_source():
    avatar = Avatar.__new__(Avatar)
    avatar.info = {"is_image_flag": False}
    with pytest.raises(ValueError, match="photo source"):
        avatar.idle("out.mp4")
