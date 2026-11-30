"""Exercise the public stream lifecycle and real muxer without model weights."""
import io
import itertools
import random
import subprocess
import threading
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
import pytest
from scipy.io import wavfile

from ampixa_talkinghead import Avatar
from ampixa_talkinghead.gestures import gesture_offsets
from ampixa_talkinghead.ops.motion_stitch import _stream_blinks
from ampixa_talkinghead import sentence_stream


class SyntheticMotion:
    seq_frames = 80

    def __init__(self, avatar):
        self.avatar = avatar

    def setup(self, sampling_timesteps):
        assert sampling_timesteps == 1

    def __call__(self, kp, cond, steps):
        return self.avatar._noise() * .001 + cond[:, :, :1] + kp[:, None, :] * .01


@pytest.fixture
def avatar():
    av = Avatar.__new__(Avatar)
    av._render_lock = threading.RLock()
    av._noise = None
    av._motion = SyntheticMotion(av)
    src = {k: np.zeros((1, d), np.float32) for k, d in
           (("scale", 1), ("pitch", 66), ("yaw", 66), ("roll", 66), ("t", 3), ("exp", 63), ("kp", 63))}
    img = np.full((32, 32, 3), 150, np.uint8)
    av.info = dict(is_image_flag=True, img_rgb_lst=[img], M_c2o_lst=[np.eye(2, 3, dtype=np.float32)],
                   f_s_lst=[np.zeros(1)], x_s_info_lst=[src])
    ch = dict(x_s_info_lst=[src], eye_open_lst=[np.zeros((1, 2))], eye_ball_lst=[np.zeros((1, 6))],
              sc=src["kp"].ravel())
    av.kw = dict(emo=0, eye_f0_mode=False, ch_info=ch, overlap_v2=10, fix_kp_cond=0,
                 fix_kp_cond_dim=None, v_min_max_for_clip=None, smo_k_d=3)
    av._audio_features = lambda wav, n: np.resize(wav[::640], (n, 1)).astype(np.float32)
    av._ensure_renderer = lambda: None
    av._motion_stitch = lambda *args: SimpleNamespace()
    return av


@pytest.fixture
def cheap_images(monkeypatch):
    def images(self, motion, controls):
        for _ in motion:
            self.writer.composite(0, np.zeros((3, 512, 512), dtype=np.float16))
    monkeypatch.setattr(sentence_stream.SentenceStream, "_render_crops", images)


def pcm_bytes(path, fmt, *options):
    return subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
                                    "-map", "0:a", *options, "-f", fmt, "-"])


def check_label(path):
    meta = subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
                                    "-f", "ffmetadata", "-"], text=True)
    assert "comment=AI-generated video" in meta


def test_public_api_keeps_native_pcm_and_global_frame_clock(avatar, cheap_images, tmp_path):
    rate = 24000
    pcm = np.random.default_rng(7).integers(-32768, 32768, size=(9801, 2), dtype=np.int16)
    slices = np.split(pcm, (2103, 2104, 8000))
    out = tmp_path / "joined.mp4"
    with avatar.speak_stream(out) as stream:
        total = frames = 0
        for j, segment in enumerate(slices):
            wav = tmp_path / "input.wav"
            wavfile.write(wav, rate, segment)
            piece = stream.push(wav if j % 2 == 0 else (segment, rate))
            path = tmp_path / "piece.mp4"
            path.write_bytes(piece.mp4)
            check_label(path)
            assert pcm_bytes(path, "s16le") == segment.tobytes()
            assert piece.first_frame == frames
            frames += piece.frame_count
            total += len(segment)
            assert frames == (total * 25 + rate - 1) // rate
    assert not stream.dir.exists()
    check_label(out)
    assert pcm_bytes(out, "s16le") == pcm.tobytes()
    with pytest.raises(RuntimeError, match="closed"):
        stream.push(slices[0])


@pytest.mark.parametrize("channels", [3, 7, 8])
@pytest.mark.parametrize(("dtype", "fmt"), [(np.int16, "s16le"), (np.uint8, "u8")])
def test_multichannel_piece_and_join_preserve_sample_order(avatar, cheap_images, tmp_path, channels, dtype, fmt):
    rng = np.random.default_rng(7)
    limits = np.iinfo(dtype)
    pcm = rng.integers(limits.min, limits.max, size=(2501, channels), endpoint=True, dtype=dtype)
    out = tmp_path / "joined.mp4"
    with avatar.speak_stream(out) as stream:
        for samples in np.split(pcm, [937]):
            piece = stream.push((samples, 24000))
            path = tmp_path / "piece.mp4"
            path.write_bytes(piece.mp4)
            assert pcm_bytes(path, fmt) == samples.tobytes()
    assert pcm_bytes(out, fmt) == pcm.tobytes()


@pytest.mark.parametrize(("layout", "channels"), [("3.0", 3), ("quad", 4)])
def test_wav_speaker_positions_survive_playback_downmix(avatar, cheap_images, tmp_path, layout, channels):
    rate = 24000
    pcm = np.zeros((2112, channels), dtype="<i2")
    pcm[:, 2] = np.arange(len(pcm)) % 512 * 32
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    wav, out = tmp_path / "input.wav", tmp_path / "joined.mp4"
    subprocess.run([ff, "-v", "error", "-f", "s16le", "-ar", str(rate), "-ch_layout", layout,
                    "-i", "pipe:0", "-c:a", "pcm_s16le", str(wav)], input=pcm.tobytes(), check=True)
    stereo = pcm_bytes(wav, "s16le", "-ac", "2")
    assert any(stereo)
    with avatar.speak_stream(out) as stream:
        for source in (wav.read_bytes(), io.BytesIO(wav.read_bytes()), wav):
            piece = stream.push(source)
            path = tmp_path / "piece.mp4"
            path.write_bytes(piece.mp4)
            assert pcm_bytes(path, "s16le") == pcm.tobytes()
            assert pcm_bytes(path, "s16le", "-ac", "2") == stereo
    assert pcm_bytes(out, "s16le", "-ac", "2") == stereo * 3


def test_invalid_input_retry_and_abort(avatar, cheap_images, tmp_path):
    out = tmp_path / "existing.mp4"
    out.write_bytes(b"original")
    with pytest.raises(RuntimeError, match="caller aborted"):
        with avatar.speak_stream(out) as stream:
            for invalid in (b"x", [], np.asarray([np.nan]), (np.ones(3), 0)):
                with pytest.raises((ValueError, TypeError)):
                    stream.push(invalid)
            stream.push(bytes(1280))
            with pytest.raises(ValueError, match="format changed"):
                stream.push(np.zeros(640, np.float32))
            raise RuntimeError("caller aborted")
    assert out.read_bytes() == b"original"
    assert not stream.dir.exists()


def test_motion_uses_global_windows_and_bounded_history(avatar):
    pcm = np.random.default_rng(9).uniform(-1, 1, size=640 * 380).astype(np.float32)
    motion = sentence_stream._SentenceMotion(avatar, None, 1)
    # First push, including the partial last window, matches the file model exactly.
    n = 105
    actual, _ = motion.advance(pcm[:640*n], 16000, n)
    rng = np.random.default_rng(1)
    avatar._noise = lambda: rng.standard_normal((1, 80, 265), dtype=np.float32)
    expected = avatar._motion_seq(avatar._audio_features(pcm[:640*n], n), 0)
    for a, b in zip(actual, expected):
        for k in b:
            np.testing.assert_array_equal(a[k], b[k])
    for end in (167, 235, 310, 380):
        result, _ = motion.advance(pcm[640*n:640*end], 16000, end)
        assert len(result) == end - n
        n = end
    assert motion.driver.clip_idx == motion.next_window // 70
    assert motion.overlap.shape[1] == 13
    assert len(motion.history) < len(pcm) // 2


def test_blink_and_scripted_gesture_span_sentence_boundary():
    blinks = _stream_blinks(9, 0, random.Random(1))
    reference = list(itertools.islice(_stream_blinks(9, 0, random.Random(1)), 3120))
    seam = reference.index(3)
    chunks = [list(itertools.islice(blinks, n)) for n in (seam, 1, 3000, 119-seam)]
    assert sum(chunks, []) == reference
    assert chunks[1] == [3]
    spec = [{"t": 0.8, "type": "nod", "dur": 1.2}]
    assert (gesture_offsets(spec, 25) + gesture_offsets(spec, 25, first_frame=25)
            == gesture_offsets(spec, 50))


def test_float_pcm_keeps_every_bit(avatar, cheap_images, tmp_path):
    pcm = np.random.default_rng(1).uniform(-1, 1, size=1000).astype(np.float32)
    with avatar.speak_stream() as stream:
        piece = stream.push(pcm)
    path = tmp_path / "float.mp4"
    path.write_bytes(piece.mp4)
    assert pcm_bytes(path, "f32le") == pcm.tobytes()


def test_encoder_failure_propagates_and_preserves_destination(avatar, cheap_images, tmp_path, monkeypatch):
    out = tmp_path / "existing.mp4"
    out.write_bytes(b"original")
    stream = avatar.speak_stream(out)
    monkeypatch.setattr(stream, "_segment_settings", lambda *args: ((0, 0), ()))
    with pytest.raises(RuntimeError, match="compositor"):
        stream.push(bytes(1280))
    assert stream.closed and not stream.dir.exists()
    assert out.read_bytes() == b"original"


def test_abandoned_stream_reaps_writer(avatar, cheap_images):
    import gc
    import weakref

    stream = avatar.speak_stream()
    stream.push(bytes(1280))
    proc, directory = stream.writer.proc, stream.dir
    ref = weakref.ref(stream)
    del stream
    gc.collect()
    assert ref() is None
    assert proc.poll() is not None
    assert not directory.exists()


@pytest.mark.parametrize("rate", [8000, 22050, 24000, 44100, 48000])
def test_model_resampling_matches_file_path(rate):
    import librosa

    y = np.random.default_rng(1).uniform(-1, 1, 2137).astype(np.float32)
    actual = sentence_stream._model_audio(y, rate)
    expected = librosa.resample(y, orig_sr=rate, target_sr=16000)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("auto", [False, True])
def test_public_push_carries_blinks_gestures_and_relative_pose(avatar, monkeypatch, auto):
    from ampixa_talkinghead.ops import motion_stitch

    src = avatar.info["x_s_info_lst"][0]
    src["scale"][:] = 1
    avatar.kw.update(N_d=-1, use_d_keys=None, relative_d=True, drive_eye=True,
                     delta_eye_arr=np.repeat(np.arange(5, dtype=np.float32)[:, None], 63, axis=1),
                     delta_eye_open_n=4, fade_out_keys=("exp",), fade_type="d0", flag_stitching=False,
                     overall_ctrl_info={})
    del avatar._motion_stitch
    avatar._stitch = None

    class Renderer:
        batch = 4

        def __call__(self, app, x, y):
            return np.zeros((len(app), 3, 8, 8), np.float32)

    avatar._render = Renderer()
    events = [{"t": .08, "type": "nod", "dur": .40, "amp": 3}]
    if auto:
        generated = iter([events, []])
        monkeypatch.setattr(sentence_stream, "_prosody_gestures", lambda *a: next(generated))

    blink, offsets = [], []
    fix = motion_stitch._fix_exp_for_x_d_info_v2
    ctrl = motion_stitch.ctrl_motion

    def capture_eye(d, s, delta, *masks):
        blink.append(delta.flat[0])
        return fix(d, s, delta, *masks)

    def capture_control(d, **kwargs):
        offsets.append({k: v for k, v in kwargs.items() if k.startswith("delta_")})
        return ctrl(d, **kwargs)

    monkeypatch.setattr(motion_stitch, "_fix_exp_for_x_d_info_v2", capture_eye)
    monkeypatch.setattr(motion_stitch, "ctrl_motion", capture_control)
    with avatar.speak_stream(gestures="auto" if auto else events) as stream:
        stream.push(bytes(6 * 640 * 2))
        pose_at_start = stream.stitch.d0
        stream.push(bytes(7 * 640 * 2))
        assert stream.stitch.d0 is pose_at_start
        assert stream.stitch.idx == 13
    assert blink[4:9] == [0, 1, 2, 3, 4]  # seam falls between the second and third blink samples
    assert offsets == gesture_offsets(events, 13)


def test_in_memory_wav_and_explicit_raw_bytes():
    pcm = np.array([[0, 1], [32767, -32768]], dtype=np.int16)
    buffer = io.BytesIO()
    wavfile.write(buffer, 24000, pcm)
    for wav in (buffer.getvalue(), memoryview(buffer.getvalue()), io.BytesIO(buffer.getvalue())):
        samples, rate, _, _ = sentence_stream._read_audio(wav)
        assert rate == 24000
        np.testing.assert_array_equal(samples, pcm)
    raw, rate, _, _ = sentence_stream._read_audio((buffer.getvalue(), 16000))
    assert rate == 16000 and len(raw) == len(buffer.getvalue()) // 2


def test_hung_encoder_times_out_without_overwriting_output(avatar, cheap_images, tmp_path):
    import os
    import signal
    import time

    if not hasattr(signal, "SIGSTOP"):
        pytest.skip("this fault injection requires POSIX SIGSTOP")
    out = tmp_path / "existing.mp4"
    out.write_bytes(b"existing")
    with avatar.speak_stream(out, timeout=3) as stream:
        stream.push(bytes(1280))
        proc = stream.writer.proc
        os.kill(proc.pid, signal.SIGSTOP)
        started = time.monotonic()
        with pytest.raises(TimeoutError, match="compositor"):
            stream.push(bytes(640 * 20 * 2))
        assert time.monotonic() - started < 8
        assert proc.poll() is not None and stream.closed
    assert out.read_bytes() == b"existing"


@pytest.mark.parametrize(("cut", "blend"), [(22, 0.0), (23, 0.25)])
def test_preview_changes_motion_without_advancing_clocks(avatar, cut, blend):
    rng = np.random.default_rng(9)
    audio = rng.uniform(-1, 1, 80 * 640).astype(np.float32)
    boundary = cut * 640
    model = sentence_stream._SentenceMotion(avatar, None, 1)
    actual, _ = model.advance(audio[:boundary], 16000, cut, audio[boundary:])
    whole, _ = sentence_stream._SentenceMotion(avatar, None, 1).advance(audio, 16000, 80)
    for frame, reference in zip(actual[:-1], whole):
        for key in frame:
            np.testing.assert_array_equal(frame[key], reference[key])
    for key in actual[-1]:
        expected = (1 - blend) * whole[cut - 1][key] + blend * whole[cut][key]
        np.testing.assert_allclose(actual[-1][key], expected, atol=2e-7)
    assert model.frames == cut
    np.testing.assert_array_equal(model.history, audio[:boundary])
    following, _ = model.advance(audio[boundary:], 16000, 80)
    for key in following[0]:
        expected = (1 - blend) * whole[cut][key] + blend * whole[cut - 1][key]
        np.testing.assert_allclose(following[0][key], expected, atol=2e-7)


def test_preview_is_not_consumed_or_muxed(avatar, cheap_images, tmp_path):
    later = io.BytesIO()
    wavfile.write(later, 16000, np.full(640, 200, np.int16))
    later.seek(0)
    with avatar.speak_stream() as stream:
        first = stream.push(bytes(1280), next_segment=later)
        assert later.tell() == 0
        second = stream.push(later)
    for index, piece in enumerate((first, second)):
        path = tmp_path / f"{index}.mp4"
        path.write_bytes(piece.mp4)
        np.testing.assert_array_equal(np.frombuffer(pcm_bytes(path, "s16le"), dtype="<i2"),
                                      np.full(640, index * 200, np.int16))


def test_push_lock_timeout_leaves_stream_reusable(avatar, cheap_images):
    entered, release = threading.Event(), threading.Event()

    def hold():
        with avatar._render_lock:
            entered.set()
            release.wait(timeout=10)

    with avatar.speak_stream(timeout=10) as stream:
        stream.push(bytes(1280))
        stream.timeout = 0.1
        worker = threading.Thread(target=hold)
        worker.start()
        try:
            assert entered.wait(timeout=2)
            with pytest.raises(TimeoutError, match="render lock"):
                stream.push(bytes(1280))
            assert stream.samples == 640 and not stream.closed
        finally:
            release.set()
            worker.join(timeout=2)
        stream.timeout = 10
        assert stream.push(bytes(1280)).frame_count == 1


def test_warm_avatar_reuses_and_releases_idle_compositor(avatar, cheap_images, tmp_path):
    with avatar.speak_stream() as first:
        piece = first.push(bytes(2560))
        writer = first.writer
    with avatar.speak_stream() as second:
        repeat = second.push(bytes(2560))
        assert second.writer is writer
    # Hardware H.264 can carry session-specific SEI metadata. Compare the
    # actual decoded video and sound produced by the two fresh reply encoders.
    decoded = []
    for i, output in enumerate((piece, repeat)):
        path = tmp_path / f"reply-{i}.mp4"
        path.write_bytes(output.mp4)
        video = subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
                                         "-map", "0:v", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
        decoded.append((video, pcm_bytes(path, "s16le"), output.frame_count))
    assert decoded[0] == decoded[1]
    avatar.close_stream_worker()
    assert writer.proc.poll() is not None
    avatar.close_stream_worker()


def test_reset_failure_preserves_existing_join(avatar, cheap_images, tmp_path, monkeypatch):
    out = tmp_path / "existing.mp4"
    out.write_bytes(b"original")
    stream = avatar.speak_stream(out)
    stream.push(bytes(1280))
    proc = stream.writer.proc

    def failed_reset():
        raise TimeoutError("reset timed out")

    monkeypatch.setattr(stream.writer, "reset", failed_reset)
    with pytest.raises(TimeoutError, match="reset timed out"):
        stream.end()
    assert stream.closed and proc.poll() is not None
    assert out.read_bytes() == b"original"


def test_piece_decode_matches_continuous_video_across_nonkeyframe_cuts(avatar, monkeypatch, tmp_path):
    avatar.info["M_c2o_lst"][0] *= 32 / 512

    def changing_crops(stream, motion, controls):
        for i in range(len(motion)):
            level = ((stream.frames + i) * 23 % 255) / 255
            stream.writer.composite(0, np.full((3, 512, 512), level, np.float16))

    def decode(path):
        raw = subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
                                       "-map", "0:v", "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
                                       "-f", "rawvideo", "-"])
        return np.frombuffer(raw, np.uint8).reshape(-1, 32, 32, 3)

    monkeypatch.setattr(sentence_stream.SentenceStream, "_render_crops", changing_crops)
    out = tmp_path / "joined.mp4"
    visible = []
    with avatar.speak_stream(out) as stream:
        for i, samples in enumerate((5 * 640 - 2, 1, 14 * 640, 3 * 640)):
            piece = stream.push(np.zeros(samples, np.int16))
            path = tmp_path / f"piece-{i}.mp4"
            path.write_bytes(piece.mp4)
            frames = decode(path)
            assert len(frames) == max(1, piece.frame_count)
            if piece.frame_count:
                visible.extend(frames)
            else:
                np.testing.assert_array_equal(frames[0], visible[-1])
    joined = decode(out)
    np.testing.assert_array_equal(joined, visible)
    assert not np.array_equal(joined[0], joined[1])


def test_neural_engine_decoder_overlap_sees_through_renderer_chain(avatar):
    from ampixa_talkinghead.renderers import CoreMLRenderer, _RendererChain
    native = CoreMLRenderer.__new__(CoreMLRenderer)
    native.decoder_units = "CPU_AND_NE"
    chain = _RendererChain.__new__(_RendererChain)
    chain.active = native
    avatar._render = chain
    stream = avatar.speak_stream()
    try:
        assert stream.decoder_worker
    finally:
        stream.close()
