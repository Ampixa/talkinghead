from pathlib import Path

import pytest

import ampixa_talkinghead
from ampixa_talkinghead.cli import main


def test_example_uses_packaged_inputs(tmp_path, monkeypatch):
    class Avatar:
        def __init__(self, photo):
            assert photo.name == "face15.jpg" and photo.is_file()

        def speak(self, audio, out):
            assert audio.name == "english_female_2.wav" and audio.is_file()
            out.write_bytes(b"completed")
            self.last_stats = {"frames": 215, "backend": "test", "ms_per_frame": 1}
            return out

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ampixa_talkinghead, "Avatar", Avatar)
    assert main(["--example", "-o", "demo.mp4"]) == 0
    assert Path("demo.mp4").read_bytes() == b"completed"


@pytest.mark.parametrize("mode", ["blink", "idle"])
def test_silent_mode_uses_photo_without_audio(mode, tmp_path, monkeypatch):
    class Avatar:
        last_stats = {"frames": 50, "backend": "test", "ms_per_frame": 1}

        def __init__(self, photo):
            assert photo.name == "face15.jpg" and photo.is_file()

    def render(self, out, *, duration):
        assert duration == 2
        out.write_bytes(b"silent")
        return out

    monkeypatch.setattr(Avatar, mode, render, raising=False)
    monkeypatch.setattr(ampixa_talkinghead, "Avatar", Avatar)
    out = tmp_path / "silent.mp4"
    assert main(["--example", "--mode", mode, "--duration", "2", "-o", str(out)]) == 0
    assert out.read_bytes() == b"silent"


@pytest.mark.parametrize("args", [
    ["photo.jpg", "voice.wav", "--mode", "blink"],
    ["--example", "--mode", "idle", "--duration", "nan"],
    ["--example", "--duration", "2"],
])
def test_cli_rejects_conflicting_mode_options(args):
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2


def test_render_failure_preserves_existing_output(tmp_path, monkeypatch):
    class Avatar:
        def __init__(self, photo):
            pass

        def speak(self, audio, out):
            out.write_bytes(b"incomplete")
            raise RuntimeError("encoder failed")

    monkeypatch.setattr(ampixa_talkinghead, "Avatar", Avatar)
    out = tmp_path / "demo.mp4"
    out.write_bytes(b"original")
    with pytest.raises(SystemExit) as error:
        main(["--example", "-o", str(out)])
    assert error.value.code == 1
    assert out.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [out]


def test_render_directory_retries_windows_encoder_lock(tmp_path, monkeypatch):
    from ampixa_talkinghead import cli

    cleanup = cli.shutil.rmtree
    calls = []

    def delayed_close(path):
        calls.append(path)
        if len(calls) == 1:
            locked = PermissionError("encoder still owns the output")
            locked.winerror = 32
            raise locked
        cleanup(path)

    monkeypatch.setattr(cli.shutil, "rmtree", delayed_close)
    with pytest.raises(RuntimeError, match="original render failure"):
        with cli._render_directory(tmp_path) as scratch:
            raise RuntimeError("original render failure")
    assert calls == [scratch, scratch]
    assert not scratch.exists()


def test_cleanup_failure_keeps_original_render_error(tmp_path, monkeypatch, caplog):
    from ampixa_talkinghead import cli

    def denied(path):
        raise PermissionError("cleanup denied")

    monkeypatch.setattr(cli.shutil, "rmtree", denied)
    with pytest.raises(RuntimeError, match="original render failure"):
        with cli._render_directory(tmp_path):
            raise RuntimeError("original render failure")
    assert "cleanup denied" in caplog.text
