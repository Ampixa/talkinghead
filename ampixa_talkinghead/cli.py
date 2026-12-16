"""Render a speaking, blinking, or idle avatar with the installed package."""
import argparse
import logging
import math
import shutil
import sys
import time
from contextlib import ExitStack, contextmanager
from importlib.resources import as_file, files
from pathlib import Path
from tempfile import mkdtemp

from . import __version__


@contextmanager
def _render_directory(parent):
    path = Path(mkdtemp(dir=parent))
    completed = False
    try:
        yield path
        completed = True
    finally:
        # On Windows an exiting ffmpeg process can briefly retain the intermediate MP4.
        # Keep the render exception visible if cleanup also fails.
        for attempt in range(21):
            try:
                shutil.rmtree(path)
                break
            except OSError as exc:
                if getattr(exc, "winerror", None) == 32 and attempt < 20:
                    time.sleep(0.1)
                    continue
                if completed:
                    raise
                logging.getLogger(__name__).warning("Could not remove %s: %s", path, exc)
                break


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, prog="talkinghead")
    parser.add_argument("photo", type=Path, nargs="?", help="front-facing photo with a closed mouth")
    parser.add_argument("audio", type=Path, nargs="?", help="speech recording")
    parser.add_argument("--example", action="store_true", help="use the bundled portrait (and speech in speak mode)")
    parser.add_argument("--mode", choices=("speak", "blink", "idle"), default="speak", help="animation mode (default: speak)")
    parser.add_argument("--duration", type=float, help="blink/idle duration in seconds, at least 1 (default: 4)")
    parser.add_argument("-o", "--output", type=Path, default=Path("out.mp4"), help="output MP4 (default: out.mp4)")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)
    if args.example and (args.photo or args.audio):
        parser.error("--example supplies the inputs; omit the photo and audio paths")
    speaking = args.mode == "speak"
    if speaking:
        if not args.example and (args.photo is None or args.audio is None):
            parser.error("provide a photo and a speech recording, or use --example")
        if args.duration is not None:
            parser.error("--duration is only for blink and idle modes")
    else:
        if not args.example and args.photo is None:
            parser.error("provide a photo or use --example")
        if args.audio is not None:
            parser.error("omit the audio path in blink and idle modes")
        if args.duration is not None and (not math.isfinite(args.duration) or args.duration < 1.0):
            parser.error("--duration must be a finite number of seconds, at least 1")
    if args.output.suffix.lower() != ".mp4":
        parser.error("use an .mp4 output filename")

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        with ExitStack() as stack:
            photo, audio = args.photo, args.audio
            if args.example:
                assets = files("ampixa_talkinghead.web").joinpath("examples")
                photo = stack.enter_context(as_file(assets.joinpath("face15.jpg")))
                if speaking:
                    audio = stack.enter_context(as_file(assets.joinpath("english_female_2.wav")))
            for path in (photo, audio):
                if path is None:
                    continue
                if not path.is_file():
                    parser.error(f"input file does not exist: {path}")
                if path.resolve() == args.output.resolve():
                    parser.error("output must be a different file from either input")

            from . import Avatar

            args.output.parent.mkdir(parents=True, exist_ok=True)
            temp = stack.enter_context(_render_directory(args.output.parent))
            detail = f"with {audio.name}" if speaking else f"in {args.mode} mode"
            print(f"Rendering {photo.name} {detail}...", file=sys.stderr, flush=True)
            avatar = Avatar(photo)
            if speaking:
                video = avatar.speak(audio, temp / "render.mp4")
            else:
                kwargs = {} if args.duration is None else {"duration": args.duration}
                video = getattr(avatar, args.mode)(temp / "render.mp4", **kwargs)
            video.replace(args.output)
            stats = avatar.last_stats
            print(f"{args.output} ({stats['frames']} frames, {stats['backend']}, "
                  f"{stats['ms_per_frame']} ms/frame)")
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"talkinghead: {exc}\n")
    return 0
