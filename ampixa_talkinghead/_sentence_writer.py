"""Paste back and encode sentences while the parent runs the next inference batch."""
import pickle
import subprocess
import sys
import tempfile
import time

from ._compositor import PutBack


def write_segment(stream, sources, putback, last, command):
    first = None
    with tempfile.TemporaryFile() as errors, subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as proc:
        try:
            while True:
                job = pickle.load(stream)
                if job is None:
                    proc.kill()
                    return None  # Popen context waits for the encoder
                if job == "finish":
                    break
                if job != "hold":
                    index, crop, src = job
                    image, affine = src if src is not None else sources[index]
                    last = putback(image, putback.to_hwc(crop), affine)
                if first is None:
                    first = time.perf_counter()
                proc.stdin.write(memoryview(last))
            proc.stdin.close()
        except BrokenPipeError:
            proc.wait()
            errors.seek(0)
            raise RuntimeError(f"encoder closed its input: {errors.read().decode(errors='replace')}")
        except BaseException:
            proc.kill()
            raise
        if proc.wait():
            errors.seek(0)
            raise RuntimeError(f"encoder failed: {errors.read().decode(errors='replace')}")
    print(first, flush=True)
    return last


def main():
    stream = sys.stdin.buffer
    sources = pickle.load(stream)
    putback, last = PutBack(), None
    while (command := pickle.load(stream)) is not None:
        last = write_segment(stream, sources, putback, last, command)
        if last is None:
            return


if __name__ == "__main__":
    main()
