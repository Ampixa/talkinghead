"""One compositor and one H.264 encoder per stream, with an independent MP4 per push."""
import pickle
import sys
import time
from contextlib import nullcontext
from fractions import Fraction

import av
import numpy as np

from ._compositor import PutBack


class SentenceEncoder:
    def __init__(self, width, height, fps):
        self.width, self.height = width, height
        self.time_base = Fraction(1, fps)
        self.codec = av.CodecContext.create("libx264", "w")
        self.codec.width = width
        self.codec.height = height
        self.codec.pix_fmt = "yuv420p"
        self.codec.time_base = self.time_base
        self.codec.framerate = fps
        self.codec.max_b_frames = 0
        self.codec.options = {"tune": "zerolatency", "preset": "veryfast", "crf": "18"}
        self.codec.thread_count = 4
        self.index = 0
        self.gop = []

    def packets(self, rgb, local_index):
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts = self.index
        if local_index == 0:
            frame.pict_type = av.video.frame.PictureType.I
        packets = self.codec.encode(frame)
        if len(packets) != 1 or packets[0].pts != self.index or (local_index == 0 and not packets[0].is_keyframe):
            raise RuntimeError("sentence encoder failed to produce an independently decodable frame on time")
        self.index += 1
        packet = packets[0]
        if packet.is_keyframe:
            self.gop.clear()
        self.gop.append((bytes(packet), packet.is_keyframe))
        packet.dts = packet.pts = local_index
        packet.duration = 1
        yield packet

    def hold_packets(self, rgb, local_index):
        # Replay the encoded references, hiding every picture except the last
        # with the MP4 edit list. Re-encoding RGB would change decoded pixels.
        if not self.gop:
            raise RuntimeError("no previous picture to hold")
        for index, (data, keyframe) in enumerate(self.gop, 1 - len(self.gop)):
            packet = av.Packet(data)
            packet.is_keyframe = keyframe
            packet.dts = packet.pts = index
            packet.duration, packet.time_base = 1, self.time_base
            yield packet

    def finish(self):
        return ()  # zerolatency libx264 returns one packet for every input frame

    def close(self):
        if self.codec.encode(None):
            raise RuntimeError("unexpected delayed libx264 packets")


def crops(job, decoder):
    if decoder is None:
        yield job
        return
    features, indices = job
    images = decoder.predict(features)
    if len(images) != len(indices):
        raise RuntimeError("Core ML returned the wrong batch size")
    for index, output in zip(indices, images):
        yield index, next(iter(output.values()))[0].astype(np.float16), None


def write_segment(stream, sources, decoder, putback, encoder, last, settings):
    path, pcm, rate, layout, audio_codec, spool, fps, comment = settings
    first = None
    count = 0
    options = {"movflags": "+faststart", "avoid_negative_ts": "disabled", "use_editlist": "1"}
    with (open(spool, "ab") if spool else nullcontext()) as continuous, av.open(path, "w", options=options) as dest:
        dest.metadata["comment"] = comment
        video = dest.add_mux_stream("h264", rate=fps, width=encoder.width, height=encoder.height,
                                    time_base=encoder.time_base)
        def mux(packet):
            if continuous is not None and packet.pts >= 0:
                continuous.write(bytes(packet))
            packet.stream = video
            dest.mux(packet)

        sound = dest.add_stream(audio_codec, rate=rate)
        sound.layout = layout
        # Select 16-bit ALAC explicitly. Its first supported input format is planar 32-bit.
        if audio_codec == "alac":
            sound.format = "s16p"
        while True:
            job = pickle.load(stream)
            if job == "finish":
                break
            jobs = (None,) if job == "hold" else crops(job, decoder)
            for item in jobs:
                if item is not None:
                    index, crop, src = item
                    image, affine = src if src is not None else sources[index]
                    last = putback(image, putback.to_hwc(crop), affine)
                if first is None:
                    first = time.perf_counter()
                encode = encoder.hold_packets if item is None else encoder.packets
                for packet in encode(last, count):
                    mux(packet)
                count += 1
        for packet in encoder.finish():
            mux(packet)
        fmt = {"uint8": "u8", "int16": "s16", "int32": "s32", "float32": "flt", "float64": "dbl"}[pcm.dtype.name]
        for start in range(0, len(pcm), 4096):
            frame = av.AudioFrame.from_ndarray(pcm[start:start + 4096].reshape(1, -1), format=fmt, layout=layout)
            frame.sample_rate = rate
            frame.pts = start
            frame.time_base = Fraction(1, rate)
            for packet in sound.encode(frame):
                dest.mux(packet)
        for packet in sound.encode(None):
            dest.mux(packet)
    print(first, flush=True)
    return last


def main():
    stream = sys.stdin.buffer
    sources, decoder_config = pickle.load(stream)
    decoder = None
    if decoder_config is not None:
        from .renderers import _CoreMLModel
        decoder = _CoreMLModel(*decoder_config)
    putback, encoder, last = PutBack(), None, None
    if sys.platform == "darwin":
        from ._videotoolbox import AppleSentenceEncoder as encoder_type
    else:
        encoder_type = SentenceEncoder
    try:
        while (command := pickle.load(stream)) is not None:
            if command == "reset":
                if encoder is not None:
                    encoder.close()
                encoder = last = None
                sys.stdout.buffer.write(b"ready\n")
                sys.stdout.buffer.flush()
                continue
            size, settings = command
            if encoder is None:
                encoder = encoder_type(*size, settings[-2])
            last = write_segment(stream, sources, decoder, putback, encoder, last, settings)
    finally:
        if encoder is not None:
            encoder.close()


if __name__ == "__main__":
    main()
