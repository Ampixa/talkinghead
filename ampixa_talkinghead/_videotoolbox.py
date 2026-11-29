"""A persistent Apple H.264 compression session with a real per-piece drain."""
from collections import deque
from fractions import Fraction

import av
import CoreMedia as cm
import numpy as np
import objc
import Quartz as cv
import VideoToolbox as vt


# PyObjC 12 describes the session as an opaque pointer in Create/Encode and
# a CFTypeRef in SetProperty. Register Apple's type ID so both APIs share
# the same managed object and Core Foundation lifetime.
_GOP = 12  # Match the whole-file FFmpeg encoder.

objc.registerCFSignature("VTCompressionSessionRef", b"^{OpaqueVTCompressionSession=}",
                         vt.VTCompressionSessionGetTypeID())


def _check(status, operation):
    if status:
        raise RuntimeError(f"VideoToolbox {operation} failed (OSStatus {status})")


def _units(data, offset, width, count=None):
    """Read AVCC length-prefixed NAL units. Return the units and next offset."""
    units = []
    while offset < len(data) and (count is None or len(units) < count):
        size = int.from_bytes(data[offset:offset+width], "big")
        offset += width
        if not size or offset + size > len(data):
            raise ValueError("truncated H.264 NAL unit from VideoToolbox")
        units.append(data[offset:offset+size])
        offset += size
    if count is not None and len(units) != count:
        raise ValueError("missing H.264 parameter sets")
    return units, offset


class AppleSentenceEncoder:
    def __init__(self, width, height, fps):
        self.width, self.height, self.fps = width, height, fps
        self.time_base = Fraction(1, fps)
        self.index = self.piece_start = self.emitted = 0
        self.ready = deque()
        self.gop = []
        self.headers = None
        ready = self.ready

        @objc.callbackFor(vt.VTCompressionSessionCreate, 7)
        def receive(context, ref, status, flags, sample):
            ready.append((status, sample))

        self.callback = receive
        source = {cv.kCVPixelBufferPixelFormatTypeKey: cv.kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                  cv.kCVPixelBufferIOSurfacePropertiesKey: {}}
        hardware = {vt.kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: True}
        status, self.session = vt.VTCompressionSessionCreate(
            None, width, height, cm.kCMVideoCodecType_H264, hardware, source, None, receive, None, None)
        _check(status, "create")
        try:
            properties = {vt.kVTCompressionPropertyKey_AverageBitRate: 10_000_000,
                          vt.kVTCompressionPropertyKey_AllowFrameReordering: False,
                          vt.kVTCompressionPropertyKey_MaxKeyFrameInterval: _GOP,
                          vt.kVTCompressionPropertyKey_ProfileLevel: vt.kVTProfileLevel_H264_High_AutoLevel}
            _check(vt.VTSessionSetProperties(self.session, properties), "set properties")
            _check(vt.VTCompressionSessionPrepareToEncodeFrames(self.session), "prepare")
            self.pool = vt.VTCompressionSessionGetPixelBufferPool(self.session)
            if self.pool is None:
                raise RuntimeError("VideoToolbox did not provide an input pixel buffer pool")
        except BaseException:
            self.close()
            raise

    def packets(self, rgb, local_index):
        # A command-line worker has no AppKit event loop to drain autoreleased
        # Core Foundation wrappers. Reclaim each frame's temporary objects here.
        with objc.autorelease_pool():
            yield from self._encode(rgb, local_index)

    def _encode(self, rgb, local_index):
        status, buf = cv.CVPixelBufferPoolCreatePixelBuffer(None, self.pool, None)
        _check(status, "allocate input buffer")
        yuv = av.VideoFrame.from_ndarray(rgb, "rgb24").reformat(format="nv12", interpolation="BICUBIC")
        _check(cv.CVPixelBufferLockBaseAddress(buf, 0), "lock input")
        try:
            for i, plane in enumerate(yuv.planes):
                rows = cv.CVPixelBufferGetHeightOfPlane(buf, i)
                stride = cv.CVPixelBufferGetBytesPerRowOfPlane(buf, i)
                address = cv.CVPixelBufferGetBaseAddressOfPlane(buf, i)
                dst = np.frombuffer(address.as_buffer(rows * stride), np.uint8).reshape(rows, stride)
                src = np.frombuffer(plane, np.uint8).reshape(rows, plane.line_size)
                dst[:, :self.width] = src[:, :self.width]
        finally:
            _check(cv.CVPixelBufferUnlockBaseAddress(buf, 0), "unlock input")
        status, _ = vt.VTCompressionSessionEncodeFrame(
            self.session, buf, cm.CMTimeMake(self.index, self.fps), cm.CMTimeMake(1, self.fps), None, None, None)
        _check(status, "encode")
        self.index += 1
        yield from self._drain()

    def _drain(self):
        while self.ready:
            status, sample = self.ready.popleft()
            _check(status, "output callback")
            if sample is None or cm.CMTimeCompare(cm.CMSampleBufferGetPresentationTimeStamp(sample),
                                                   cm.CMTimeMake(self.emitted, self.fps)) != 0:
                raise RuntimeError("VideoToolbox dropped or reordered a sentence frame")
            block = cm.CMSampleBufferGetDataBuffer(sample)
            status, data = cm.CMBlockBufferCopyDataBytes(block, 0, cm.CMBlockBufferGetDataLength(block), None)
            _check(status, "read output")
            if self.headers is None:
                fmt = cm.CMSampleBufferGetFormatDescription(sample)
                atoms = cm.CMFormatDescriptionGetExtension(
                    fmt, cm.kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms)
                config = bytes(atoms["avcC"])
                self.nal_width = (config[4] & 3) + 1
                sps, pos = _units(config, 6, 2, config[5] & 31)
                pps, _ = _units(config, pos + 1, 2, config[pos])
                self.headers = sps + pps
            units, _ = _units(data, 0, self.nal_width)
            keyframe = any((unit[0] & 31) == 5 for unit in units)
            if keyframe:
                self.gop.clear()
                units = self.headers + units
            elif not self.gop or len(self.gop) >= _GOP:
                raise RuntimeError("VideoToolbox exceeded the configured random-access interval")
            elif self.emitted == self.piece_start:
                # Edit-list preroll lets this standalone MP4 decode a P frame
                # without changing the continuous encoder's reference pictures.
                yield from self._history(self.piece_start)
            startcode = b"\x00\x00\x00\x01"
            item = (self.emitted, startcode + startcode.join(units), keyframe)
            self.gop.append(item)
            self.emitted += 1
            yield self._packet(item, self.piece_start)

    def _packet(self, item, first):
        index, data, keyframe = item
        packet = av.Packet(data)
        packet.is_keyframe = keyframe
        packet.pts = packet.dts = index - first
        packet.duration, packet.time_base = 1, self.time_base
        return packet

    def _history(self, first):
        for item in self.gop:
            yield self._packet(item, first)

    def hold_packets(self, rgb, local_index):
        # A sub-frame audio piece has one visible held picture and contributes
        # no new frame or encoder reference to the full reply.
        if not self.gop:
            raise RuntimeError("no previous picture to hold")
        yield from self._history(self.emitted - 1)

    def finish(self):
        _check(vt.VTCompressionSessionCompleteFrames(self.session, cm.kCMTimeInvalid), "complete sentence")
        yield from self._drain()
        if self.emitted != self.index:
            raise RuntimeError("VideoToolbox completed the sentence with missing frames")
        self.piece_start = self.index

    def close(self):
        vt.VTCompressionSessionInvalidate(self.session)
