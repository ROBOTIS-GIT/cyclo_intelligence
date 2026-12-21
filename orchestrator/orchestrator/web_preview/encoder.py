# Copyright 2026 ROBOTIS CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""Low-delay, one-thread H.264 encoder for a single web preview."""

from fractions import Fraction
from functools import lru_cache

import av
from cv_bridge import CvBridge
from sensor_msgs.msg import CompressedImage
from turbojpeg import TJCS_YCbCr, TJSAMP_420, TurboJPEG

FPS = 15
CLOCK = 90_000
MAX_WIDTH = 640
TARGET_KBPS = 1000


def preview_size(width, height):
    # Baseline H.264 in 4:2:0 needs even dimensions. Scale the entire image.
    if min(width, height) < 2 or width * height > 4096 * 4096:
        raise ValueError('Invalid camera dimensions')
    cols = min(width, MAX_WIDTH) & ~1
    rows = min(height // 2, max(1, (height * cols + width) // (2 * width))) * 2
    return cols, rows


@lru_cache(maxsize=32)
def jpeg_scale(width, height, scales):
    """Choose the smallest decoder output that covers the entire preview."""
    cols, rows = preview_size(width, height)
    for num, den in scales:
        w = (width * num + den - 1) // den
        h = (height * num + den - 1) // den
        if w >= cols and h >= rows:
            return (num, den), w, h
    return (1, 1), width, height


class Encoder:
    def __init__(self):
        self.jpeg = TurboJPEG()
        self.scales = tuple(sorted(
            (s for s in self.jpeg.scaling_factors if s[0] <= s[1]),
            key=lambda s: s[0] / s[1]))
        self.bridge = CvBridge()
        self.codec = None

    def _jpeg_frame(self, data):
        width, height, sampling, color = self.jpeg.decode_header(data)
        cols, rows = preview_size(width, height)
        scale, w, h = jpeg_scale(width, height, self.scales)
        if sampling == TJSAMP_420 and color == TJCS_YCbCr and w % 2 == 0 and h % 2 == 0:
            buf, _ = self.jpeg.decode_to_yuv(data, scaling_factor=scale, pad=1)
            # PyAV 16 rounds the borrowed I420 buffer's height down to a multiple
            # of four. Use its copying constructor for the other even heights.
            make = av.VideoFrame.from_ndarray if h % 4 else av.VideoFrame.from_numpy_buffer
            frame = make(buf.reshape(-1, w), format='yuv420p')
            if (w, h) == (cols, rows):
                return frame
            return frame.reformat(width=cols, height=rows, format='yuv420p')
        pixels = self.jpeg.decode(data, scaling_factor=scale)
        return self._bgr_frame(pixels, cols, rows)

    @staticmethod
    def _bgr_frame(pixels, cols, rows):
        # Hold the original numpy buffer until the color conversion completes.
        frame = av.VideoFrame.from_numpy_buffer(pixels, format='bgr24')
        return frame.reformat(width=cols, height=rows, format='yuvj420p')

    def _frame(self, msg):
        if isinstance(msg, CompressedImage):
            if msg.data[:2].tobytes() == b'\xff\xd8':
                return self._jpeg_frame(msg.data)
            if len(msg.data) < 24 or msg.data[:8].tobytes() != b'\x89PNG\r\n\x1a\n':
                raise ValueError('Unsupported compressed frame')
            cols, rows = preview_size(
                int.from_bytes(msg.data[16:20], 'big'),
                int.from_bytes(msg.data[20:24], 'big'))
            pixels = self.bridge.compressed_imgmsg_to_cv2(msg, 'bgr8')
        else:
            cols, rows = preview_size(msg.width, msg.height)
            pixels = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        return self._bgr_frame(pixels, cols, rows)

    def _open(self, frame):
        codec = av.CodecContext.create('libx264', 'w')
        codec.width = frame.width
        codec.height = frame.height
        codec.pix_fmt = frame.format.name
        codec.color_range = 2  # Full-range JPEG samples
        codec.time_base = Fraction(1, CLOCK)
        codec.framerate = Fraction(FPS)
        codec.thread_count = 1
        codec.bit_rate = TARGET_KBPS * 1000
        codec.options = {
            'profile': 'baseline',
            'preset': 'ultrafast',
            'tune': 'zerolatency',
            'x264-params': (
                # Restore in-loop deblocking and one subpixel search step to
                # preserve moving edges while keeping lookahead and B-frames off.
                'deblock=0,0:subme=1:'
                f'keyint={FPS}:scenecut=0:repeat-headers=1:'
                f'vbv-maxrate={TARGET_KBPS}:vbv-bufsize={TARGET_KBPS // 2}'
            ),
        }
        return codec

    def encode(self, msg, timestamp, keyframe=False):
        frame = self._frame(msg)
        codec = self.codec
        if codec is None or (codec.width, codec.height, codec.pix_fmt) != (
                frame.width, frame.height, frame.format.name):
            self.codec = codec = self._open(frame)
        if keyframe:
            frame.pict_type = av.video.frame.PictureType.I
        frame.pts = timestamp
        frame.time_base = codec.time_base
        # aiortc packetizes this Annex B access unit without transcoding.
        return codec.encode(frame)[0]
