"""Video in and out, adapted from ComfyUI-ReCaVSR (recavsr/video_io.py). The input is decoded forward as rgb24; the
output is encoded as each chunk of frames is stitched, so the upscaled clip costs disk, not RAM. Stitched chunks
become uint8 on the GPU, are copied on a side stream into pinned buffers and encoded on a thread while the next
chunk computes."""
import os
import queue
import threading
from fractions import Fraction

import av
import numpy as np
import torch

# name: (PyAV codec, options), in fallback order; the NVENC ones run on the GPU's video encoder, beside the CUDA cores
ENCODERS = {
    "hevc nvenc": ("hevc_nvenc", {"preset": "p5", "tune": "hq", "rc": "vbr", "cq": "19", "b": "0"}),
    "h264 nvenc": ("h264_nvenc", {"preset": "p5", "tune": "hq", "rc": "vbr", "cq": "17", "b": "0"}),
    "h264": ("libx264", {"crf": "14", "preset": "medium"}),
}
# the option each encoder takes its quality level from (lower = better)
QUALITY_OPTION = {"hevc_nvenc": "cq", "h264_nvenc": "cq", "libx264": "crf"}
# "default" keeps each encoder's preset above; p1 (fastest) .. p7 (best) are NVENC's, mapped to x264 speeds
PRESETS = ["default", "p1", "p2", "p3", "p4", "p5", "p6", "p7"]
X264_PRESETS = {"p1": "ultrafast", "p2": "superfast", "p3": "veryfast", "p4": "faster",
                "p5": "fast", "p6": "medium", "p7": "slow"}


def pixel_format(codec, ten_bit):
    """The YUV layout handed to the encoder, so it takes the frames as they are: NV12 / P010 (10-bit, HEVC only) for
    NVENC, planar 4:2:0 for x264."""
    if codec == "libx264":
        return "yuv420p"
    return "p010le" if ten_bit and codec == "hevc_nvenc" else "nv12"


def encoder_options(codec, options, quality, preset="default"):
    """The encoder's options, with its quality level replaced when quality > 0 and its preset replaced unless
    preset is "default"."""
    options = dict(options)
    if quality > 0 and codec in QUALITY_OPTION:
        options[QUALITY_OPTION[codec]] = str(int(quality))
    if preset != "default":
        options["preset"] = X264_PRESETS[preset] if codec == "libx264" else preset
    return options


def rgb_to_yuv420(frames, layout):
    """uint8 RGB frames [n, H, W, 3] (any device, H and W even) -> uint8 [n, bytes]: BT.709 limited-range 4:2:0 as
    NV12, P010LE (10-bit in the top bits of little-endian 16-bit words) or planar yuv420p, planes in order."""
    r, g, b = frames.float().div_(255.0).unbind(-1)
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = torch.nn.functional.avg_pool2d(((b - y) / 1.8556).unsqueeze(1), 2).squeeze(1)  # 2x2 average for 4:2:0
    cr = torch.nn.functional.avg_pool2d(((r - y) / 1.5748).unsqueeze(1), 2).squeeze(1)
    n = frames.shape[0]
    if layout == "p010le":
        y_q = (64 + 876 * y).round_().clamp_(0, 1023).to(torch.int32)
        uv = torch.stack(((512 + 896 * cb).round_().clamp_(0, 1023), (512 + 896 * cr).round_().clamp_(0, 1023)), -1)
        words = torch.cat((y_q.reshape(n, -1), uv.to(torch.int32).reshape(n, -1)), 1) << 6
        return torch.stack(((words & 0xFF).to(torch.uint8), (words >> 8).to(torch.uint8)), -1).reshape(n, -1)
    y_q = (16 + 219 * y).round_().clamp_(0, 255).to(torch.uint8)
    cb_q = (128 + 224 * cb).round_().clamp_(0, 255).to(torch.uint8)
    cr_q = (128 + 224 * cr).round_().clamp_(0, 255).to(torch.uint8)
    if layout == "yuv420p":
        return torch.cat((y_q.reshape(n, -1), cb_q.reshape(n, -1), cr_q.reshape(n, -1)), 1)
    return torch.cat((y_q.reshape(n, -1), torch.stack((cb_q, cr_q), -1).reshape(n, -1)), 1)  # nv12


def plane_rows(layout, width, height):
    """(rows, bytes per row) of each plane of a frame in this layout."""
    if layout == "p010le":
        return [(height, width * 2), (height // 2, width * 2)]
    if layout == "yuv420p":
        return [(height, width), (height // 2, width // 2), (height // 2, width // 2)]
    return [(height, width), (height // 2, width)]  # nv12


def frame_bytes(layout, width, height):
    return sum(rows * size for rows, size in plane_rows(layout, width, height))


def tag_bt709(context):
    """Mark the stream BT.709 limited range (primaries, transfer, matrix), matching rgb_to_yuv420."""
    context.color_primaries, context.color_trc, context.colorspace, context.color_range = 1, 1, 1, 1


def pick_encoder(choice, width, height, fps, ten_bit=False):
    """The first encoder that opens at this size, from the choice down the fallback order (auto starts at the top):
    NVENC is missing without an NVIDIA GPU or in a PyAV build without it, and its H.264 stops at 4096 pixels a side."""
    names = list(ENCODERS)
    for name in names[0 if choice == "auto" else names.index(choice):]:
        codec, options = ENCODERS[name]
        try:
            context = av.CodecContext.create(codec, "w")
            context.width, context.height, context.pix_fmt = width, height, pixel_format(codec, ten_bit)
            context.framerate, context.time_base = fps, 1 / fps
            context.options = dict(options)
            context.open()  # released when dropped; PyAV has no close for a bare context
            del context
            return name
        except (av.FFmpegError, ValueError):
            continue
    raise RuntimeError(f"no video encoder opens at {width}x{height}")


class ArrayFrames:
    """IMAGE frames [T, H, W, 3] in [0, 1], as uint8."""

    def __init__(self, images, fps):
        self.frames = images.clamp(0, 1).mul(255).round().to(torch.uint8).numpy()
        self.total, self.fps, self.audio = len(self.frames), Fraction(fps).limit_denominator(1001), None

    def get(self, start, stop):
        return self.frames[start:stop]

    def close(self):
        pass


class FileFrames:
    """A file-backed VIDEO decoded forward as rgb24, keeping only the frames a block still needs. Honours the
    VIDEO's trim window as ComfyUI's own decode does."""

    def __init__(self, video):
        self.video, self.total, self.fps = video, video.get_frame_count(), video.get_frame_rate()
        self.container = av.open(video.get_stream_source())
        stream = self.container.streams.video[0]
        stream.thread_type = "AUTO"
        start, duration = video.get_active_trim_window()
        self.start_pts, self.end_pts = int(start / stream.time_base), int((start + duration) / stream.time_base) if duration else None
        if self.start_pts:
            self.container.seek(self.start_pts, stream=stream)
        self.frames = (f for f in self.container.decode(stream) if f.pts is None or f.pts >= self.start_pts)
        self.cache, self.first = [], 0

    def get(self, start, stop):
        while self.first + len(self.cache) < stop:
            frame = next(self.frames, None)
            if frame is None or (self.end_pts is not None and frame.pts is not None and frame.pts >= self.end_pts):
                break
            self.cache.append(frame.to_ndarray(format="rgb24"))
        if start > self.first:
            del self.cache[:start - self.first]
            self.first = start
        frames = self.cache[start - self.first:stop - self.first]  # fewer than asked when the file ends early
        return np.stack(frames) if frames else np.empty((0, 1, 1, 3), dtype=np.uint8)

    @property
    def audio(self):
        """(samples [C, S] float32, sample rate) of the first audio stream within the trim window, or None."""
        with av.open(self.video.get_stream_source()) as container:
            if not container.streams.audio:
                return None
            stream = container.streams.audio[0]
            start, duration = self.video.get_active_trim_window()
            resampler = av.AudioResampler(format="fltp")
            chunks = [f.to_ndarray() for frame in container.decode(stream) for f in resampler.resample(frame)]
            if not chunks:
                return None
            samples, rate = np.concatenate(chunks, 1), stream.rate
            first = int(start * rate)
            return samples[:, first:first + int(duration * rate)] if duration else samples[:, first:], rate

    def close(self):
        self.container.close()


class Writer:
    """Encodes uint8 frames [n, H, W, 3] given on the GPU into an mp4. Each frame is converted to BT.709 YUV 4:2:0 in
    the encoder's own layout on the GPU (NV12, 10-bit P010, or planar for x264), so the encoder takes it as is and no
    CPU colour conversion runs; the stream is tagged BT.709. On CUDA the device-to-host copy runs on a side stream into
    a pinned slot and a thread encodes it, so neither holds up the next block."""

    def __init__(self, path, width, height, fps, encoder, device, audio=None, ten_bit=False, quality=0, preset="default",
                 chunk=8, slots=3):
        if width % 2 or height % 2:
            raise ValueError(f"Kandinsky VSR: 4:2:0 output needs an even size, got {width}x{height}")
        codec, options = ENCODERS[encoder]
        self.path = path
        self.width, self.height = width, height
        self.layout = pixel_format(codec, ten_bit)
        self.planes = plane_rows(self.layout, width, height)
        self.container = av.open(path, "w")
        self.stream = self.container.add_stream(codec, rate=fps, options=encoder_options(codec, options, quality, preset))
        self.stream.width, self.stream.height, self.stream.pix_fmt = width, height, self.layout
        tag_bt709(self.stream.codec_context)
        # every stream before the first packet: the header is written then. audio = (samples [C, S] float32, rate)
        self.audio = audio
        if audio is not None:
            self.audio_stream = self.container.add_stream("aac", rate=audio[1], layout="stereo" if audio[0].shape[0] > 1 else "mono")
        # open the encoder now: NVENC takes its VRAM at open, and by the first frame the models may have filled the card
        self.container.start_encoding()
        self.cuda = device.type == "cuda"
        size = frame_bytes(self.layout, width, height)
        self.slots = [torch.empty((chunk, size), dtype=torch.uint8, pin_memory=self.cuda) for _ in range(slots)]
        self.free, self.work = queue.Queue(), queue.Queue()
        for i in range(slots):
            self.free.put(i)
        self.copy_stream = torch.cuda.Stream(device) if self.cuda else None
        self.error = None
        self.thread = threading.Thread(target=self._encode, daemon=True)
        self.thread.start()

    def put(self, frames):
        if self.error:
            raise self.error
        slot = self.free.get()
        n = frames.shape[0]
        # one frame at a time keeps the float scratch small on a card the models have filled
        packed = torch.cat([rgb_to_yuv420(frames[i:i + 1], self.layout) for i in range(n)])
        if self.cuda:
            ready = torch.cuda.Event()
            ready.record()
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(ready)
                self.slots[slot][:n].copy_(packed, non_blocking=True)
                done = torch.cuda.Event()
                done.record(self.copy_stream)
            packed.record_stream(self.copy_stream)
        else:
            self.slots[slot][:n].copy_(packed)
            done = None
        self.work.put((slot, n, done))

    def _frame(self, data):
        """A VideoFrame in the encoder's layout from one packed frame, honouring each plane's row padding."""
        frame = av.VideoFrame(self.width, self.height, self.layout)
        offset = 0
        for plane, (rows, size) in zip(frame.planes, self.planes):
            view = np.frombuffer(plane, dtype=np.uint8).reshape(-1, plane.line_size)
            view[:rows, :size] = data[offset:offset + rows * size].reshape(rows, size)
            offset += rows * size
        return frame

    def _encode(self):
        while (item := self.work.get()) is not None:
            slot, n, done = item
            try:
                if done is not None:
                    done.synchronize()
                if self.error is None:
                    for data in self.slots[slot][:n].numpy():
                        self.container.mux(self.stream.encode(self._frame(data)))
            except Exception as e:  # raised again in the node's thread by put() or close()
                self.error = e
            self.free.put(slot)

    def abort(self):
        """Stop the encoder thread and drop the unfinished file, after an error or a cancel."""
        if self.thread.is_alive():
            self.error = self.error or RuntimeError("aborted")  # the thread skips what is still queued
            self.work.put(None)
            self.thread.join()
        try:
            self.container.close()
        except av.FFmpegError:
            pass
        if os.path.exists(self.path):
            os.remove(self.path)

    def close(self):
        self.work.put(None)
        self.thread.join()
        if self.error:
            raise self.error
        self.container.mux(self.stream.encode())
        if self.audio is not None:
            samples, rate = self.audio
            out = self.audio_stream
            frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(samples[:2], dtype=np.float32), format="fltp", layout=out.layout.name)
            frame.sample_rate = rate
            self.container.mux(out.encode(frame))
            self.container.mux(out.encode())
        self.container.close()
