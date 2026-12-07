# Enlarges raw video from standard input to standard output with FlashVSR+.
#
# Run by chitra-enhance (see flashvsr.rs) in the Python that install-flashvsr.ps1
# sets up. One process serves a whole job: loading the model takes a while.
#
#     python -I -c <this file> FOLDER WIDTH HEIGHT SCALE source|model
#
# Once the model is loaded it writes the line "ready". Each input frame is a byte 1
# and WIDTH x HEIGHT RGB; a byte 0 ends a clip. As many frames come out as went in,
# SCALE times larger. "source" keeps the colours of the input, "model" those the
# model makes.
import os
import signal
import sys

# Ctrl-C is for chitra-enhance, which then ends this process.
signal.signal(signal.SIGINT, signal.SIG_IGN)
folder, width, height, scale = sys.argv[1], *map(int, sys.argv[2:5])
keep_colours = sys.argv[5] == "source"
src = os.path.join(folder, "src")
sys.path[:0] = [src, os.path.join(src, "operators", "flashvsr_attn")]
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(folder, "triton-cache"))

# Only frames may go to standard output, whatever the libraries print.
sink = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)
source = sys.stdin.buffer

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from pathlib import Path  # noqa: E402
from PIL import Image  # noqa: E402

if not torch.cuda.is_available():
    raise SystemExit("FlashVSR needs an NVIDIA graphics card, and none was found")

from inference.config import TEMPORAL_DOWNSAMPLE  # noqa: E402
from inference.postprocessing import WaveletColorCorrector  # noqa: E402
from inference.pipeline import build_inference_pipeline  # noqa: E402
from inference.preprocessing import TemporalVideoStream  # noqa: E402
from inference.presets import model_paths_for_mode, stream_config_for_mode  # noqa: E402
from inference.randomness import set_inference_seed  # noqa: E402
from inference.runners import stream  # noqa: E402

# Frames decoded together are four times this.
DECODE_EVERY = 40
# The model works on blocks of this many pixels.
BLOCK = 128



class ColoursOnCard(WaveletColorCorrector):
    """FlashVSR+ matches the colours on the processor, which takes as long as the rest."""

    def __call__(self, made, wanted):
        out = torch.empty_like(made)
        for i in range(0, made.shape[2], 4):
            part = slice(i, i + 4)
            out[:, :, part] = super().__call__(made[:, :, part].cuda(), wanted[:, :, part].cuda()).cpu()
        return out


stream.WaveletColorCorrector = ColoursOnCard

out_w, out_h = width * scale, height * scale
pad_w, pad_h = -out_w % BLOCK, -out_h % BLOCK
config = stream_config_for_mode("turbo", decode_every=DECODE_EVERY, color_correction=keep_colours)
pipeline = build_inference_pipeline(config, model_paths_for_mode(Path(src), "turbo"))
sink.write(b"ready\n")
sink.flush()


def read(n):
    data = source.read(n)
    if len(data) < n:
        # The other side is gone, or stopped in the middle of a clip.
        os._exit(0)
    return data


def prepared(data):
    """A frame at its final size, padded to whole blocks, channels first."""
    image = Image.frombuffer("RGB", (width, height), data, "raw", "RGB", 0, 1)
    if scale > 1:
        image = image.resize((out_w, out_h), Image.Resampling.BICUBIC)
    frame = cv2.copyMakeBorder(np.asarray(image), 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    return frame.transpose(2, 0, 1)


def batches(first):
    """The frames of a clip in the portions the model decodes; `first` is already read."""
    want = DECODE_EVERY * config.temporal_compression
    size, frames = want + 1, [first]
    while read(1) == b"\1":
        frames.append(prepared(read(width * height * 3)))
        if len(frames) == size:
            yield tensor(frames)
            size, frames = want, []
    if frames:
        yield tensor(frames)


def tensor(frames):
    return torch.from_numpy(np.stack(frames, axis=1)).float().div_(127.5).sub_(1.0).unsqueeze(0)


class Output:
    """Takes the model's finished segments."""

    def __init__(self):
        self.last = None
        self.count = 0

    def append(self, video):
        video = video[0, :, :, :out_h, :out_w].float()
        video = video.add(1.0).mul_(127.5).round_().clamp_(0, 255).to(torch.uint8)
        for frame in video.permute(1, 2, 3, 0).cpu().contiguous().numpy():
            self.put(frame.tobytes())

    def put(self, data):
        sink.write(data)
        self.last = data
        self.count += 1


try:
    while source.read(1) == b"\1":
        set_inference_seed(config.seed)
        first = prepared(read(width * height * 3))
        clip = TemporalVideoStream(batches(first), config.temporal_compression, TEMPORAL_DOWNSAMPLE)
        output = Output()
        with torch.inference_mode():
            pipeline.runner.run(clip, None, segment_writer=output)
        if output.count > clip.source_frames or output.last is None:
            raise SystemExit(f"FlashVSR made {output.count} frames from {clip.source_frames}")
        while output.count < clip.source_frames:
            output.put(output.last)
        sink.flush()
except torch.cuda.OutOfMemoryError:
    raise SystemExit(
        f"not enough graphics memory for {out_w}x{out_h} with FlashVSR: close other programs or use a smaller --scale"
    )
