# Enlarges one photo with SeedVR2.
#
# Run by chitra-enhance (see seedvr2.rs) in the Python that it installed:
#
#     python -I -c <this file> FOLDER IN.png OUT.png SHORT_SIDE
#
# It needs the numz command-line program in FOLDER/src. That one is for graphics
# cards; what is changed here makes it work on a processor too.
import os
import signal
import sys
import threading

# Ctrl-C is for chitra-enhance, which then ends this process. If chitra-enhance is
# ended itself, the pipe to it closes.
signal.signal(signal.SIGINT, signal.SIG_IGN)


def end_with_parent():
    while os.read(0, 1):
        pass
    os._exit(1)


threading.Thread(target=end_with_parent, daemon=True).start()
folder, photo, result, short_side = sys.argv[1:5]
src = os.path.join(folder, "src")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch  # noqa: E402

card = torch.cuda.is_available()
memory = torch.cuda.get_device_properties(0).total_memory / 1e9 if card else 0
tiles = ["_tiled", "_tile_size=512", "_tile_overlap=64"]
sys.argv = ["inference_cli.py", photo, "--output", result, "--resolution", short_side]
sys.argv += ["--batch_size=1", "--color_correction=wavelet"]
sys.argv += [f"--vae_{step}{t}" for step in ("encode", "decode") for t in tiles]
if card:
    sys.argv += ["--dit_offload_device=cpu", "--vae_offload_device=cpu"]
    # The part of the model that waits in main memory.
    swap = 0 if memory >= 20 else 16 if memory >= 11 else 32
    sys.argv += [f"--blocks_to_swap={swap}"]

sys.path.insert(0, src)
os.chdir(src)
import inference_cli  # noqa: E402

if card or torch.backends.mps.is_available():
    inference_cli.main()
    raise SystemExit

from torch.overrides import TorchFunctionMode  # noqa: E402

import src.core.generation_utils as generation  # noqa: E402

if hasattr(os, "nice"):
    os.nice(5)  # it takes minutes: leave the computer usable
# Processors without bfloat16 instructions take many times longer with it.
generation.COMPUTE_DTYPE = torch.float32
inference_cli._device_id_to_name = lambda d, p=None: "none" if d == "none" else "cpu"

F, T = torch.nn.functional, torch.Tensor
SMALL = (torch.float8_e4m3fn, torch.bfloat16, torch.float16)
SUMS = {F.linear, F.conv2d, F.conv3d, F.layer_norm, F.group_norm, F.rms_norm}
SUMS |= {torch.rms_norm, F.scaled_dot_product_attention, torch.add, torch.mul}
SUMS |= {T.add, T.mul, T.__add__, T.__mul__, T.__radd__, T.__rmul__}


def wide(v):
    return v.float() if isinstance(v, T) and v.dtype in SMALL else v


class Widened(TorchFunctionMode):
    """Keeps the weights in 8 bits and widens each one only while it is used."""

    def __torch_function__(self, f, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if f in SUMS:
            args = tuple(map(wide, args))
            kwargs = {k: wide(v) for k, v in kwargs.items()}
        return f(*args, **kwargs)


with Widened():
    inference_cli.main()
