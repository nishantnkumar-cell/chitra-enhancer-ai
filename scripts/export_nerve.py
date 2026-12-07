"""Export NERVE weights (Apache-2.0, https://huggingface.co/Phips/NERVE) to ONNX.

    uv run --with torch --with safetensors --with numpy --with onnx \
        --with onnxruntime --with onnxconverter-common --with onnxscript \
        scripts/export_nerve.py 4x_NERVE_OTF_fidelity.safetensors out_dir

Writes <name>_fp32.onnx and <name>_fp16.onnx and checks both against the
original network. Input: RGB 0..1, NCHW, any size; output is 4x larger.

The network adds a bicubic enlargement of its input to its result. Here that
enlargement is a fixed 5x5 convolution instead of a Resize step, because
graphics card runtimes may hand a cubic Resize back to the processor. The
numbers are the same. The trained weights are unchanged.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

UP = 4


def cubic(x: float, a: float = -0.75) -> float:
    x = abs(x)
    if x <= 1:
        return (a + 2) * x**3 - (a + 3) * x**2 + 1
    if x < 2:
        return a * x**3 - 5 * a * x**2 + 8 * a * x - 4 * a
    return 0.0


def bicubic_kernels() -> torch.Tensor:
    """One 5x5 kernel for each of the 4x4 output pixels, for each colour."""
    rows = []
    for p in range(UP):
        at = (p + 0.5) / UP - 0.5
        rows.append([cubic(at - t) for t in range(-2, 3)])
    r = torch.tensor(rows, dtype=torch.float64)
    k = torch.einsum("ya,xb->yxab", r, r).reshape(UP * UP, 1, 5, 5)
    return k.repeat(3, 1, 1, 1).float()


class Nerve(nn.Module):
    def __init__(self, sd, reference=False):
        super().__init__()
        self.reference = reference
        self.blocks = len([k for k in sd if k.endswith("conv1.weight")])
        self.names = {k: k.replace(".", "_") for k in sd}
        for k, v in sd.items():
            self.register_buffer(self.names[k], v.float())
        self.register_buffer("bicubic", bicubic_kernels())

    def w(self, name):
        return getattr(self, self.names[name])

    def forward(self, x):
        first = F.conv2d(x, self.w("stem.weight"), padding=2)
        cur = first
        for b in range(self.blocks):
            t = F.relu(F.conv2d(cur, self.w(f"blocks.{b}.conv1.weight"), padding=1))
            cur = cur + F.conv2d(t, self.w(f"blocks.{b}.conv2.weight"), padding=1)
        y = F.conv2d(cur + first, self.w("upsampler.0.weight"), padding=1)
        if self.reference:
            return F.pixel_shuffle(y, UP) + F.interpolate(
                x, scale_factor=UP, mode="bicubic", align_corners=False
            )
        plain = F.conv2d(F.pad(x, (2, 2, 2, 2), mode="replicate"), self.bicubic, groups=3)
        return F.pixel_shuffle(y + plain, UP)


def main(weights: str, outdir: str) -> None:
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnxconverter_common import float16
    from safetensors.torch import load_file

    sd = load_file(weights)
    known = {"stem.weight", "upsampler.0.weight"}
    odd = [k for k in sd if k not in known and not k.startswith("blocks.")]
    if odd or any(not k.endswith("weight") for k in sd):
        raise SystemExit(f"unexpected weights in this file: {odd or list(sd)}")
    net = Nerve(sd).eval()
    name = Path(weights).stem
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    f32, f16 = out / f"{name}_fp32.onnx", out / f"{name}_fp16.onnx"
    torch.onnx.export(
        net, torch.zeros(1, 3, 64, 64), str(f32),
        input_names=["input"], output_names=["output"], opset_version=17,
        dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "h2", 3: "w2"}},
        dynamo=False,
    )
    m = float16.convert_float_to_float16(onnx.load(str(f32)), keep_io_types=False)
    onnx.save(m, str(f16))

    torch.manual_seed(1)
    x = F.interpolate(torch.rand(1, 3, 12, 17), size=(90, 130), mode="bicubic").clamp(0, 1)
    with torch.inference_mode():
        want = Nerve(sd, reference=True).eval()(x).numpy()
    for path, kind in ((f32, np.float32), (f16, np.float16)):
        s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        got = s.run(None, {"input": x.numpy().astype(kind)})[0].astype(np.float64)
        off = np.clip(got, 0, 1) - np.clip(want, 0, 1)
        psnr = 10 * np.log10(1 / max((off**2).mean(), 1e-12))
        print(f"{path.name}: {path.stat().st_size:,} bytes, {psnr:.1f} dB against the "
              f"original, largest difference {np.abs(off).max():.6f}")
        # Half precision rounds, so it is only held to "cannot be seen".
        if psnr < (90 if kind is np.float32 else 50):
            raise SystemExit("the exported model does not match the original")


if __name__ == "__main__":
    main(*sys.argv[1:3])
