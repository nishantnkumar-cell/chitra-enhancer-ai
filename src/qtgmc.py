# Deinterlaces raw video from standard input to standard output with QTGMC.
#
# Run by chitra-enhance (see qtgmc.rs) in a Python that has VapourSynth, havsfunc
# and the plugins it needs. Both streams are bare yuv420p frames; the input has
# its top field first.
#
#     python -I -c <this file> WIDTH HEIGHT RATE_NUM RATE_DEN both|one
#     python -I -c <this file> check
import ctypes
import sys
import threading

import vapoursynth as vs

core = vs.core
import havsfunc  # noqa: E402

if sys.argv[1] == "check":
    for name in ("mv", "fmtc"):
        getattr(core, name)
    if not (hasattr(core, "znedi3") or hasattr(core, "nnedi3")):
        raise SystemExit("neither the znedi3 nor the nnedi3 plugin is installed")
    print("ok")
    raise SystemExit(0)

width, height, num, den = map(int, sys.argv[1:5])
both = sys.argv[5] == "both"
planes = [(width, height), (width // 2, height // 2), (width // 2, height // 2)]
size = sum(w * h for w, h in planes)
# VapourSynth asks for frames a little out of order and more than once.
KEEP = 256


class Input:
    """Frames by number, from a stream that can only be read forwards."""

    def __init__(self, stream):
        self.stream = stream
        self.lock = threading.Lock()
        self.kept = {}
        self.read = 0
        self.ended = False

    def get(self, n):
        with self.lock:
            while self.read <= n and not self.ended:
                data = self.stream.read(size)
                if len(data) < size:
                    self.ended = True
                    break
                self.kept[self.read] = data
                self.kept.pop(self.read - KEEP, None)
                self.read += 1
            # After the end the last frame stands in, as at the end of any clip.
            return self.kept.get(min(n, self.read - 1))


source = Input(sys.stdin.buffer)


def fill(n, f):
    data = source.get(n)
    out = f.copy()
    if data is None:
        if source.read:
            raise RuntimeError(f"frame {n} was asked for too late")
        return out
    at = 0
    start = ctypes.cast(ctypes.c_char_p(data), ctypes.c_void_p).value
    for p, (w, h) in enumerate(planes):
        to, stride = out.get_write_ptr(p), out.get_stride(p)
        to = ctypes.cast(to, ctypes.c_void_p).value
        for y in range(h):
            ctypes.memmove(to + y * stride, start + at, w)
            at += w
    return out


# The length is not known beforehand: longer than any chunk, and cut short below.
blank = core.std.BlankClip(
    width=width, height=height, format=vs.YUV420P8, fpsnum=num, fpsden=den, length=20_000_000, keep=True
)
clip = core.std.ModifyFrame(blank, blank, fill)
clip = core.std.SetFieldBased(clip, 2)
clip = havsfunc.QTGMC(clip, Preset="Slower", TFF=True, FPSDivisor=1 if both else 2)
clip = core.resize.Point(clip, format=vs.YUV420P8)

per_frame = 2 if both else 1
sink = sys.stdout.buffer
for n, frame in enumerate(clip.frames(close=True)):
    # Frame n is made from frames around n / per_frame, so by now the end of the
    # input has been seen if it lies before that.
    if source.get(n // per_frame) is None or n >= source.read * per_frame:
        break
    for p in range(3):
        sink.write(memoryview(frame[p]).tobytes())
sink.flush()
# Frames past the end may still be in the works; there is nothing to wait for.
sys.stdout.close()
import os  # noqa: E402

os._exit(0)
