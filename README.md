# Chitra Enhancer AI

Restore and enlarge old, noisy video (camcorder, tape) on your own computer.
Everything runs locally; nothing is uploaded.

```
chitra-enhance -i tape.avi -o restored.mp4 --model realesr-2x-fp16.onnx
```

**New here? Read the [user guide](docs/USER_GUIDE.md).**

## What it does to a video

1. **Deinterlaces** tape-style fields (`bwdif`, or QTGMC if you add it, below) when the file is interlaced. Captures
   often say nothing in their header, so the frame flags and then the pictures
   themselves are checked.
2. **Removes noise** over space and time (`hqdn3d`; `--denoise light|medium|strong|off`), or,
   far better on camcorder grain, with a five-frame AI denoiser (`--temporal-model`, below).
3. Makes pixels **square** (DV 720x480 becomes 640x480).
4. **Enlarges** every frame with an AI model (ONNX) or, without one, a Lanczos resize.
5. Encodes (H.265 default; `--codec h264|av1|prores`) and copies the **audio**.

Work is done in **chunks** (`--chunk-seconds`, default 30). Press Ctrl-C at any time;
run the same command again to carry on from the first unfinished chunk. Changed
settings or input are refused unless you add `--restart`.

### Five-frame denoising (recommended for old camcorder footage)

`--temporal-model fastdvdnet_fp16.onnx --temporal-sigma 15 --denoise off` shows the
model each frame together with the two before and two after it, so noise that
changes from frame to frame is averaged out and the picture that stays put is
kept. `--temporal-sigma` is the noise level on a 0-255 scale (5 faint, 15-20 clearly
noisy, 40 very noisy); too high softens detail. Left out, it is **measured** from
samples across the video (8 frames, the quietest quarter of each) and scaled by
1.6, which tuned best on three test clips of known noise. The model is FastDVDnet (MIT);
`scripts/export_fastdvdnet.py` makes the ONNX files from its `model.pth`.
On a test clip (natural picture panning, ffmpeg noise strength 25) the result
scored 36.3 dB against the clean original, against 33.7 dB for `--denoise medium`
and 33.1 dB with no denoising. At a cut between shots the window never reaches
across: frames from the other shot are replaced by the nearest of the same one. At the start and end of each chunk
the edge frame is repeated, which is invisible in practice.

## You have the final say

Everything the program chooses by itself can be set by hand, within sensible
ranges: noise level (`--temporal-sigma 3..60`, or *Measure now* in the window to see
the measurement and then adjust it), grain (`--grain 0..30`), deinterlacing
(`--deinterlace`, `--deinterlacer`), tile size (`--tile-size`), video quality (`--crf`), chunk length
(`--chunk-seconds`), output name, device and GPU memory. `--measure-noise` prints
what it measured and suggests. Previews can be 1 to 30 seconds (`--preview`).

## Let it suggest settings

`chitra-enhance -i tape.mp4 --analyze` looks at a few places in the video, changes
nothing, and suggests settings with the reasons: whether it is interlaced, how much
noise there really is, whether to use the AI upscaler or five-frame denoiser, and
the matching command line. It also reports what it can see but not yet correct
(a possible colour cast, blown-out whites). The window does this for
every video you open; **Use suggestions** fills them in, and every one can still be
changed.

### Black edges and colour casts

`--crop L:R:T:B` cuts black edges (even numbers; the analysis suggests them).
`--colour-shift BLUE:RED` (-40 to 40) takes that much from the two colour channels
to remove a cast; the analysis reports what it sees but does not apply it, because
a sky also counts as "whitish". Try it with `--preview`, which also says how long
the whole video would take.

### Tape faults: colour fringes and bright outlines

`--colour-align BLUE:RED` moves colour up by that many lines (-8..8). Tape often
records colour a few lines below the picture, which fringes coloured edges.
`--dehalo 0..100` softens the bright rims left by a camcorder's edge sharpening
(sideways, where they are strongest); about 40 keeps detail, higher gets soft.
`--analyze` measures both and suggests them only when it can tell: colour is
moved only if most places agree.

### Dark footage

`--brighten 0..100` lifts the shadows and middle tones before the picture is
enlarged, after noise removal (so the noise is not lifted too). Black stays
black and white stays white, so nothing is blown out. About 20-40 suits dim
indoor tape; 100 doubles the brightness of a 25% grey. `--analyze` suggests a
value only for clearly dark footage that is not already blown out. Off by default.

### Sharpening

`--sharpen 0..100` crisps up the enlarged picture with ffmpeg's contrast-adaptive
sharpening, on the brightness only and before grain is added (so neither colour
noise nor grain is sharpened). About 20 suits a soft AI upscale such as
Real-ESRGAN; much higher also sharpens leftover tape noise. Off by default.

### Better deinterlacing

QTGMC makes steadier pictures from tape than ffmpeg's `bwdif`. On a 30 s PAL clip
enlarged with Natural and smoothed, shimmer was 11% lower, and the job took 27.0 s
instead of 24.5 s on a PC with an RTX 4070 Ti. It is an optional extra, because it needs
Python, VapourSynth and plugins that are under other licences (some GPL 2); it runs as a
program of its own.

On Windows, with [uv](https://docs.astral.sh/uv/) installed:

```powershell
.\install-qtgmc.ps1
```

It goes into `%LOCALAPPDATA%\chitra-enhance\qtgmc`, for your user only; delete that
folder to remove it. Once there it is used for interlaced video by itself.
`--deinterlacer bwdif` goes back to the fast one and `--deinterlacer qtgmc` insists on
QTGMC. On Linux and macOS, or for an installation somewhere else, name a Python that
has VapourSynth, havsfunc, MVTools, znedi3 and fmtconv with `--qtgmc-python`. Only
Windows has been tried.

### FlashVSR, for a sharp look that is not faithful

`--model flashvsr` uses [FlashVSR+](https://github.com/OpenImagingLab/FlashVSR_Plus), a
generative model. It **draws detail that was never filmed**: hair, cloth and faces come
out sharp, but a small or blurred face can become someone else's. Use Natural when the
footage should stay true, and try `--preview` before a whole video.

On a PC with an RTX 4070 Ti (12 GB), 16 s of PAL tape enlarged 2x took 200 to 220 s,
loading included, so an hour of tape takes about 12 hours. It uses nearly all of that
card's memory; a larger picture or a smaller card may not work.

It is an optional extra of about 12 GB and needs an NVIDIA card. On Windows, with
[uv](https://docs.astral.sh/uv/) installed:

```powershell
.\install-flashvsr.ps1
```

It goes into `%LOCALAPPDATA%\chitra-enhance\flashvsr`, for your user only; delete that
folder to remove it. The window then offers it in the Convert step for video. The program
and its weights are Apache-2.0 and come from their authors' pages, with the weights checked
against known checksums. `--flashvsr-colours model` keeps the model's own colours in place
of the video's, and `--flashvsr-folder` names an installation somewhere else. It starts
afresh with each chunk, so fine detail can change slightly every 30 s; a larger
`--chunk-seconds` makes that rarer, and stopping then loses more work. Only Windows has
been tried.

### Smoothing over time

`--smooth 0..100` calms the shimmer that an AI model leaves because it draws fine
detail slightly differently in each frame. Each small block is averaged with the same
block in up to two frames before and after, followed along its movement; a block that
cannot be found again is left alone. About 50 suits tape footage, and `--analyze`
suggests it with an AI upscaler. It runs on the processor at the same time as the AI
step: on a PC with an RTX 4070 Ti, a 30 s PAL clip took as long with it as without.
Off by default.

## DVDs

`-i` also takes a DVD: an `.iso` image, a drive, or a folder holding `VIDEO_TS`.

```
chitra-enhance -i wedding.iso --list-titles
chitra-enhance -i wedding.iso --analyze            # the longest title
chitra-enhance -i wedding.iso -o wedding.mp4 ...   # --title 2, or --title all (into a folder)
```

A title is first copied off the disc without re-encoding (kept beside the result
until it is finished, so a stopped run resumes; allow a few GB), then restored like
any video, including `--preview`. **Only discs without copy protection**, such as
your own recordings, are accepted: the program checks the disc and refuses a
protected one, and ships no decryption. Needs ffmpeg 7 or newer built with the
`dvdvideo` reader (libdvdread, libdvdnav).

## Three options to choose from

`chitra-enhance -i tape.mp4 --options` analyses the video, restores a short sample
from the middle in three different ways on your computer, and prints for each what
it does, how long the whole video would take, and the command to run it. The
samples, a before/after still for each and one picture of all three side by side
go into `tape-options/`. One is marked as suggested from the measurements; which
looks best is for you to judge. `--preview N` sets the sample length (1 to 30 s,
default 5). The window has **Compare 3 ways**, with **Use these
settings** on each.

## Trying settings first

`--preview 5` processes only 5 seconds from the middle of the video with your real
settings and writes the short clip plus a before/after still (`<name>.compare.png`),
so you can judge noise level, scale and model in seconds. `--preview-at 90` takes
them from 90 seconds in instead. For a photo, `--part X:Y:W:H` enhances only that
part. The window has a slider for the place, and shows the original and the result
with a line to drag between them. A preview never overwrites a
finished result (the window uses `<name>-preview.mp4`; the command line asks for
`--force`).

## Whole folders

`chitra-enhance -i tapes/ -o tapes-enhanced/ ...` processes every photo and video in
a folder, one after the other, with the same settings (in the window:
*DVD or folder* for videos, *Add a folder* for pictures). Results land in the output folder as `<name>-enhanced.mp4` (video) or
`.jxl` (photo). A file whose result already exists is skipped, so an interrupted
batch continues where it stopped (a half-done video resumes inside its own work
folder); `--force` redoes everything. One bad file is reported and the rest carry
on; the exit status says if any failed. Ctrl-C stops the whole batch.

## Install on Linux

`scripts/install-linux.sh` builds the program and installs it for your user (no
root): the two programs in `~/.local/bin` and a *Chitra Enhancer AI* menu entry
that also opens videos, DVD images and photos. To uninstall, delete
`~/.local/bin/chitra-enhance`, `~/.local/bin/chitra-enhance-gui` and
`~/.local/share/applications/chitra-enhancer-ai.desktop`.

## The window (GUI)

`cargo build --release --features gui,onnx,server` makes two programs, `chitra-enhance`
(command line) and `chitra-enhance-gui` (a window; keep them in the same folder).
It has a screen for video and one for photos, in a light or a dark look. For video the
steps (extract, transform, convert with AI, finish, save) are listed in order, and each
shows its own options; a photo has one short list of settings. Stop keeps every finished chunk, and Continue picks up where it left off.
The window finds models in `~/.local/share/chitra-enhance/models`
(`%LOCALAPPDATA%\chitra-enhance\models` on Windows) and shows the exact command
line it runs, so anything done in the window can be repeated in a script.

## Enhancing for your other computers

`chitra-enhance serve` lets other devices on your [Tailscale](https://tailscale.com)
network send pictures (JPEG, PNG, WebP, TIFF; back comes JPEG XL) and short clips
(up to 60 seconds; back comes MP4) to the computer with the graphics card. Open
its address in a browser, also on a phone, or use the command line:

```
chitra-enhance remote --server 100.101.102.103:8765 --key-file key.txt --save
chitra-enhance remote holiday.jpg clip.mp4
```

On Windows, `scripts/install-windows-service.ps1` (in the Windows download too)
installs it as a service that runs whether or not anyone is signed in:

```
.\install-windows-service.ps1 -Models "$env:LOCALAPPDATA\chitra-enhance\models"
```

Elsewhere: `chitra-enhance new-key > key.txt`, then
`chitra-enhance serve --listen <this computer's Tailscale address>:8765 --key-file key.txt`.

It listens only on the computer itself and on Tailscale addresses, needs the key
for every request, takes picture and video files only (never file names from the
sender), does one job at a time, and removes what was sent once it is dealt with.
Traffic is encrypted by Tailscale; the service itself speaks plain HTTP.

## Photos

```
chitra-enhance -i old.jpg -o old-2x.jxl --model realesr-2x.onnx
```

The mode is chosen from the input (JPEG, PNG, WebP, BMP, GIF, TIFF, JPEG XL). Output is
a **16-bit** JPEG XL (`--jxl-distance 1.0` is visually lossless) or 16-bit PNG,
with the colour profile and EXIF kept. The photo is rotated by its EXIF tag and
the tag reset, so it is not rotated twice. The source is never overwritten and
an existing output needs `--force`.

For JPEGs the quality is read from the file's quantisation tables. **Clean**
files (quality about 85 and up) are only enlarged; **compressed** files (below
that, or 4:2:0 chroma below 92) use `--model-compressed` if you give one, e.g. a
JPEG-artifact remover. Big photos are tiled (`--tile-size`, `--vram-budget`).
Transparency is not kept. `--brighten 0..100` lifts the shadows and middle tones, as for
video. The window starts with `--ai-strength 80 --ai-sharpen 20`, which looked best on
the photos we compared; the command line starts without either.

### SeedVR2, for the most natural detail

`--model seedvr2` uses [SeedVR2](https://github.com/ByteDance-Seed/SeedVR) (3B) through
[its stand-alone program](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler), both
Apache-2.0. Of the models we compared on two photos of people it drew the most natural
skin, hair and cloth. It is generative: what it adds is likely, not known, so keep the
original. Small lettering can change.

It is an optional extra. With [uv](https://docs.astral.sh/uv/) installed, press **Install**
in the window or run:

```
chitra-enhance models get seedvr2
```

That fetches about 5 GB (8 GB with an NVIDIA card), for your user only: the program, its
weights, checked against known checksums, and a Python of its own.
`chitra-enhance models remove seedvr2` deletes it all.

| Measured on | 480 x 320 enlarged 2x | 4x |
|---|---|---|
| RTX 4070 Ti (12 GB), Windows | | 28 to 40 s |
| Ryzen 7 4800U, no graphics card used, Linux | 3 min 35 s | 12 min 57 s |

An NVIDIA card needs 8 GB or more (only 12 GB has been tried); otherwise it runs on the
processor and needs 16 GB of memory. It has not been tried on a Mac.

## Needs

* FFmpeg and ffprobe on the PATH (or `--ffmpeg PATH`).
* For AI models: build with `cargo build --release --features onnx` and point
  `ORT_DYLIB_PATH` at the ONNX Runtime library (`libonnxruntime.so`,
  `onnxruntime.dll`, `libonnxruntime.dylib`), version 1.22 or newer.
  `--device auto|tensorrt|cuda|directml|coreml|cpu`. With NVIDIA's TensorRT RTX
  plugin beside the library, RTX cards use it (see the user guide).
  A 4x model asked for a 2x result is shrunk inside the model, on the card.
* Models are FP16 or FP32 ONNX, input RGB 0..1 (NCHW). Tile size follows
  `--vram-budget` (GB), from 1024 pixels, and steps down 1024 -> 768 -> 512 ->
  256 -> 128 if the GPU runs out of memory. A tile that holds the whole frame is
  much the fastest. Run tests with a model: `CHITRA_TEST_MODEL=x.onnx cargo test --features onnx`.

## Getting the models

`chitra-enhance models list` shows the models (three AI upscalers and the five-frame
denoiser, FP16 for GPUs and FP32 for CPUs, about 35 MB in all);
`chitra-enhance models get all` downloads them into the models folder
(`~/.local/share/chitra-enhance/models`, `%LOCALAPPDATA%\chitra-enhance\models`
on Windows). Each file is checked against a SHA-256 built into the program and
deleted if it does not match; nothing downloads unless you ask. The window has a
**Download models** button.

The default upscaler, for pictures and video, is **Natural**: 4x NERVE OTF fidelity
by Philip Hofmann (Apache-2.0). Compared by eye on photos and DVD frames it kept skin
natural and sharpened without adding streaks. On an RTX 4070 Ti, 300 standard-definition
frames enlarged 2x took 10.1 s against 8.8 s with Real-ESRGAN compact.

Two more are offered, and are used if Natural has not been downloaded: **4x Nomos8k
SPAN (weak)** by Helaman (CC BY 4.0, the author's own ONNX files, unchanged), which is
softer and slightly darkens the picture, and **Real-ESRGAN compact** (BSD-3-Clause),
which hides more noise but can look waxy. Choose one with
`--model realesr-general-x4v3_fp16.onnx`. FastDVDnet is MIT.

The licences are in `docs/MODEL_LICENCES.md`. `scripts/export_*.py` rebuild the Natural,
Real-ESRGAN and FastDVDnet files from the original weights if you prefer to verify them
yourself. On a CPU the FP32 file is faster; on a GPU use FP16. A 4x model can give a 2x
result (`--scale 2`), usually sharper than a native 2x model.

### Your own models

`chitra-enhance models add my-model.onnx [name]` loads the file, works out what it
is and, if it works, keeps a copy in the models folder (`models remove <name>`
deletes it again; `--force` replaces one). Two kinds are accepted: **single-image
models** (RGB 0..1, NCHW; any scale from 1x up, so denoisers, JPEG-artifact
removers and upscalers all fit) and **five-frame video denoisers** with inputs
`frames` [1,15,H,W] and `sigma` [1,1,H,W] like the one made by
`scripts/export_fastdvdnet.py`. Anything else is refused with the reason. The
window has *Add your own model…* and lists everything in the folder in its model
menus. Only add models from sources you trust: a model is a program for the
inference engine, and ONNX Runtime, not this program, is what runs it. Check the
licence of a model before sharing results or the file itself.

ONNX Runtime itself is looked for automatically (next to the program, in
`<data dir>/chitra-enhance/runtime`, and the usual system folders);
`chitra-enhance models runtime` says what it found or how to install it, and
`ORT_DYLIB_PATH` overrides the search.

## Status

Video pipeline, resume, tiler, ONNX engine, grain, 1-4x scaling and photo mode
(JPEG quality tiers, 16-bit JXL/PNG) work, tested with a real Real-ESRGAN model.
Five-frame video denoising (FastDVDnet) and CI on Linux, Windows and macOS are in.
The window has been checked from screenshots, not yet by someone using it.
Graphics card acceleration is tested with DirectML and TensorRT RTX on an NVIDIA
RTX 4070 Ti (see the user guide for speeds); CUDA and Core ML have not been tried
on real hardware.

## Security

See `SECURITY.md` for how to report a problem, what the program trusts and bounds
(file sizes, downloads, models), and how dependencies are watched (cargo-deny in CI,
Dependabot, pinned Actions).

## Licence

Copyright (C) 2026 the Chitra Enhancer AI authors.

Free software under the **GNU Affero General Public License, version 3 or
later** (`LICENSE`), with no warranty. You may use, share and change it,
including commercially; if you pass on a changed version, or let people use one
over a network, you must offer them its source under the same licence.
Contributions are accepted under that licence.

*Why this licence:* the JPEG XL writer, `jxl-encoder`, is AGPL-3.0 (or a
commercial licence from its author), so the program is built and passed on as
AGPL-3.0. It is also the licence of Chitra.

Not covered by it, each under its own terms:

* **Libraries and fonts built in:** notices in `THIRD_PARTY_LICENCES.txt` in
  every download (made by `scripts/third_party_licences.py`). Each release also
  carries the complete source, libraries included.
* **AI models:** downloaded separately, CC BY 4.0, BSD-3-Clause and MIT
  (`docs/MODEL_LICENCES.md`).
* **FFmpeg and ONNX Runtime:** separate programs you install yourself.
* **Your pictures and videos** are yours; the licence does not apply to what the
  program makes from them.
