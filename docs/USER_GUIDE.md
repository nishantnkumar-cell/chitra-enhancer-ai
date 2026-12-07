# User guide: from tape or DVD to a better video

Chitra Enhancer AI works entirely on your own computer. It never changes your
original files and never uploads anything. The only download is the AI models,
and only when you ask for them.

## 1. Install (Arch, CachyOS and similar)

```
sudo pacman -S --needed git rust ffmpeg onnxruntime-cpu
git clone https://github.com/nishantnkumar-cell/chitra-enhancer-ai
cd chitra-enhancer-ai
scripts/install-linux.sh
~/.local/bin/chitra-enhance models get all
~/.local/bin/chitra-enhance models runtime
```

The last command should say *ONNX Runtime found*. **Chitra Enhancer AI** is now in
your application menu. If your shell cannot find `chitra-enhance`, add
`~/.local/bin` to your `PATH` or type the full path.

On other systems you need ffmpeg, a current Rust and ONNX Runtime;
`chitra-enhance models runtime` says how to get the last one.

## 2. Get your footage onto the computer

| You have | What to give the program |
|---|---|
| A file captured from a camcorder or tape | the file itself, whatever its name |
| A DVD in a drive | the drive's folder (the one holding `VIDEO_TS`) |
| A copy of a DVD | the `.iso` image, or the copied folder |
| A folder of old clips and photos | the folder |

Only DVDs **without copy protection** are accepted, such as discs made by a
camcorder or burnt at home.

Keep the capture as close to the original as you can. Converting it to another
format first only loses detail.

## 3. The easy way: the window

**Video** and **Photo** at the top switch between two screens. For a video the steps
are on the left in the order they happen, the options of the chosen step are on
the right, and the original and the result are in the middle. A photo is done in one
step, so everything there is to set is on the right. **Light** or **Dark** changes the
look; **Settings** holds the hardware options.

### A video

1. Press **Open video** (or drop a file on the window). For a disc or a folder use
   **DVD or folder**; the title is chosen in the *Extract* step.
2. The program looks at a few places and lists what it suggests on the left. Press
   **Use suggestions** to fill them in. Nothing changes until you do.
3. Move the slider under the picture to a scene you care about and press
   **Preview**. Drag the line to compare the original with the result; **Play
   clip** opens the few seconds in your player. It also says how long the whole
   video would take. The number beside Preview is its length (1 to 30 s).
4. Change anything you like and preview again.
5. Press **Start**. **Stop** keeps what is finished; **Continue** carries on.

Not sure what looks best? **Compare 3 ways** restores a short sample in three ways
on your computer, shows them side by side, and says how long the whole video would
take with each. Press **Use these settings** on the one you like. The *suggested*
mark comes from measurements of your video; it cannot judge which looks best, so
trust your eyes.

The result is saved next to the original as `name-enhanced.mp4`. For a DVD drive
or disc folder it goes to your home folder.

### A photo

1. Press **Add photos** or **Add a folder**, or drop photos on the window.
2. Choose the AI model and the size if you want others. *AI strength* below 100%
   mixes in a plain enlargement, *Sharpness* makes edges steeper, and *Brightness*
   lifts the dark parts; the photo shows the brightness as you move it.
3. Press **Enhance**. The result is saved and shown against the original: drag the
   line to compare. With several photos there are **Enhance all** and **Only this one**.

For a large photo, click a part and press **Try this part** to see the settings on that
part only.

Not happy with the result? Change something and press **Enhance** again: both results
are kept, the second as `name-enhanced-2.jxl`. Choose **Replace** to keep only the
newest. **Enhance the result** opens the saved result as a new photo, to enhance it
further. *Enhance all* leaves out photos already done with the same settings.

Results go next to the originals as `name-enhanced.jxl`, or into `folder-enhanced`
when you added a folder. *Save* changes the format and the place.

**SeedVR2** in the list of models draws the most natural detail and is far slower.
The window says how well it suits your computer and about how long your photo will
take, and installs it when you press **Install** (see the README).

**Details** at the bottom shows the matching command and what the program says.

## 4. The same from the command line

```
chitra-enhance -i tape.mp4 --analyze
```

This prints suggested settings and a ready-made command. Add `--preview 5` to that
command to try it first, then run it without. The preview is from the middle;
`--preview-at 90` starts it 90 seconds in. For a photo, `--part 800:600:640:480`
(left, top, width, height) enhances only that part.

To compare three ways of restoring it:

```
chitra-enhance -i tape.mp4 --options
```

The samples go into a `tape-options` folder (`-o` picks another), and the command
for each choice is printed. `--preview 10` makes the samples 10 seconds long.

For a DVD:

```
chitra-enhance -i wedding.iso --list-titles
chitra-enhance -i wedding.iso --analyze
chitra-enhance -i wedding.iso -o wedding.mp4            # the longest title
chitra-enhance -i wedding.iso -o wedding/ --title all   # every title, into a folder
```

## 5. What the settings do

| Setting | Command | When to change it |
|---|---|---|
| Interlaced tape | `--deinterlace auto/on/off` | Leave on *auto*. Force *on* if you still see comb-like teeth on moving edges. |
| Deinterlacing method | `--deinterlacer auto/bwdif/qtgmc` | QTGMC is steadier on tape. It is an optional extra; *auto* uses it once installed (see the README). |
| Keep both half-pictures | `--double-rate` | Smoother movement for handheld footage. Takes about twice as long. |
| Simple denoise | `--denoise off/light/medium/strong` | Raise it only if the picture is visibly grainy. Too much looks painted. |
| Five-frame AI denoising | `--temporal-model`, `--temporal-sigma` | For heavy grain. *Measure now* sets the noise level; lower it if detail disappears. |
| AI upscaler | `--model`, `--scale` | Sharper edges when enlarging. Far slower without a graphics card. |
| FlashVSR | `--model flashvsr`, `--flashvsr-colours source/model` | Looks the sharpest because it invents detail, faces included. Very slow, needs a large NVIDIA card, video only. An optional extra (see the README). Try a preview first. |
| SeedVR2 | `--model seedvr2` | The most natural detail, for photos only. Minutes a photo without a large NVIDIA card. An optional extra: `chitra-enhance models get seedvr2`. |
| AI strength | `--ai-strength 0-100` | Below 100 a plain enlargement is mixed in, for a result closer to the original. |
| Sharpen during AI | `--ai-sharpen 0-100` | Makes edges steeper without bright outlines. Costs almost no time on a graphics card. |
| Sharpen | `--sharpen 0-100` | The same idea after the AI step. Use one of the two. |
| Smooth over time | `--smooth 0-100` | Calms shimmer in fine detail after the AI step. About 50; lower it if moving things look soft. |
| Film grain | `--grain 0-30` | A little (about 3) stops cleaned video looking plastic. |
| Brighten | `--brighten 0-100` | Lifts the dark parts of a video or photo. Black and white stay as they are. |
| Cut black edges | `--crop L:R:T:B` | Removes the black strips at the sides. |
| Soften edge outlines | `--dehalo 0-100` | For bright rims around dark objects. About 40; higher turns soft. |
| Line up colour | `--colour-align BLUE:RED` | For colour spilling above or below objects, common on tape. |
| Correct a colour cast | `--colour-shift BLUE:RED` | If whites look tinted. Not applied automatically: check with a preview. |
| Video quality | `--crf` | Lower is better and bigger. 18 is very good. |
| Encode on | `--encoder auto/gpu/cpu` | *auto* uses an NVIDIA graphics card when it can. *cpu* makes somewhat smaller files and is slower. |
| Video format | `--codec h265/h264/av1/prores` | *h264* plays on the oldest devices. |

## 6. How long it takes

It depends mostly on whether the AI runs on a graphics card. Always use the
estimate from the three options or a preview.

Measured on an NVIDIA RTX 4070 Ti under Windows, standard-definition interlaced
video enlarged 2x with the half-precision (FP16) models, in frames per second:

| What is used | DirectML | 30 minutes of tape | TensorRT (below) | 30 minutes of tape |
|---|---|---|---|---|
| AI upscaler and five-frame AI denoiser | 23 | about 32 minutes | 28 | about 27 minutes |
| AI upscaler with the simple denoise filter | 35 | about 21 minutes | a little faster once running | |

The downloaded FP16 models are chosen on Windows by themselves; full precision
(FP32) is about half the speed and looks the same. 1280 x 720 with both models
runs at about 6 to 7 frames per second. The program uses large tiles when they
fit; set **GPU memory** (`--vram-budget`) to your card's memory if it is under 8 GB.

### Faster on NVIDIA RTX cards (optional)

NVIDIA's TensorRT RTX engine (RTX 30 series or newer) was about a fifth faster
than DirectML with both AI models. It starts more slowly, by a few seconds and once by
half a minute at a new picture size, so it pays off on longer videos. Its
pictures match DirectML's. It is NVIDIA's software under NVIDIA's licence and is
not part of this program. To use it, put these files together in one new folder
(the downloads are ZIP files, whatever their names end in):

1. `onnxruntime.dll` and `onnxruntime_providers_shared.dll`, version 1.25 to
   1.30 (1.30.0 was tested), from `runtimes/win-x64/native` in the
   [Microsoft.ML.OnnxRuntime package](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime/1.30.0).
2. All the DLLs from `TensorRT-RTX-EP-ABI-v0.5.0-cu12.zip` in
   [NVIDIA's plugin release](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/releases/tag/v0.5.0).
3. `cudart64_12.dll` from NVIDIA's
   [CUDA runtime package](https://pypi.org/project/nvidia-cuda-runtime-cu12/#files)
   (the `win_amd64` file).

Then set `ORT_DYLIB_PATH` (in the window: **Settings**, **ONNX Runtime library**) to that
`onnxruntime.dll`. The program finds the plugin beside it and uses it; the log
says `on TensorRT`. This runtime has no DirectML, so a model TensorRT cannot run
falls back to the processor: go back to your DirectML runtime for such a model.

Without a graphics card it is far slower. As one measured example, on a laptop-class processor (Ryzen 7
4700U) with **no** graphics acceleration, a 32-second standard-definition clip took:

- about 4 minutes without AI, keeping both half-pictures;
- about 3 hours with the AI upscaler.

At that speed an hour of tape with AI would take around two weeks. Without a
supported graphics card, use the settings without the AI upscaler for long tapes,
and keep AI for the parts you care most about.

Graphics acceleration is built for NVIDIA cards, Windows (DirectML) and macOS. Of
these, DirectML and TensorRT on an NVIDIA card under Windows have been tried on
real hardware; CUDA, Core ML and TensorRT on Linux have not. AMD and Intel
graphics on Linux are not used yet.

## 7. Stopping, resuming and disk space

- Press **Stop** or Ctrl-C at any time. Run the same job again to carry on from
  the last finished section (30 seconds by default).
- If you changed the settings, the program refuses to mix them with the old work.
  Tick **Start over** (`--restart`) to begin again.
- An existing result is never replaced unless you tick **Replace** (`--force`).
- A DVD title is first copied to your disk, which can need several GB. The copy is
  removed when that title is finished.

## 8. Photos

Give the program a photo instead of a video. It writes a 16-bit `.jxl` or `.png`
and keeps the colour profile and camera information. JPEG XL is read too, so a result
can be enhanced again. Heavily compressed JPEGs can
use a second model for cleaning (`--model-compressed`).

## 9. Using one computer from your others

Put the Enhancer on the computer with the graphics card and send it pictures and
short clips from any device on your [Tailscale](https://tailscale.com) network.

**On Windows**, install it as a service, once, from an administrator PowerShell in
the folder with the program, the ONNX Runtime files and `ffmpeg.exe`:

```
.\install-windows-service.ps1 -Models "$env:LOCALAPPDATA\chitra-enhance\models"
```

Add `-PhotoModel NAME` to use a different model for pictures than for clips.
It then starts with Windows, whoever is signed in. The script prints the address.
The key is the `"key"` line in `C:\ProgramData\ChitraEnhancer\config.json`
(open it as administrator). Run the script again to update; use
`uninstall-windows-service.ps1` to remove it.

**On a phone or any computer**, open the address in a browser, enter the key once,
choose pictures or a clip, and save the result.

**From the command line:**

```
chitra-enhance remote --server ADDRESS:8765 --key-file key.txt --save
chitra-enhance remote photo.jpg another.jpg clip.mp4
```

| | |
|---|---|
| Pictures | JPEG, PNG, WebP or TIFF in, JPEG XL out. Camera details and rotation are kept. Up to 50 MB, and about 30 megapixels when enlarged 2x |
| Clips | Up to 60 seconds and 500 MB, and no more work than a minute of 4K at 60 frames a second once enlarged (so slow motion may need a shorter clip or 2x); MP4 out, with the settings the analysis suggests |
| One at a time | Other jobs wait; a clip can be stopped while it waits or runs (`DELETE /v1/jobs/ID`); uncollected clip results are removed after an hour |
| Safety | Keep the key private. Only your Tailscale devices can reach the service |

Many browsers cannot show JPEG XL: save the file and open it in a photo viewer
that does (such as Chitra).

## 10. When something goes wrong

| Message | What to do |
|---|---|
| ONNX Runtime was not found | Install it (section 1), then run `chitra-enhance models runtime`. |
| this build has no AI model support | Build with `--features onnx`; the install script does this. |
| already exists; use --force | Pick another name, or allow replacing it. |
| holds an unfinished run with other settings | Use **Start over** (`--restart`), or restore the earlier settings. |
| is copy-protected | The disc is protected and cannot be used. |
| this ffmpeg cannot read DVDs | Install ffmpeg 7 or newer built with DVD support (the Arch package has it). |
| Out of GPU memory | The program retries with smaller tiles by itself; you can also lower **GPU memory**. |

To report a problem, see `SECURITY.md` for security issues, otherwise open an issue
on GitHub. Please do not attach private footage.

## 11. Licence

Free software (AGPL-3.0-or-later) with no warranty. **Settings**, **About and licence** in the window, or
`chitra-enhance licences`, shows the notice. Your pictures and videos remain
yours.

