# Release notes

## 0.2.1: updated libraries

No new features. The window library (eframe 0.38) and several smaller
libraries (ureq, sha2, ctrlc) are brought up to date, and the window code is
adjusted for eframe's renamed functions. Nothing should look or behave
differently.

## 0.2.0: first release

Restores old camcorder, tape and DVD footage, and photos, on your own computer.
Nothing is uploaded.

- Deinterlacing, noise removal (including a five-frame AI denoiser), an AI
  upscaler, tape repairs (colour line-up, edge outlines), cropping.
- DVD images, drives and folders (discs without copy protection only).
- **Three options to choose from:** your own footage restored three ways, side by
  side, with the time each would take.
- Suggested settings from samples of your footage; previews with a time estimate.
- Stop and carry on later; whole folders; photos to 16-bit JPEG XL or PNG.
- **Natural** is the AI upscaler used unless you choose another. AI strength and
  sharpening set how much of it you see, and brightening lifts dark pictures.
- Smoothing over time that follows movement, for noisy tapes.
- Photos have one simple screen, and a result can be opened and enhanced again.
- A window, light or dark, and a command line.
- Encodes on an NVIDIA graphics card when it can.
- Optional extras, installed separately: **QTGMC** (better deinterlacing),
  **FlashVSR** (sharp video that invents detail, faces included) and **SeedVR2**
  (the most natural detail for photos, also invented). See `README.md`.
- Send pictures and short clips from your other devices over Tailscale; on
  Windows it can run as a service.
- Sound stays in step with the picture: chunks hold whole frames (NTSC video
  no longer gains a frame at each join) and variable-frame-rate clips from
  phones come out at their real length.

### Before you start

- Install **FFmpeg** and **ONNX Runtime** (1.22 or newer) yourself; neither is in
  the download.
- Fetch the AI models with `chitra-enhance models get all`.
- See `USER_GUIDE.md`.

### What has been tested

- On Linux by hand, on the processor only. SeedVR2 took 3 min 35 s to double a
  480 x 320 photo there.
- On Windows 11 from the command line with an NVIDIA RTX 4070 Ti, standard
  definition, both AI models: about 23 frames per second with DirectML, about 28
  with NVIDIA's TensorRT RTX plugin (an optional extra; see the guide).
- **Not tried on real hardware:** the Windows window, macOS, CUDA, and AMD or Intel
  graphics.
- Without a graphics card the AI upscaler is very slow: about 3 hours for a
  32-second standard-definition clip on a laptop-class processor.

### Licence

AGPL-3.0-or-later, with no warranty. Notices for the libraries and fonts built
in are in `THIRD_PARTY_LICENCES.txt`; the complete source, libraries included,
is the `source` file in the same release.
