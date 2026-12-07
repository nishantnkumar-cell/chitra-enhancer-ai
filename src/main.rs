use std::path::PathBuf;
use std::sync::atomic::Ordering;

use anyhow::{Context, Result, bail};
use clap::{Parser, ValueEnum};

use chitra_enhance::engine::{Engine, Lanczos};
use chitra_enhance::ffmpeg::{self, Tools};
use chitra_enhance::finish::Finish;
use chitra_enhance::flashvsr::{self, Colours, FlashVsr};
use chitra_enhance::seedvr2::{self, SeedVr2};
use chitra_enhance::video::{
    self, Codec, Deinterlace, Deinterlacer, Denoise, Encoder, Options, Stopped,
};
use chitra_enhance::{analyze, disc, job, options};

/// Accepts an empty path (meaning "not given"), which clap's own parser refuses.
fn any_path(s: &str) -> Result<PathBuf, std::convert::Infallible> {
    Ok(PathBuf::from(s))
}

#[derive(Clone, Copy, Debug)]
struct Edges([u32; 4]);
#[derive(Clone, Copy, Debug)]
struct Shift(i32, i32);

fn parse_crop(s: &str) -> Result<Edges, String> {
    let v: Vec<u32> = s
        .split(':')
        .map(|x| x.parse().map_err(|_| format!("\"{x}\" is not a number")))
        .collect::<Result<_, _>>()?;
    <[u32; 4]>::try_from(v)
        .map(Edges)
        .map_err(|_| "give four numbers, left:right:top:bottom".into())
}

fn parse_shift(s: &str) -> Result<Shift, String> {
    let (a, b) = s.split_once(':').ok_or("give two numbers, blue:red")?;
    let n = |x: &str| {
        x.parse::<i32>()
            .map_err(|_| format!("\"{x}\" is not a number"))
    };
    Ok(Shift(n(a)?, n(b)?))
}

#[derive(Clone, Copy, Debug)]
struct Part([u32; 4]);

fn parse_part(s: &str) -> Result<Part, String> {
    match parse_crop(s) {
        Ok(Edges([_, _, w, h])) if w == 0 || h == 0 => {
            Err("the width and height must be above 0".into())
        }
        Ok(Edges(v)) => Ok(Part(v)),
        Err(_) => Err("give four numbers, left:top:width:height".into()),
    }
}

/// Restore and enlarge old, noisy video (camcorder, tape) on your own computer.
#[derive(Parser, Debug, Clone)]
#[command(
    version,
    about,
    after_help = "Also: `chitra-enhance models` manages the AI models; `chitra-enhance serve` and `remote`\nenhance for other computers on your Tailscale network; `chitra-enhance licences` shows\nthe licence. Free software (AGPL-3.0-or-later) with no warranty."
)]
struct Args {
    /// The video or photo to restore, a folder of them, or a DVD (an .iso image,
    /// a drive, or a folder holding VIDEO_TS).
    #[arg(short, long)]
    input: PathBuf,
    /// Where to write the result (never the input). .mp4, .mkv or .mov; a folder
    /// for a batch or for every title of a DVD. Not needed with --analyze.
    #[arg(short, long, default_value = "", value_parser = any_path)]
    output: PathBuf,
    /// Look at a few places in the video and suggest settings, changing nothing.
    #[arg(long)]
    analyze: bool,
    /// Cut black edges: pixels from the left, right, top and bottom (even
    /// numbers), for example 10:6:0:0. --analyze suggests values.
    #[arg(long, value_name = "L:R:T:B", value_parser = parse_crop)]
    crop: Option<Edges>,
    /// Remove a colour cast: amounts (-40..40) taken from the blue and red
    /// colour channels, for example 6:2. --analyze reports what it sees.
    #[arg(long, value_name = "BLUE:RED", value_parser = parse_shift, allow_hyphen_values = true)]
    colour_shift: Option<Shift>,
    /// Line colour up with the picture: lines (-8..8) the blue and red colour
    /// sit too low, for example 2:3. Common on tape. --analyze suggests values.
    #[arg(long, value_name = "BLUE:RED", value_parser = parse_shift, allow_hyphen_values = true)]
    colour_align: Option<Shift>,
    /// Soften the bright outlines a camera's edge sharpening leaves, 0..100.
    /// About 40 suits typical camcorder tape; higher also softens detail.
    #[arg(long, default_value_t = 0)]
    dehalo: u32,
    /// Brighten dark footage or a dark photo: lifts shadows and middle tones,
    /// 0..100, without moving black or blowing out white. About 20-40 suits
    /// dim indoor tape. --analyze suggests a value for dark videos.
    #[arg(long, default_value_t = 0)]
    brighten: u32,
    /// Sharpen the enlarged picture, 0..100 (contrast-adaptive, brightness
    /// only, before grain is added). About 20 crisps up a soft AI upscale;
    /// much higher also sharpens leftover noise.
    #[arg(long, default_value_t = 0)]
    sharpen: u32,
    /// Steady the enlarged picture over time, 0..100: shimmer in fine detail is
    /// averaged away along the movement in the picture. About 50 suits an AI
    /// model on tape footage. Uses the processor.
    #[arg(long, default_value_t = 0)]
    smooth: u32,
    /// How much of the AI model's result to use, 0..100. Below 100 a plain
    /// enlargement is mixed in, which looks closer to the original.
    #[arg(long, default_value_t = 100, requires = "model", value_parser = clap::value_parser!(u32).range(0..=100))]
    ai_strength: u32,
    /// Sharpen as part of the AI step, 0..100: makes edges steeper without
    /// bright outlines. Done on the graphics card. Use this or --sharpen, not both.
    #[arg(long, default_value_t = 0, requires = "model", value_parser = clap::value_parser!(u32).range(0..=100))]
    ai_sharpen: u32,
    /// DVD only: show the titles on the disc.
    #[arg(long)]
    list_titles: bool,
    /// DVD only: a title number, or "all". Default: the longest title.
    #[arg(long, value_name = "N|all")]
    title: Option<String>,
    /// How many times larger the picture becomes. Default: the model's own
    /// scale, or 2 without a model. A different number resizes the model's result.
    #[arg(long)]
    scale: Option<usize>,
    /// Film grain to put back after cleaning (0 = none, 3 = fine, 8 = strong).
    /// Fully clean video can look plastic. Default 3 when denoising, else 0.
    #[arg(long)]
    grain: Option<u32>,
    /// An ONNX upscaling model (FP16 or FP32, RGB in 0..1, NCHW). Its own scale
    /// is used. Needs ORT_DYLIB_PATH and a build with `--features onnx`.
    /// Or the word `flashvsr`, for video only: it draws new, sharp detail that was
    /// not in the original, faces included, and is very slow. It is an optional
    /// extra to install (see the README).
    /// Or the word `seedvr2`, for photos only: natural new detail, and slow without
    /// an NVIDIA card. Install it with `chitra-enhance models get seedvr2`.
    #[arg(long)]
    model: Option<PathBuf>,
    /// FlashVSR only: whose colours the result has.
    #[arg(long, value_enum, default_value_t = Colours::Source)]
    flashvsr_colours: Colours,
    /// The folder FlashVSR is in, if it is not the usual one.
    #[arg(long, value_name = "FOLDER")]
    flashvsr_folder: Option<PathBuf>,
    /// Where SeedVR2 is installed, if not in the usual folder.
    #[arg(long, value_name = "FOLDER")]
    seedvr2_folder: Option<PathBuf>,
    /// A five-frame video denoising ONNX model (FastDVDnet; see
    /// scripts/export_fastdvdnet.py). It looks at neighbouring frames, so it
    /// removes camcorder noise far better than the single-frame `--denoise`
    /// filter; with it, consider `--denoise off`. Video only.
    #[arg(long)]
    temporal_model: Option<PathBuf>,
    /// Noise level for --temporal-model on a 0..255 scale: 5 faint, 20 clearly
    /// noisy, 40 very noisy. Too high smooths real detail. Default: measured
    /// from the video itself.
    #[arg(long)]
    temporal_sigma: Option<f32>,
    /// Measure the video's noise, print `NOISE <measured> <suggested>` and stop.
    /// The suggested value is what the five-frame denoiser would use.
    #[arg(long)]
    measure_noise: bool,
    /// Try the settings on 1 to 30 seconds from the middle of the video:
    /// writes the short clip to -o plus a before/after picture next to it.
    #[arg(long, value_name = "SECONDS")]
    preview: Option<f64>,
    /// Where --preview starts, in seconds. Default: the middle of the video.
    #[arg(long, value_name = "SECONDS", requires = "preview")]
    preview_at: Option<f64>,
    /// Write one untouched frame from this second of the video to -o (.png),
    /// print `VIDEO width height fps seconds interlaced|progressive` and stop.
    #[arg(long, value_name = "SECONDS")]
    still: Option<f64>,
    /// Photos: enhance only this part, to try the settings quickly. Pixels from
    /// the left and the top, then width and height, for example 800:600:640:480.
    #[arg(long, value_name = "X:Y:W:H", value_parser = parse_part)]
    part: Option<Part>,
    /// Try three ways of restoring the video on a short sample (--preview sets
    /// its length, default 5 seconds), say how long each would take, and print
    /// the command for each. -o names the folder for the samples.
    #[arg(long)]
    options: bool,
    /// Print `PROGRESS done total` lines on stdout (used by the GUI).
    #[arg(long, hide = true)]
    progress: bool,
    /// Accepted but unused in a build without AI support, so that the same
    /// command works with either build.
    #[cfg(not(feature = "onnx"))]
    #[arg(long = "device", hide = true)]
    _device: Option<String>,
    /// Which processor runs the model.
    #[cfg(feature = "onnx")]
    #[arg(long, value_enum, default_value_t = chitra_enhance::onnx::Device::Auto)]
    device: chitra_enhance::onnx::Device,
    /// Graphics memory the model may use, in GB (sets the tile size).
    #[arg(long, default_value_t = 8)]
    vram_budget: usize,
    #[arg(long, value_enum, default_value_t = Denoise::Medium)]
    denoise: Denoise,
    #[arg(long, value_enum, default_value_t = Deinterlace::Auto)]
    deinterlace: Deinterlace,
    /// Who deinterlaces. QTGMC is steadier and cleaner on tape but is an optional
    /// extra to install (see the README).
    #[arg(long, value_enum, default_value_t = Deinterlacer::Auto)]
    deinterlacer: Deinterlacer,
    /// The Python to run QTGMC with, if it is not in the usual place.
    #[arg(long, value_name = "FILE")]
    qtgmc_python: Option<PathBuf>,
    /// Keep both fields of interlaced video: smoother motion, twice the frames.
    #[arg(long)]
    double_rate: bool,
    #[arg(long, value_enum, default_value_t = Codec::H265)]
    codec: Codec,
    /// Who encodes the video. The graphics card (NVIDIA) is several times
    /// faster; the processor makes somewhat smaller files.
    #[arg(long, value_enum, default_value_t = Encoder::Auto)]
    encoder: Encoder,
    /// Video quality (lower is better; codec default if not given).
    #[arg(long)]
    crf: Option<u32>,
    #[arg(long)]
    preset: Option<String>,
    /// Seconds per chunk: the unit that is kept when you stop and resume.
    #[arg(long, default_value_t = 30.0)]
    chunk_seconds: f64,
    /// Throw away an unfinished earlier run and start over.
    #[arg(long)]
    restart: bool,
    /// Keep the work folder after finishing.
    #[arg(long)]
    keep_work: bool,
    /// Path to ffmpeg (ffprobe is looked for beside it).
    #[arg(long)]
    ffmpeg: Option<PathBuf>,
    /// Only report what was found in the input and what would be done.
    #[arg(long)]
    dry_run: bool,
    /// Photos: JPEG XL quality as a distance (1.0 is visually lossless; 0.5
    /// is better, 2.0 smaller).
    #[arg(long, default_value_t = 1.0)]
    jxl_distance: f32,
    /// Replace an existing output file (never the input).
    #[arg(long)]
    force: bool,
    /// Photos: a separate model for heavily compressed JPEGs (quality below
    /// about 85), for instance a JPEG-artifact remover.
    #[arg(long)]
    model_compressed: Option<PathBuf>,
    /// Starting tile size in pixels (default from --vram-budget).
    #[arg(long)]
    tile_size: Option<usize>,
    #[arg(long, hide = true)]
    stop_after_chunks: Option<usize>,
}

#[cfg(feature = "server")]
mod service;

fn main() {
    if let Err(e) = real_main() {
        if let Some(s) = e.downcast_ref::<Stopped>() {
            eprintln!("\n{s}. Run the same command again to carry on.");
            std::process::exit(130);
        }
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

/// Checks that a model file can be used and says what it is.
#[cfg(feature = "onnx")]
fn check_model(p: &std::path::Path) -> Result<String> {
    println!("Checking {} ...", p.display());
    Ok(chitra_enhance::onnx::inspect(p)
        .with_context(|| format!("{} cannot be used as a model", p.display()))?
        .describe())
}

#[cfg(not(feature = "onnx"))]
fn check_model(_: &std::path::Path) -> Result<String> {
    bail!("checking a model needs a build with `--features onnx`")
}

/// `chitra-enhance models list | get [name...] | add <file> | remove <name> | runtime`
fn models_command(args: &[String]) -> Result<()> {
    use chitra_enhance::models;
    let dir = chitra_enhance::job::models_dir().context("cannot work out where models are kept")?;
    match args.first().map(String::as_str) {
        Some("list") | None => {
            println!("Models folder: {}", dir.display());
            let mine: Vec<_> = models::library(&dir)
                .into_iter()
                .filter(|p| {
                    !models::MODELS
                        .iter()
                        .any(|m| p.file_name().is_some_and(|n| n == m.file))
                })
                .collect();
            for m in models::MODELS {
                let state = if models::is_installed(&dir, m) {
                    "installed"
                } else {
                    "not installed"
                };
                println!(
                    "  {:42} {:>5.1} MB  {state}  - {}",
                    m.file,
                    m.bytes as f64 / 1e6,
                    m.what
                );
            }
            if !mine.is_empty() {
                println!("\nYour own models:");
                for p in &mine {
                    println!("  {}", p.display());
                }
            }
            let extra = seedvr2::usual_folder().is_some_and(|f| seedvr2::is_installed(&f));
            println!(
                "\nOptional, for photos: seedvr2 ({})",
                if extra { "installed" } else { "not installed" }
            );
            println!("\nFetch with: chitra-enhance models get [all | part of a name]");
            println!(
                "Add your own: chitra-enhance models add <file.onnx>  (remove: models remove <name>)"
            );
            Ok(())
        }
        Some("get") if args.get(1).is_some_and(|n| n == seedvr2::NAME) => {
            seedvr2::install(args.iter().any(|a| a == "--progress"))
        }
        Some("get") => {
            for m in models::select(&args[1..])? {
                if models::is_installed(&dir, m) {
                    println!("{} is already here", m.file);
                    continue;
                }
                print!("Downloading {} ... ", m.file);
                std::io::Write::flush(&mut std::io::stdout())?;
                let p = models::fetch(&dir, m)?;
                println!("ok, checksum verified: {}", p.display());
            }
            println!(
                "Models are licensed by their authors: see docs/MODEL_LICENCES.md in the repository."
            );
            Ok(())
        }
        Some("add") => {
            let force = args.iter().any(|a| a == "--force");
            let mut rest = args[1..].iter().filter(|a| !a.starts_with("--"));
            let src = PathBuf::from(
                rest.next()
                    .context("usage: models add <file.onnx> [name] [--force]")?,
            );
            if !src.is_file() {
                bail!("{} is not a file", src.display());
            }
            let name = match rest.next() {
                Some(n) => n.clone(),
                None => src
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default(),
            };
            let kind = check_model(&src)?;
            let dest = models::add_to_library(&dir, &src, &name, force)?;
            println!(
                "Added {} - {}.\nUse it with {} {}",
                dest.display(),
                kind,
                if kind.contains("denoiser") {
                    "--temporal-model"
                } else {
                    "--model"
                },
                dest.display()
            );
            Ok(())
        }
        Some("remove") => {
            let name = args.get(1).context("usage: models remove <name>")?;
            if name == seedvr2::NAME {
                return seedvr2::remove();
            }
            let p = models::remove_custom(&dir, name)?;
            println!("Removed {}", p.display());
            Ok(())
        }
        Some("runtime") => {
            match models::find_runtime() {
                Some(p) => println!("ONNX Runtime found: {}", p.display()),
                None => println!("{}", models::RUNTIME_HELP),
            }
            if let Some(p) = models::find_tensorrt_plugin() {
                println!("TensorRT plugin found: {}", p.display());
            }
            Ok(())
        }
        Some(other) => {
            bail!("unknown models command \"{other}\"; use list, get, add, remove or runtime")
        }
    }
}

fn real_main() -> Result<()> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.first().map(String::as_str) == Some("models") {
        return models_command(&argv[1..]);
    }
    if let Some(command @ ("serve" | "remote" | "new-key")) = argv.first().map(String::as_str) {
        #[cfg(feature = "server")]
        return service::command(command, &argv);
        #[cfg(not(feature = "server"))]
        bail!("`{command}` needs a build with `--features server`");
    }
    if matches!(
        argv.first().map(String::as_str),
        Some("licences" | "licenses")
    ) {
        println!("{}", chitra_enhance::legal::notice());
        return Ok(());
    }
    let a = Args::parse();
    if let Some(src) = disc::source(&a.input) {
        return disc_mode(a, src);
    }
    if a.list_titles || a.title.is_some() {
        bail!("--title and --list-titles are for DVDs");
    }
    if a.analyze {
        return analyze_file(&a);
    }
    if a.options {
        return options_file(&a);
    }
    need_output(&a)?;
    if let Some(at) = a.still {
        if !a.input.is_file() || job::is_photo(&a.input) {
            bail!("--still takes a frame from one video or a DVD");
        }
        let tools = Tools::locate(a.ffmpeg.as_deref())?;
        let input = std::path::absolute(&a.input)?;
        let info = ffmpeg::probe(&tools, &input)?;
        return still(&a, &tools, &input, &info, at);
    }
    if a.input.is_dir() {
        return batch(a);
    }
    run_one(a).map(drop)
}

fn need_output(a: &Args) -> Result<()> {
    if a.output.as_os_str().is_empty() {
        bail!("say where to write the result with -o");
    }
    Ok(())
}

/// `--still`: one frame of `input` as it is (only deinterlaced and with square
/// pixels), and what kind of video it is.
fn still(
    a: &Args,
    tools: &Tools,
    input: &std::path::Path,
    info: &ffmpeg::VideoInfo,
    at: f64,
) -> Result<()> {
    if !at.is_finite() || at < 0.0 {
        bail!("--still must be 0 or more seconds");
    }
    let output = std::path::absolute(&a.output)?;
    if !output
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("png"))
    {
        bail!("--still writes a .png");
    }
    chitra_enhance::photo::check_paths(input, &output, a.force)?;
    video::still(tools, input, info, at, &output)?;
    println!(
        "VIDEO {} {} {:.3} {:.3} {}",
        info.width,
        info.height,
        info.fps(),
        info.duration,
        if info.interlaced {
            "interlaced"
        } else {
            "progressive"
        }
    );
    Ok(())
}

/// Which of the downloaded models could be suggested.
fn installed_models() -> (Option<PathBuf>, Option<PathBuf>) {
    let Some(dir) = job::models_dir() else {
        return (None, None);
    };
    // The CPU build of a model is the faster one without a GPU.
    let fp16 = chitra_enhance::models::likely_gpu();
    (
        job::find_upscaler(&dir, fp16),
        job::find_model(&dir, "fastdvdnet", fp16),
    )
}

fn analyze_file(a: &Args) -> Result<()> {
    if !a.input.is_file() || job::is_photo(&a.input) {
        bail!("--analyze looks at one video or a DVD");
    }
    let tools = Tools::locate(a.ffmpeg.as_deref())?;
    let input = std::path::absolute(&a.input)?;
    let info = ffmpeg::probe(&tools, &input)?;
    let samples: Vec<_> = analyze::positions(info.duration)
        .into_iter()
        .map(|p| (input.clone(), p))
        .collect();
    show_analysis(a, &tools, &info, &samples)
}

fn show_analysis(
    a: &Args,
    tools: &Tools,
    info: &ffmpeg::VideoInfo,
    samples: &[(PathBuf, f64)],
) -> Result<()> {
    let (upscaler, denoiser) = installed_models();
    let have = analyze::Available {
        upscaler: upscaler.is_some(),
        denoiser: denoiser.is_some(),
    };
    let r = analyze::run(tools, info, samples, have)?;
    println!(
        "Looked at {} places: {}x{} at {:.3} fps, {:.0} s, {}; noise about {:.1} of 255.",
        r.samples,
        r.width,
        r.height,
        r.fps,
        r.seconds,
        if r.interlaced {
            "interlaced"
        } else {
            "progressive"
        },
        r.noise
    );
    println!("\nSuggested:");
    for line in &r.reasons {
        println!("  - {line}");
    }
    if !r.notes.is_empty() {
        println!("\nAlso seen:");
        for line in &r.notes {
            println!("  - {line}");
        }
    }
    let mut s = job::Settings {
        input: a.input.clone(),
        output: if a.output.as_os_str().is_empty() {
            job::default_output(&a.input)
        } else {
            a.output.clone()
        },
        title: a.title.clone(),
        ..job::Settings::default()
    };
    s.apply(&r.suggestion, upscaler, denoiser);
    println!("\nCommand with these settings (change any of them):");
    println!("  {}", job::command_line(&s.args()));
    println!("Add --preview 5 to try them on a few seconds first.");
    if a.progress {
        println!("ANALYSIS {}", serde_json::to_string(&r)?);
    }
    Ok(())
}

/// The hardware and format the user asked for, as job settings.
fn users_settings(a: &Args) -> chitra_enhance::job::Settings {
    let name = |v: Option<clap::builder::PossibleValue>| v.map(|v| v.get_name().to_string());
    let mut s = chitra_enhance::job::Settings {
        vram_gb: a.vram_budget,
        tile: a.tile_size,
        ..Default::default()
    };
    if let Some(c) = name(a.codec.to_possible_value()) {
        s.codec = c;
    }
    if let Some(e) = name(a.encoder.to_possible_value()) {
        s.encoder = e;
    }
    #[cfg(feature = "onnx")]
    if let Some(d) = name(a.device.to_possible_value()) {
        s.device = d;
    }
    s
}

/// How long each of the three samples is.
fn sample_secs(a: &Args) -> f64 {
    a.preview.unwrap_or(5.0).clamp(1.0, 30.0)
}

fn options_file(a: &Args) -> Result<()> {
    if !a.input.is_file() || job::is_photo(&a.input) {
        bail!("--options looks at one video or a DVD");
    }
    let tools = Tools::locate(a.ffmpeg.as_deref())?;
    let input = std::path::absolute(&a.input)?;
    let info = ffmpeg::probe(&tools, &input)?;
    let samples: Vec<_> = analyze::positions(info.duration)
        .into_iter()
        .map(|p| (input.clone(), p))
        .collect();
    try_options(a, &tools, &info, &samples, &input)
}

/// Analyses the video, tries three ways of restoring a sample from the middle
/// of `source`, and reports them. `info` describes the whole video.
fn try_options(
    a: &Args,
    tools: &Tools,
    info: &ffmpeg::VideoInfo,
    samples: &[(PathBuf, f64)],
    source: &std::path::Path,
) -> Result<()> {
    let (found_up, found_den) = installed_models();
    // Models the user named take the place of the downloaded ones.
    let upscaler = a.model.clone().or(found_up);
    let denoiser = a.temporal_model.clone().or(found_den);
    let ai = cfg!(feature = "onnx");
    let have = analyze::Available {
        upscaler: ai && upscaler.is_some(),
        denoiser: ai && denoiser.is_some(),
    };
    let seen = analyze::run(tools, info, samples, have)?;
    let folder = std::path::absolute(if a.output.as_os_str().is_empty() {
        job::options_folder(&a.input)
    } else {
        a.output.clone()
    })?;
    if folder.is_file() {
        bail!("{} is a file; --options needs a folder", folder.display());
    }
    std::fs::create_dir_all(&folder)?;
    let secs = sample_secs(a);
    let three = options::choices(&seen.suggestion, seen.noise, have);
    // Once per process; a stop ends the whole comparison.
    let _ = ctrlc::set_handler(|| video::STOP.store(true, Ordering::Relaxed));
    let mut offers = Vec::new();
    for (n, choice) in three.into_iter().enumerate() {
        eprintln!("\n== {} of 3: {}. {}", n + 1, choice.title, choice.what);
        if a.progress {
            println!("PROGRESS {n} 3");
        }
        let clip = folder.join(format!("{}-{}.mp4", n + 1, choice.key));
        if clip.exists() && !a.force {
            bail!(
                "{} exists; use --force to replace the earlier samples, or another folder",
                clip.display()
            );
        }
        let mut s = job::Settings {
            input: source.to_path_buf(),
            output: clip.clone(),
            overwrite: true,
            ..users_settings(a)
        };
        s.apply(&choice.settings, upscaler.clone(), denoiser.clone());
        let mut args = s.args();
        args.retain(|x| x != "--progress");
        args.extend(["--preview".into(), format!("{secs}")]);
        let mut one =
            Args::try_parse_from(std::iter::once("chitra-enhance".to_string()).chain(args))?;
        one.ffmpeg = a.ffmpeg.clone();
        one.preset = a.preset.clone();
        let picture = clip.with_extension("compare.png");
        let (speed, error) = match run_one(one) {
            Ok(Some(p)) => {
                let fps = info.fps()
                    * if s.double_rate && info.interlaced {
                        2.0
                    } else {
                        1.0
                    };
                let whole = p.startup + p.per_frame * info.duration * fps;
                (Some((whole, 1.0 / p.per_frame.max(1e-6))), None)
            }
            Ok(None) => (None, Some("no sample was made".to_string())),
            Err(e) if e.downcast_ref::<Stopped>().is_some() => return Err(e),
            Err(e) => {
                eprintln!("  could not be tried: {e:#}");
                (None, Some(format!("{e:#}")))
            }
        };
        offers.push(options::Offer {
            choice,
            speed,
            clip,
            picture,
            error,
        });
    }
    if a.progress {
        println!("PROGRESS 3 3");
    }
    if offers.iter().all(|o| o.speed.is_none()) {
        bail!(
            "none of the three could be tried: {}",
            offers[0].error.as_deref().unwrap_or("unknown reason")
        );
    }
    let together = side_by_side(tools, &offers, &folder.join("together.png"));

    println!(
        "\nThree ways to restore this video ({} places looked at, noise about {:.1} of 255):",
        seen.samples, seen.noise
    );
    for (n, o) in offers.iter().enumerate() {
        println!(
            "\n{}. {}{}\n   {}",
            n + 1,
            o.choice.title,
            if o.choice.recommended {
                "  (suggested for this video)"
            } else {
                ""
            },
            o.choice.what
        );
        match (&o.speed, &o.error) {
            (Some((whole, fps)), _) => println!(
                "   The whole video: {} on this computer ({fps:.1} frames per second)\n   Sample: {}\n   Before/after: {}",
                options::roughly(*whole),
                o.clip.display(),
                o.picture.display()
            ),
            (None, e) => println!(
                "   Could not be tried: {}",
                e.as_deref().unwrap_or("unknown reason")
            ),
        }
        let mut s = job::Settings {
            input: a.input.clone(),
            output: job::default_output(&a.input),
            title: a.title.clone(),
            ..users_settings(a)
        };
        s.apply(&o.choice.settings, upscaler.clone(), denoiser.clone());
        let mut args = s.args();
        args.retain(|x| x != "--progress");
        println!("   To use it: {}", job::command_line(&args));
    }
    if let Some(p) = &together {
        println!(
            "\nThe middle of one frame side by side: {}\n(top left the original, top right 1, bottom left 2, bottom right 3)",
            p.display()
        );
    }
    println!(
        "\nLook at the samples and pick the one you like; every setting can still be changed."
    );
    if a.progress {
        println!(
            "OPTIONS {}",
            serde_json::to_string(&options::Report { offers, together })?
        );
    }
    Ok(())
}

/// One picture of the middle of the same frame: original and the three results.
/// None if any sample is missing or ffmpeg cannot make it.
fn side_by_side(
    tools: &Tools,
    offers: &[options::Offer],
    out: &std::path::Path,
) -> Option<PathBuf> {
    if offers.len() != 3 || offers.iter().any(|o| o.speed.is_none()) {
        return None;
    }
    // Each still is original | result: take the middle of one half.
    let part = |left: &str| {
        format!("crop=trunc(iw/8)*2:trunc(ih/4)*2:{left}:ih/4,pad=iw+4:ih+4:0:0:black")
    };
    let graph = format!(
        "[0:v]split[p][q];[p]{o}[a];[q]{r}[b];[1:v]{r}[c];[2:v]{r}[d];\
         [a][b][c][d]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0",
        o = part("iw/8"),
        r = part("iw*5/8"),
    );
    let mut cmd = std::process::Command::new(&tools.ffmpeg);
    cmd.args(["-v", "error", "-y"]);
    for o in offers {
        cmd.arg("-i").arg(&o.picture);
    }
    let made = cmd
        .args(["-filter_complex", &graph, "-frames:v", "1"])
        .arg(out)
        .status()
        .is_ok_and(|s| s.success());
    made.then(|| out.to_path_buf())
}

/// A DVD: list, analyse, preview or restore its titles. A title is first copied
/// off the disc without re-encoding, then handled like any video.
fn disc_mode(a: Args, src: PathBuf) -> Result<()> {
    let tools = Tools::locate(a.ffmpeg.as_deref())?;
    let src = std::path::absolute(src)?;
    disc::check_support(&tools)?;
    disc::check_unprotected(&src)?;
    let titles = disc::titles(&tools, &src)?;
    if a.list_titles {
        for t in &titles {
            if a.progress {
                println!("TITLE {} {:.0}", t.number, t.seconds);
            } else {
                println!(
                    "Title {:2}: {}:{:02}",
                    t.number,
                    t.seconds as u64 / 60,
                    t.seconds as u64 % 60
                );
            }
        }
        return Ok(());
    }
    let all = a.title.as_deref() == Some("all");
    let chosen: Vec<disc::Title> = match a.title.as_deref() {
        None => disc::longest(&titles).cloned().into_iter().collect(),
        Some("all") => titles
            .iter()
            .filter(|t| t.seconds >= disc::MIN_TITLE_SECONDS)
            .cloned()
            .collect(),
        Some(n) => {
            let n: u32 = n.parse().context("--title takes a number or \"all\"")?;
            let t = titles.iter().find(|t| t.number == n).with_context(|| {
                format!("the disc has no title {n}; it has 1 to {}", titles.len())
            })?;
            vec![t.clone()]
        }
    };
    let first = chosen.first().context("no usable title on the disc")?;
    eprintln!(
        "DVD with {} title(s); using {}",
        titles.len(),
        if all {
            format!("{} of them", chosen.len())
        } else {
            format!("title {} ({:.0} s)", first.number, first.seconds)
        }
    );

    if a.analyze || a.options || a.measure_noise || a.preview.is_some() || a.still.is_some() {
        if all {
            bail!("pick one title with --title for this");
        }
        let tmp = tempfile::tempdir()?;
        if let Some(at) = a.still {
            need_output(&a)?;
            let f = tmp.path().join("still.mkv");
            let from = at.clamp(0.0, (first.seconds - 2.0).max(0.0));
            disc::import(&tools, &src, first.number, Some((from, 2.0)), &f)?;
            let mut info = ffmpeg::probe(&tools, &f)?;
            info.duration = first.seconds;
            return still(&a, &tools, &f, &info, (at - from).max(0.0));
        }
        if a.analyze || a.options {
            let mut samples = Vec::new();
            for (i, at) in analyze::positions(first.seconds).into_iter().enumerate() {
                let f = tmp.path().join(format!("sample{i}.mkv"));
                disc::import(&tools, &src, first.number, Some((at, 3.0)), &f)?;
                samples.push((f, 0.0));
            }
            let mut info = ffmpeg::probe(&tools, &samples[0].0)?;
            info.duration = first.seconds;
            if a.analyze {
                return show_analysis(&a, &tools, &info, &samples);
            }
            let len = sample_secs(&a) + 2.0;
            let middle = tmp.path().join("middle.mkv");
            let start = ((first.seconds - len) / 2.0).max(0.0);
            disc::import(&tools, &src, first.number, Some((start, len)), &middle)?;
            return try_options(&a, &tools, &info, &samples, &middle);
        }
        let len = a.preview.map_or(20.0, |p| p.clamp(1.0, 30.0) + 2.0);
        let last = (first.seconds - len).max(0.0);
        let start = a.preview_at.map_or(last / 2.0, |at| at.clamp(0.0, last));
        let f = tmp.path().join("sample.mkv");
        disc::import(&tools, &src, first.number, Some((start, len)), &f)?;
        let mut one = a.clone();
        one.preview_at = one.preview_at.map(|at| at - start);
        one.input = f;
        if one.output.as_os_str().is_empty() {
            if a.preview.is_some() {
                bail!("say where to write the preview with -o");
            }
            one.output = tmp.path().join("unused.mp4");
        }
        return run_one(one).map(drop);
    }

    need_output(&a)?;
    let output = std::path::absolute(&a.output)?;
    if all {
        std::fs::create_dir_all(&output).context("--title all needs a folder for -o")?;
    }
    let stem = src
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "dvd".into());
    let mut failed = Vec::new();
    for t in &chosen {
        let out = if all {
            output.join(format!("{stem}-title{:02}.mp4", t.number))
        } else {
            output.clone()
        };
        if out.exists() && !a.force {
            if all {
                eprintln!("Title {} is already done, skipping", t.number);
                continue;
            }
            bail!(
                "{} already exists; use --force to replace it, or choose another name",
                out.display()
            );
        }
        match disc_title(&a, &tools, &src, t, &out) {
            Ok(()) => {}
            Err(e) if !all || e.downcast_ref::<Stopped>().is_some() => return Err(e),
            Err(e) => {
                eprintln!("  title {} FAILED: {e:#}", t.number);
                failed.push(t.number.to_string());
            }
        }
    }
    if !failed.is_empty() {
        bail!("these titles failed: {}", failed.join(", "));
    }
    Ok(())
}

fn disc_title(
    a: &Args,
    tools: &Tools,
    src: &std::path::Path,
    t: &disc::Title,
    out: &std::path::Path,
) -> Result<()> {
    // Kept beside the result until it is finished, so a stopped run resumes
    // without reading the disc again.
    let copy = out.with_extension(format!("title{:02}.source.mkv", t.number));
    let reusable = copy.is_file()
        && ffmpeg::probe(tools, &copy).is_ok_and(|i| (i.duration - t.seconds).abs() < 2.0);
    if !reusable {
        eprintln!("Copying title {} off the disc ...", t.number);
        disc::import(tools, src, t.number, None, &copy)?;
    }
    let mut one = a.clone();
    one.input = copy.clone();
    one.output = out.to_path_buf();
    run_one(one)?;
    if !a.keep_work && !a.dry_run && a.preview.is_none() {
        let _ = std::fs::remove_file(&copy);
    }
    Ok(())
}

/// Every photo and video in a folder, one after the other, into another folder.
/// A file whose result already exists is skipped, so an interrupted batch picks
/// up where it stopped (and an interrupted video resumes inside its own work folder).
fn batch(a: Args) -> Result<()> {
    if a.preview.is_some() || a.measure_noise || a.options || a.part.is_some() {
        bail!("--preview, --options, --part and --measure-noise work on one file at a time");
    }
    if a.output.is_file() {
        bail!(
            "{} is a file; a folder is needed for a batch",
            a.output.display()
        );
    }
    std::fs::create_dir_all(&a.output)?;
    if a.output.canonicalize()? == a.input.canonicalize()? {
        bail!("the output folder must not be the input folder");
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(&a.input)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && (job::is_photo(p) || job::is_video(p)))
        .collect();
    files.sort();
    if files.is_empty() {
        bail!("no photos or videos in {}", a.input.display());
    }
    let (mut done, mut skipped, mut failed) = (0, 0, Vec::new());
    for (i, f) in files.iter().enumerate() {
        let name = job::default_output(f);
        let out = a.output.join(name.file_name().unwrap_or_default());
        eprintln!("\n[{}/{}] {}", i + 1, files.len(), f.display());
        if out.exists() && !a.force {
            eprintln!("  already done ({}), skipping", out.display());
            skipped += 1;
            continue;
        }
        let mut one = a.clone();
        one.input = f.clone();
        one.output = out;
        match run_one(one) {
            Ok(_) => done += 1,
            Err(e) if e.downcast_ref::<Stopped>().is_some() => return Err(e),
            Err(e) => {
                eprintln!("  FAILED: {e:#}");
                failed.push(f.display().to_string());
            }
        }
    }
    eprintln!(
        "\nBatch finished: {done} done, {skipped} skipped, {} failed",
        failed.len()
    );
    if !failed.is_empty() {
        bail!(
            "{} of {} files failed: {}",
            failed.len(),
            files.len(),
            failed.join(", ")
        );
    }
    Ok(())
}

/// Restores one file as asked. A preview returns what it made.
fn run_one(mut a: Args) -> Result<Option<video::Preview>> {
    if !a.input.is_file() {
        bail!("{} is not a file", a.input.display());
    }
    // Absolute paths can never be mistaken for an ffmpeg option (a name that
    // starts with "-"), and make "output is the input" comparisons reliable.
    a.input = std::path::absolute(&a.input)?;
    a.output = std::path::absolute(&a.output)?;
    if a.output.exists() && !a.restart && a.output == a.input {
        bail!("the output must not be the input");
    }
    if let Some(s) = a.scale
        && !(1..=4).contains(&s)
    {
        bail!("--scale must be 1 to 4");
    }
    if a.preview.is_some_and(|p| !(1.0..=30.0).contains(&p)) {
        bail!("--preview must be 1 to 30 seconds");
    }
    if a.preview_at.is_some_and(|p| !p.is_finite() || p < 0.0) {
        bail!("--preview-at must be 0 or more seconds");
    }
    if a.temporal_sigma
        .is_some_and(|v| !(0.0..=100.0).contains(&v))
    {
        bail!("--temporal-sigma must be 0 to 100");
    }
    if a.grain.is_some_and(|g| g > 30) {
        bail!("--grain must be 0 to 30");
    }
    video::REPORT_PROGRESS.store(a.progress, Ordering::Relaxed);
    if job::is_photo(&a.input) {
        return photo_mode(&a).map(|()| None);
    }
    if a.part.is_some() {
        bail!("--part is for photos; a video has --preview");
    }
    let tools = Tools::locate(a.ffmpeg.as_deref())?;
    let info = ffmpeg::probe(&tools, &a.input)?;
    eprintln!(
        "Input: {}x{} at {:.3} fps, {:.1} s, {}{}",
        info.width,
        info.height,
        info.fps(),
        info.duration,
        if info.interlaced {
            "interlaced"
        } else {
            "progressive"
        },
        if info.has_audio { ", with audio" } else { "" }
    );
    let mut o = Options {
        input: a.input.clone(),
        output: a.output.clone(),
        tools,
        denoise: a.denoise,
        deinterlace: a.deinterlace,
        qtgmc: None,
        double_rate: a.double_rate,
        codec: a.codec,
        on_gpu: false,
        crf: a.crf,
        preset: a.preset.clone(),
        chunk_secs: a.chunk_seconds,
        restart: a.restart,
        keep_work: a.keep_work,
        grain: a
            .grain
            .unwrap_or(if a.denoise == Denoise::Off { 0 } else { 3 }),
        stop_after_chunks: a.stop_after_chunks,
        crop: a.crop.map(|c| c.0),
        colour_shift: a.colour_shift.map(|s| (s.0, s.1)),
        colour_align: a.colour_align.map(|s| (s.0, s.1)),
        dehalo: a.dehalo,
        brighten: a.brighten,
        sharpen: a.sharpen,
        smooth: a.smooth,
    };
    o.check_picture(&info)?;
    o.choose_deinterlacer(a.deinterlacer, a.qtgmc_python.clone(), &info)?;
    let mut engine = make_engine(&a, a.model.as_deref(), false)?;
    let (w, h) = o.frame_size(&info);
    let n = engine.scale();
    o.choose_encoder(a.encoder, w * n, h * n)?;
    let measured = if a.temporal_sigma.is_none()
        && (a.measure_noise || a.temporal_model.is_some() || a.dry_run)
    {
        chitra_enhance::noise::estimate_video(&o, &info)?
    } else {
        None
    };
    // FastDVDnet does best when told the noise is somewhat stronger than it is
    // (tuned on three test clips: the best setting was 1.5-2x the measured level).
    let suggested = measured.map(|v| (v * 1.6).clamp(3.0, 60.0));
    if a.measure_noise {
        match (measured, suggested) {
            (Some(m), Some(u)) => println!("NOISE {m:.1} {u:.0}"),
            _ => println!("NOISE none"),
        }
        return Ok(None);
    }
    #[cfg_attr(not(feature = "onnx"), allow(unused_variables))]
    let sigma = match (a.temporal_sigma, measured, suggested) {
        (Some(v), ..) => v,
        (None, Some(m), Some(u)) => {
            eprintln!(
                "Measured noise level: about {m:.0} (0-255 scale); using {u:.0} for the denoiser"
            );
            u
        }
        (None, ..) if a.temporal_model.is_some() || a.dry_run => {
            eprintln!("Could not measure the noise level; using 15");
            15.0
        }
        _ => 15.0,
    };
    let mut temporal: Option<Box<dyn chitra_enhance::temporal::Temporal>> = match &a.temporal_model
    {
        #[cfg(feature = "onnx")]
        Some(m) => Some(Box::new(chitra_enhance::onnx::OnnxDenoiser::load(
            m,
            a.device,
            a.vram_budget * 1024,
            a.tile_size,
            sigma,
        )?)),
        #[cfg(not(feature = "onnx"))]
        Some(_) => bail!(
            "this build has no AI model support: rebuild with `cargo build --release --features onnx`"
        ),
        None => None,
    };
    eprintln!("Deinterlacing: {}", o.describe_deinterlacer(&info));
    eprintln!("Filters: {}", o.decode_filters(&info));
    if let Some(t) = &temporal {
        eprintln!("Temporal denoiser: {}", t.describe());
    }
    eprintln!("Engine: {}", engine.describe());
    eprintln!("Encoding on the {}", o.describe_encoder());
    if a.dry_run {
        return Ok(None);
    }
    // Once per process: a batch runs this for every file.
    let _ = ctrlc::set_handler(|| video::STOP.store(true, Ordering::Relaxed));
    if let Some(secs) = a.preview {
        if o.output.exists() && !a.force {
            bail!(
                "{} exists; a preview would replace it (use --force, or another name)",
                o.output.display()
            );
        }
        let p = video::preview(
            &o,
            engine.as_mut(),
            temporal.as_deref_mut(),
            &info,
            secs,
            a.preview_at,
        )?;
        let mins = p.whole.as_secs().div_ceil(60);
        eprintln!(
            "Preview clip: {}\nBefore/after picture: {}\nThe whole video would take about {} h {:02} min at this speed.",
            p.clip.display(),
            p.compare.display(),
            mins / 60,
            mins % 60
        );
        return Ok(Some(p));
    }
    if o.output.exists() && !a.force {
        bail!(
            "{} already exists; use --force to replace it, or choose another name",
            o.output.display()
        );
    }
    let s = video::run(&o, engine.as_mut(), temporal.as_deref_mut(), &info)?;
    eprintln!(
        "Done: {} frames in {} chunks ({} resumed) in {:.0} s -> {}",
        s.frames,
        s.chunks,
        s.resumed,
        s.seconds,
        o.output.display()
    );
    eprintln!("Time at work, stages overlapping: {}", s.busy);
    Ok(None)
}

/// What enlarges the picture: the model with the adjustments asked for, or a
/// plain resize.
fn make_engine(a: &Args, model: Option<&std::path::Path>, photo: bool) -> Result<Box<dyn Engine>> {
    let Some(model) = model else {
        return Ok(Box::new(Lanczos::new(a.scale.unwrap_or(2))));
    };
    let finish = Finish {
        strength: a.ai_strength,
        sharpen: a.ai_sharpen,
    };
    if model.as_os_str() == flashvsr::NAME {
        if photo {
            bail!("FlashVSR is for video only; choose another --model for photos");
        }
        return Ok(Box::new(FlashVsr::new(
            a.flashvsr_folder.clone(),
            a.scale.unwrap_or(2),
            a.flashvsr_colours,
            finish,
        )?));
    }
    if model.as_os_str() == seedvr2::NAME {
        if !photo {
            bail!("SeedVR2 is for photos only here; choose another --model for video");
        }
        let engine = SeedVr2::new(a.seedvr2_folder.clone(), a.scale.unwrap_or(2))?;
        return Ok(chitra_enhance::finish::Finished::wrap(
            Box::new(engine),
            finish,
        ));
    }
    #[cfg(feature = "onnx")]
    {
        use chitra_enhance::engine::Rescaled;
        use chitra_enhance::finish::Finished;
        let memory = a.vram_budget * 1024;
        let mut e = chitra_enhance::onnx::OnnxEngine::load(model, a.device, memory, a.tile_size)?;
        let target = a.scale.unwrap_or(e.scale());
        // Photos are adjusted afterwards, at full precision.
        let done = !photo && e.adjust(target, finish);
        let engine = Rescaled::wrap(Box::new(e), target);
        Ok(if done {
            engine
        } else {
            Finished::wrap(engine, finish)
        })
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (model, photo, finish);
        bail!(
            "this build has no AI model support: rebuild with `cargo build --release --features onnx`"
        )
    }
}

fn photo_mode(a: &Args) -> Result<()> {
    use chitra_enhance::{inspector, photo};
    let bytes = std::fs::read(&a.input)?;
    let mut model = a.model.clone();
    if let Some(info) = inspector::inspect(&bytes) {
        let tier = info.tier();
        eprintln!(
            "JPEG {}x{}, quality about {}, {:?} chroma: {}",
            info.width,
            info.height,
            info.estimated_quality(),
            info.subsampling,
            match tier {
                inspector::Tier::Clean => "clean, upscaling only",
                inspector::Tier::Compressed => "compressed, artifacts will be cleaned",
            }
        );
        if tier == inspector::Tier::Compressed
            && let Some(m) = &a.model_compressed
        {
            model = Some(m.clone());
        }
    }
    let mut engine = make_engine(a, model.as_deref(), true)?;
    eprintln!("Engine: {}", engine.describe());
    let o = photo::Options {
        input: a.input.clone(),
        output: a.output.clone(),
        jxl_distance: a.jxl_distance,
        force: a.force,
        part: a.part.map(|Part(p)| p),
        brighten: a.brighten,
    };
    if a.dry_run {
        photo::check_paths(&o.input, &o.output, o.force)?;
        return Ok(());
    }
    let s = photo::run(&o, &bytes, engine.as_mut())?;
    eprintln!(
        "Done: {}x{} -> {}x{}, {} KB -> {}",
        s.in_size.0,
        s.in_size.1,
        s.out_size.0,
        s.out_size.1,
        s.bytes / 1024,
        a.output.display()
    );
    Ok(())
}
