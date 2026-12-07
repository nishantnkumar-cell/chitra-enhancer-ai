//! Restoring a video: decode with ffmpeg (deinterlace, denoise, square pixels),
//! improve and enlarge every frame with the engine, encode with ffmpeg.
//!
//! The work is cut into **chunks** of a few seconds. Each chunk is decoded,
//! processed and encoded on its own into `<output>.work/chunk_NNNNN.mkv`, and a
//! `state.json` next to them lists the chunks that are complete. Stopping
//! (Ctrl-C) discards only the chunk in progress; running the same command again
//! carries on with the first chunk that is not complete. When every chunk is
//! done they are joined without re-encoding and the original audio is added.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::ScopedJoinHandle;
use std::time::{Duration, Instant, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use clap::ValueEnum;
use indicatif::{ProgressBar, ProgressStyle};
use serde::{Deserialize, Serialize};

use crate::engine::Engine;
use crate::ffmpeg::{Tools, VideoInfo};
use crate::infer::{plane_from_rgb8, rgb8_from_plane};
use crate::qtgmc;
use crate::smooth::Smoother;
use crate::temporal::{Temporal, Window};

/// When set, `PROGRESS done total` lines are printed on stdout (for the GUI).
pub static REPORT_PROGRESS: AtomicBool = AtomicBool::new(false);

fn report(bar: &ProgressBar) {
    if REPORT_PROGRESS.load(Ordering::Relaxed) {
        println!("PROGRESS {} {}", bar.position(), bar.length().unwrap_or(0));
    }
}

/// Set by Ctrl-C (or in tests): the chunk in progress is dropped and the run ends.
pub static STOP: AtomicBool = AtomicBool::new(false);

/// The run was stopped; `chunks_done` chunks are kept for the next run.
#[derive(Debug)]
pub struct Stopped {
    pub chunks_done: usize,
    pub chunks_total: usize,
}

impl std::fmt::Display for Stopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "stopped with {} of {} chunks done",
            self.chunks_done, self.chunks_total
        )
    }
}

impl std::error::Error for Stopped {}

/// How much noise to remove before enlarging (ffmpeg `hqdn3d`: spatial and
/// temporal, which is what tape and camcorder noise calls for).
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Denoise {
    Off,
    Light,
    Medium,
    Strong,
}

impl Denoise {
    fn filter(self) -> Option<&'static str> {
        match self {
            Denoise::Off => None,
            Denoise::Light => Some("hqdn3d=1.5:1.5:4:4"),
            Denoise::Medium => Some("hqdn3d=4:3:8:6"),
            Denoise::Strong => Some("hqdn3d=7:6:12:10"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Deinterlace {
    /// When the file says its fields are interlaced.
    Auto,
    On,
    Off,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Codec {
    H265,
    H264,
    Av1,
    Prores,
}

/// Who writes the finished video.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Encoder {
    /// The graphics card if it can, else the processor.
    Auto,
    /// An NVIDIA graphics card: several times faster, somewhat larger files.
    Gpu,
    /// The processor: slower, the smallest files for the quality.
    Cpu,
}

#[derive(Clone, Copy, Debug, PartialEq, ValueEnum)]
pub enum Deinterlacer {
    /// QTGMC if it is installed, else bwdif.
    Auto,
    /// ffmpeg's own: fast and always there.
    Bwdif,
    /// Steadier and cleaner on tape, slower; an optional extra (see the README).
    Qtgmc,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub input: PathBuf,
    pub output: PathBuf,
    pub tools: Tools,
    pub denoise: Denoise,
    pub deinterlace: Deinterlace,
    /// The Python that runs QTGMC in place of ffmpeg's deinterlacer (see
    /// `choose_deinterlacer`).
    pub qtgmc: Option<PathBuf>,
    /// Keep both fields of interlaced video (twice the frame rate).
    pub double_rate: bool,
    pub codec: Codec,
    /// Encode on the graphics card (see `choose_encoder`).
    pub on_gpu: bool,
    pub crf: Option<u32>,
    pub preset: Option<String>,
    pub chunk_secs: f64,
    /// Ignore and delete an unfinished earlier run.
    pub restart: bool,
    pub keep_work: bool,
    /// Film grain strength put back before encoding (0 = none).
    pub grain: u32,
    /// Pixels to cut from the source picture: left, right, top, bottom.
    pub crop: Option<[u32; 4]>,
    /// Amounts subtracted from the two colour channels (blue, red) to remove a
    /// colour cast.
    pub colour_shift: Option<(i32, i32)>,
    /// Lines the colour sits too low (blue, red): it is moved up by this much.
    pub colour_align: Option<(i32, i32)>,
    /// How strongly to soften the bright outlines left by a camera's edge
    /// sharpening, 0 (off) to 100.
    pub dehalo: u32,
    /// How much to brighten the picture by lifting the shadows and middle
    /// tones, 0 (off) to 100. Black and white stay where they are.
    pub brighten: u32,
    /// How much to sharpen the enlarged picture (contrast-adaptive, on the
    /// brightness only), 0 (off) to 100.
    pub sharpen: u32,
    /// How much to steady the enlarged picture over time (see `smooth`), 0 (off)
    /// to 100.
    pub smooth: u32,
    /// For tests: stop (as if by Ctrl-C) after this many chunks of this run.
    pub stop_after_chunks: Option<usize>,
}

#[derive(Debug)]
pub struct Summary {
    pub frames: u64,
    pub chunks: usize,
    /// Chunks found complete from an earlier run.
    pub resumed: usize,
    pub seconds: f64,
    pub busy: Busy,
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct State {
    version: u32,
    input_size: u64,
    input_mtime: u64,
    settings: String,
    chunks: usize,
    done: Vec<usize>,
}

fn work_dir(output: &Path) -> PathBuf {
    let mut name = output.file_name().unwrap_or_default().to_os_string();
    name.push(".work");
    output.with_file_name(name)
}

fn chunk_name(i: usize) -> String {
    format!("chunk_{i:05}.mkv")
}

fn ext(p: &Path) -> String {
    p.extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default()
}

impl Options {
    fn interlaced(&self, info: &VideoInfo) -> bool {
        match self.deinterlace {
            Deinterlace::On => true,
            Deinterlace::Off => false,
            Deinterlace::Auto => info.interlaced,
        }
    }

    /// The video as it is after cropping.
    fn cropped(&self, info: &VideoInfo) -> VideoInfo {
        let mut c = info.clone();
        if let Some([l, r, t, b]) = self.crop {
            c.width = info.width.saturating_sub(l.saturating_add(r));
            c.height = info.height.saturating_sub(t.saturating_add(b));
        }
        c
    }

    /// Why the crop or colour settings cannot be used with this video, if so.
    pub fn check_picture(&self, info: &VideoInfo) -> Result<()> {
        if let Some(c) = self.crop {
            if c.iter().any(|v| v % 2 != 0) {
                bail!("--crop values must be even numbers");
            }
            let left = self.cropped(info);
            if left.width < 16 || left.height < 16 {
                bail!(
                    "--crop leaves {}x{} of a {}x{} picture; at least 16x16 must remain",
                    left.width,
                    left.height,
                    info.width,
                    info.height
                );
            }
        }
        if let Some((u, v)) = self.colour_shift
            && [u, v].iter().any(|x| !(-40..=40).contains(x))
        {
            bail!("--colour-shift values must be -40 to 40");
        }
        if let Some((u, v)) = self.colour_align
            && [u, v].iter().any(|x| !(-8..=8).contains(x))
        {
            bail!("--colour-align values must be -8 to 8");
        }
        if self.dehalo > 100 {
            bail!("--dehalo must be 0 to 100");
        }
        if self.brighten > 100 {
            bail!("--brighten must be 0 to 100");
        }
        if self.sharpen > 100 {
            bail!("--sharpen must be 0 to 100");
        }
        if self.smooth > 100 {
            bail!("--smooth must be 0 to 100");
        }
        Ok(())
    }

    /// The size of the frames the engine receives: square pixels, even sides.
    pub fn frame_size(&self, info: &VideoInfo) -> (usize, usize) {
        let (w, h) = self.cropped(info).square_size();
        ((w & !1) as usize, (h & !1) as usize)
    }

    /// `frame_size` as (width, height) numbers.
    pub fn frame_dims(&self, info: &VideoInfo) -> (usize, usize) {
        self.frame_size(info)
    }

    /// The frame rate of the result.
    fn out_fps(&self, info: &VideoInfo) -> (u32, u32) {
        let mul = if self.interlaced(info) && self.double_rate {
            2
        } else {
            1
        };
        (info.fps_num * mul, info.fps_den)
    }

    /// ffmpeg's `-vf` for decoding: deinterlace first (everything after wants
    /// whole frames), then denoise, then square pixels, then raw RGB.
    pub fn decode_filters(&self, info: &VideoInfo) -> String {
        let mut f: Vec<String> = Vec::new();
        if self.interlaced(info) {
            let mode = if self.double_rate {
                "send_field"
            } else {
                "send_frame"
            };
            f.push(format!("bwdif=mode={mode}:parity=auto:deint=all"));
        }
        f.push(self.repair_filters(info));
        f.join(",")
    }

    /// The part of `decode_filters` that comes after deinterlacing.
    fn repair_filters(&self, info: &VideoInfo) -> String {
        let mut f: Vec<String> = Vec::new();
        let cut = self.cropped(info);
        if let Some([l, _, t, _]) = self.crop {
            f.push(format!("crop={}:{}:{l}:{t}", cut.width, cut.height));
        }
        if let Some(d) = self.denoise.filter() {
            f.push(d.to_string());
        }
        // The tape repairs work on separate brightness and colour planes.
        let align = self.colour_align.filter(|&a| a != (0, 0));
        let tint = self.colour_shift.filter(|&t| t != (0, 0));
        if align.is_some() || tint.is_some() || self.dehalo > 0 || self.brighten > 0 {
            f.push("format=yuv444p".into());
        }
        // After denoising, so the noise is not lifted along with the shadows.
        if self.brighten > 0 {
            f.push(brighten_filter(self.brighten));
        }
        if let Some((u, v)) = align {
            f.push(format!("chromashift=cbv={}:crv={}", -u, -v));
        }
        if let Some((u, v)) = tint {
            f.push(format!(
                "lutyuv=u=clip(val-({u})\\,0\\,255):v=clip(val-({v})\\,0\\,255)"
            ));
        }
        if self.dehalo > 0 {
            f.push(dehalo_filter(self.dehalo));
        }
        let (sw, sh) = cut.square_size();
        if (sw, sh) != (cut.width, cut.height) {
            f.push(format!("scale={sw}:{sh}:flags=lanczos"));
        }
        let (ew, eh) = self.frame_size(info);
        if (ew as u32, eh as u32) != (sw, sh) {
            f.push(format!("crop={ew}:{eh}:0:0"));
        }
        f.push("setsar=1".into());
        f.push("format=rgb24".into());
        f.join(",")
    }

    /// ffmpeg arguments for the finished, enlarged frames: sharpening (on
    /// the brightness only, so colour noise is left alone), then fine
    /// temporal grain, which must not be sharpened.
    fn encode_filters(&self) -> Vec<String> {
        let mut f = Vec::new();
        if self.sharpen > 0 {
            f.push(format!(
                "format=yuv444p,cas=strength={:.2}:planes=1",
                f64::from(self.sharpen) / 100.0
            ));
        }
        if self.grain > 0 {
            f.push(format!("noise=alls={}:allf=t+u", self.grain));
        }
        if f.is_empty() {
            return f;
        }
        vec!["-vf".into(), f.join(",")]
    }

    /// The NVENC encoder for the format, its default quality number and how much
    /// higher its numbers are than the processor encoder's for the same quality
    /// (VMAF on a restored tape: hevc_nvenc 22 matches x265 18, h264_nvenc 20
    /// matches x264 16).
    fn card_encoder(&self) -> Option<(&'static str, u32, u32)> {
        match self.codec {
            Codec::H265 => Some(("hevc_nvenc", 18, 4)),
            Codec::H264 => Some(("h264_nvenc", 16, 4)),
            Codec::Av1 => Some(("av1_nvenc", 28, 0)),
            Codec::Prores => None,
        }
    }

    fn card_args(&self) -> Option<Vec<String>> {
        let (name, usual, more) = self.card_encoder()?;
        let quality = (self.crf.unwrap_or(usual) + more).min(51).to_string();
        let mut a: Vec<String> = ["-c:v", name, "-preset", "p5", "-tune", "hq"]
            .map(String::from)
            .to_vec();
        // Without a high limit the card's own one (about 10 Mbit/s for HD)
        // overrules the quality asked for.
        for v in [
            "-rc", "vbr", "-b:v", "0", "-maxrate", "400M", "-bufsize", "800M",
        ] {
            a.push(v.into());
        }
        a.extend(["-cq".into(), quality]);
        for v in ["-spatial-aq", "1", "-temporal-aq", "1", "-pix_fmt"] {
            a.push(v.into());
        }
        a.push(match self.codec {
            Codec::H264 => "yuv420p".into(),
            _ => "p010le".into(),
        });
        Some(a)
    }

    /// Decides whether the graphics card encodes, by having it encode a few empty
    /// frames of the real size: a card, its driver and ffmpeg all have a say.
    pub fn choose_encoder(&mut self, want: Encoder, w: usize, h: usize) -> Result<()> {
        self.on_gpu = false;
        if want == Encoder::Cpu {
            return Ok(());
        }
        let name = self.codec.to_possible_value();
        let name = name.as_ref().map_or("this format", |v| v.get_name());
        // An encoder preset is one of the processor encoder's.
        let works = match self.card_args() {
            Some(args) if self.preset.is_none() => Command::new(&self.tools.ffmpeg)
                .args(["-v", "quiet", "-nostdin", "-f", "lavfi", "-i"])
                .arg(format!("color=s={w}x{h}:r=25"))
                .args(["-frames:v", "5"])
                .args(args)
                .args(["-f", "null", "-"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success()),
            _ => false,
        };
        if !works && want == Encoder::Gpu {
            bail!(
                "the graphics card cannot encode {name} at {w}x{h} here \
                 (it needs an NVIDIA card, its driver, an ffmpeg with NVENC, and no --preset); \
                 use --encoder cpu or auto"
            );
        }
        self.on_gpu = works;
        Ok(())
    }

    /// For the log.
    pub fn describe_deinterlacer(&self, info: &VideoInfo) -> &'static str {
        match (self.interlaced(info), &self.qtgmc) {
            (false, _) => "not needed",
            (true, Some(_)) => "QTGMC",
            (true, None) => "bwdif",
        }
    }

    /// Settles who deinterlaces. Asking for QTGMC where it cannot run is an error;
    /// with `Auto` ffmpeg does it instead.
    pub fn choose_deinterlacer(
        &mut self,
        want: Deinterlacer,
        python: Option<PathBuf>,
        info: &VideoInfo,
    ) -> Result<()> {
        self.qtgmc = None;
        if want == Deinterlacer::Bwdif || !self.interlaced(info) {
            return Ok(());
        }
        let found = python.or_else(|| qtgmc::usual_python().filter(|p| p.exists()));
        let Some(p) = found else {
            if want == Deinterlacer::Qtgmc {
                bail!("QTGMC is not installed (see \"Better deinterlacing\" in the README)");
            }
            return Ok(());
        };
        let fits = if info.width.is_multiple_of(4) && info.height.is_multiple_of(4) {
            qtgmc::check(&p)
        } else {
            Err(anyhow!("QTGMC needs a width and height that divide by 4"))
        };
        match fits {
            Ok(()) => self.qtgmc = Some(p),
            Err(e) if want == Deinterlacer::Qtgmc => return Err(e),
            Err(e) => eprintln!("{e}. Deinterlacing with bwdif instead."),
        }
        Ok(())
    }

    /// Starts the programs that turn part of the video into RGB frames, in the
    /// order the picture passes through them. The last one's output is to be read.
    fn start_decoder(&self, info: &VideoInfo, start: f64, span: Span) -> Result<Vec<Child>> {
        let (num, den) = self.out_fps(info);
        let ffmpeg = || {
            let mut c = Command::new(&self.tools.ffmpeg);
            c.args(["-v", "error"]);
            c.stdout(Stdio::piped()).stderr(Stdio::inherit());
            c
        };
        let pairs = if num == info.fps_num { 1 } else { 2 };
        // The sound is copied from the start of the file, so the pictures must start
        // there too: until the first one is due, it is repeated.
        let missing = if start == 0.0 && !matches!(span, Span::Seconds(_)) {
            (info.lead * info.fps()).round() as u64 * pairs
        } else {
            0
        };
        // Time stamps start at 0 again first: whether ffmpeg fills such a gap
        // itself differs between files and versions.
        let wait = if missing > 0 {
            format!(",setpts=PTS-STARTPTS,tpad=start={missing}:start_mode=clone")
        } else {
            String::new()
        };
        // With QTGMC ffmpeg first only unpacks: bare frames with their top field
        // first, in the colour matrix assumed for video that does not name one.
        let (filters, rate, pix_fmt) = match self.qtgmc {
            None => (self.decode_filters(info) + &wait, (num, den), "rgb24"),
            Some(_) => (
                "fieldorder=tff,scale=interl=1:out_color_matrix=bt601:out_range=tv,format=yuv420p"
                    .into(),
                (info.fps_num, info.fps_den),
                "yuv420p",
            ),
        };
        // Started early, with what comes before `start` dropped.
        let early = start.min(SEEK_MARGIN);
        let filters = if early > 0.0 {
            format!("trim=start={early:.6},setpts=PTS-{early:.6}/TB,{filters}")
        } else {
            filters
        };
        let mut dec = ffmpeg();
        dec.args(["-nostdin", "-ss", &format!("{:.6}", start - early)]);
        if let Span::Seconds(d) = span {
            dec.args(["-t", &format!("{:.6}", early + d)]);
        }
        dec.arg("-i")
            .arg(&self.input)
            .args(["-an", "-sn", "-vf", &filters])
            // Frames at exactly the rate the encoder is told: ffmpeg would
            // otherwise pick the stream's nominal rate, and a variable-rate source
            // (phones, screen recordings) would come out at another length than
            // its sound.
            .args(["-fps_mode", "cfr", "-r", &format!("{}/{}", rate.0, rate.1)]);
        if let Span::Frames(n) = span {
            let n = match self.qtgmc {
                None => n,
                Some(_) => (n.saturating_sub(missing) / pairs).max(1),
            };
            dec.args(["-frames:v", &n.to_string()]);
        }
        let dec = dec
            .args(["-f", "rawvideo", "-pix_fmt", pix_fmt, "-"])
            .spawn()
            .context("cannot start the ffmpeg decoder")?;
        let mut all = vec![dec];
        let Some(python) = &self.qtgmc else {
            return Ok(all);
        };
        let size = (info.width, info.height);
        let mut next = |mut c: Command, what: &'static str| -> Result<()> {
            let from = all.last_mut().and_then(|c| c.stdout.take());
            let started = from
                .context("no decoder output")
                .and_then(|from| c.stdin(from).spawn().context(what));
            match started {
                Ok(c) => all.push(c),
                Err(e) => {
                    kill(&mut all.iter_mut().collect::<Vec<_>>());
                    return Err(e);
                }
            }
            Ok(())
        };
        let mut q = qtgmc::command(python, size, rate, pairs == 2);
        // VapourSynth lists every old plugin it skips, so its messages are only
        // shown by the check beforehand.
        q.stdout(Stdio::piped()).stderr(Stdio::inherit());
        next(q, "cannot start QTGMC")?;
        let mut tidy = ffmpeg();
        tidy.args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s"])
            .arg(format!("{}x{}", size.0, size.1))
            .args(["-r", &format!("{num}/{den}"), "-i", "-"])
            .args(["-vf", &(self.repair_filters(info) + &wait)])
            .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]);
        next(tidy, "cannot start the ffmpeg filters")?;
        Ok(all)
    }

    pub fn describe_encoder(&self) -> &'static str {
        if self.on_gpu {
            "graphics card"
        } else {
            "processor"
        }
    }

    fn codec_args(&self) -> Vec<String> {
        if self.on_gpu
            && let Some(args) = self.card_args()
        {
            return args;
        }
        let s = |v: &str| v.to_string();
        match self.codec {
            Codec::H264 => vec![
                s("-c:v"),
                s("libx264"),
                s("-preset"),
                self.preset.clone().unwrap_or_else(|| "slow".into()),
                s("-crf"),
                self.crf.unwrap_or(16).to_string(),
                s("-pix_fmt"),
                s("yuv420p"),
            ],
            Codec::H265 => vec![
                s("-c:v"),
                s("libx265"),
                s("-preset"),
                self.preset.clone().unwrap_or_else(|| "medium".into()),
                s("-crf"),
                self.crf.unwrap_or(18).to_string(),
                s("-pix_fmt"),
                s("yuv420p10le"),
                s("-x265-params"),
                s("log-level=error"),
            ],
            Codec::Av1 => vec![
                s("-c:v"),
                s("libsvtav1"),
                s("-preset"),
                self.preset.clone().unwrap_or_else(|| "6".into()),
                s("-crf"),
                self.crf.unwrap_or(28).to_string(),
                s("-pix_fmt"),
                s("yuv420p10le"),
            ],
            Codec::Prores => vec![
                s("-c:v"),
                s("prores_ks"),
                s("-profile:v"),
                s("3"),
                s("-pix_fmt"),
                s("yuv422p10le"),
            ],
        }
    }

    /// Everything that must be the same for chunks of two runs to belong together.
    fn settings_key(
        &self,
        info: &VideoInfo,
        engine: &dyn Engine,
        temporal: Option<&dyn Temporal>,
    ) -> String {
        format!(
            "v5|{}|{:?}|{:?}|{}|{:?}{}|{:?}|{:?}|{}|{}|{}|{}|{:?}|{:?}|{:?}|{}|{}|{}|{}",
            self.input.display(),
            self.denoise,
            self.deinterlace,
            format_args!(
                "{}{}",
                self.double_rate,
                if self.qtgmc.is_some() { " qtgmc" } else { "" }
            ),
            self.codec,
            if self.on_gpu { " gpu" } else { "" },
            self.crf,
            self.preset,
            self.chunk_secs,
            self.grain,
            temporal.map_or("none".to_string(), |t| t.describe()),
            format_args!("{} {}x{}", engine.describe(), info.width, info.height),
            self.crop,
            self.colour_shift,
            self.colour_align,
            self.dehalo,
            self.brighten,
            self.sharpen,
            self.smooth,
        )
    }
}

fn file_stamp(p: &Path) -> Result<(u64, u64)> {
    let m = std::fs::metadata(p).with_context(|| format!("cannot read {}", p.display()))?;
    let t = m
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    Ok((m.len(), t))
}

fn save_state(work: &Path, state: &State) -> Result<()> {
    let tmp = work.join("state.json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(state)?)?;
    std::fs::rename(&tmp, work.join("state.json"))?;
    Ok(())
}

/// Reads one raw frame; false at a clean end of the stream.
fn read_frame(r: &mut impl Read, buf: &mut [u8]) -> Result<bool> {
    let mut n = 0;
    while n < buf.len() {
        let k = r.read(&mut buf[n..])?;
        if k == 0 {
            if n == 0 {
                return Ok(false);
            }
            bail!("the decoder stopped in the middle of a frame");
        }
        n += k;
    }
    Ok(true)
}

fn kill(children: &mut [&mut Child]) {
    for c in children {
        let _ = c.kill();
        let _ = c.wait();
    }
}

/// Frames that may wait between two stages: enough to ride out an uneven one
/// without holding much memory.
const QUEUE: usize = 3;

/// How long each stage was working (not waiting for another one). The stages
/// run at the same time, so the longest one sets the speed.
#[derive(Clone, Copy, Debug, Default)]
pub struct Busy {
    /// Waiting for ffmpeg to decode and filter.
    pub decode: Duration,
    pub denoise: Duration,
    pub enlarge: Duration,
    pub smooth: Duration,
    /// Waiting for ffmpeg to take the frames and encode them.
    pub encode: Duration,
    /// From the start of the first chunk to its first finished frame.
    pub startup: Duration,
}

impl std::fmt::Display for Busy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "decoding {:.0} s, AI denoising {:.0} s, enlarging {:.0} s, smoothing {:.0} s, \
             encoding {:.0} s",
            self.decode.as_secs_f64(),
            self.denoise.as_secs_f64(),
            self.enlarge.as_secs_f64(),
            self.smooth.as_secs_f64(),
            self.encode.as_secs_f64()
        )
    }
}

/// Decoder to the next stage, until the stream ends or nobody is listening.
fn read_stage(mut from: impl Read, len: usize, to: SyncSender<Vec<u8>>) -> Result<Duration> {
    let mut busy = Duration::ZERO;
    while !STOP.load(Ordering::Relaxed) {
        let mut frame = vec![0u8; len];
        let started = Instant::now();
        let got = read_frame(&mut from, &mut frame)?;
        busy += started.elapsed();
        if !got || to.send(frame).is_err() {
            break;
        }
    }
    Ok(busy)
}

/// The five-frame denoiser. Its frames trail the decoder by a couple, and the
/// last ones come out when the input ends.
fn denoise_stage(
    t: &mut dyn Temporal,
    (w, h): (usize, usize),
    from: Receiver<Vec<u8>>,
    to: SyncSender<Vec<u8>>,
) -> Result<Duration> {
    let mut busy = Duration::ZERO;
    let mut win = Window::new();
    loop {
        let frame = from.recv().ok();
        if STOP.load(Ordering::Relaxed) {
            return Ok(busy);
        }
        let last = frame.is_none();
        let started = Instant::now();
        if let Some(f) = frame {
            win.push(plane_from_rgb8(&f, w, h));
        }
        busy += started.elapsed();
        loop {
            let started = Instant::now();
            let Some(around) = win.next(last) else {
                break;
            };
            let clean = rgb8_from_plane(&t.denoise(&around)?);
            win.advance();
            busy += started.elapsed();
            if to.send(clean).is_err() {
                return Ok(busy);
            }
        }
        if last {
            return Ok(busy);
        }
    }
}

/// Passes on each frame as it was and enlarged.
fn enlarge_stage(
    engine: &mut dyn Engine,
    (w, h): (usize, usize),
    from: Receiver<Vec<u8>>,
    to: SyncSender<(Vec<u8>, Vec<u8>)>,
) -> Result<Duration> {
    let mut busy = Duration::ZERO;
    for frame in from {
        if STOP.load(Ordering::Relaxed) {
            break;
        }
        let started = Instant::now();
        let better = engine.process(&frame, w, h)?;
        busy += started.elapsed();
        if to.send((frame, better)).is_err() {
            break;
        }
    }
    Ok(busy)
}

/// Steadies the enlarged frames, or just passes them on.
fn smooth_stage(
    mut smoother: Option<Smoother>,
    from: Receiver<(Vec<u8>, Vec<u8>)>,
    to: SyncSender<Vec<u8>>,
) -> Duration {
    let mut busy = Duration::ZERO;
    let Some(smoother) = &mut smoother else {
        for (_, big) in from {
            if to.send(big).is_err() {
                break;
            }
        }
        return busy;
    };
    loop {
        let frame = from.recv().ok();
        let last = frame.is_none();
        let mut started = Instant::now();
        if let Some((small, big)) = frame {
            smoother.push(&small, big);
        }
        while !STOP.load(Ordering::Relaxed)
            && let Some(steady) = smoother.pull(last)
        {
            busy += started.elapsed();
            if to.send(steady).is_err() {
                return busy;
            }
            started = Instant::now();
        }
        if last || STOP.load(Ordering::Relaxed) {
            return busy;
        }
    }
}

fn finished<T>(stage: ScopedJoinHandle<'_, T>) -> T {
    stage
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

/// In some files (DVD, transport streams) ffmpeg cannot find the exact place and
/// starts with the next whole picture after it, up to a second late. So it is sent
/// this many seconds before the place.
const SEEK_MARGIN: f64 = 3.0;

/// How much of the video a chunk takes from its start.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Span {
    Seconds(f64),
    /// Exactly this many frames: chunks that meet without a frame lost or
    /// repeated, whatever the frame rate.
    Frames(u64),
    ToEnd,
}

/// Whole frames in a chunk. When both fields are kept, two frames come from each
/// frame of the source, and a chunk must not start between them.
fn frames_per_chunk(secs: f64, fps: f64, doubled: bool) -> u64 {
    let pairs = if doubled { 2.0 } else { 1.0 };
    ((secs * fps / pairs).round().max(1.0) * pairs) as u64
}

/// Where chunk `i` of `per_chunk` frames starts, and how much it takes. A
/// chunk starts a quarter frame before its first frame, so that rounding
/// never drops that frame and the frame before it is not taken.
fn chunk_span(i: usize, chunks: usize, per_chunk: u64, fps: f64) -> (f64, Span) {
    let first = i as u64 * per_chunk;
    let start = if i == 0 {
        0.0
    } else {
        (first as f64 - 0.25) / fps
    };
    let span = if i + 1 == chunks {
        Span::ToEnd
    } else {
        Span::Frames(per_chunk)
    };
    (start, span)
}

/// Decodes, improves and encodes one chunk into `part`; returns its frame count.
#[allow(clippy::too_many_arguments)]
fn run_chunk(
    o: &Options,
    info: &VideoInfo,
    engine: &mut dyn Engine,
    temporal: Option<&mut (dyn Temporal + 'static)>,
    start: f64,
    span: Span,
    part: &Path,
    bar: &ProgressBar,
    busy: &mut Busy,
) -> Result<u64> {
    let (w, h) = o.frame_size(info);
    let s = engine.scale();
    let (ow, oh) = (w * s, h * s);
    let (fn_, fd) = o.out_fps(info);
    let mut dec = o.start_decoder(info, start, span)?;
    let mut enc = Command::new(&o.tools.ffmpeg)
        .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"])
        .args([
            "-s",
            &format!("{ow}x{oh}"),
            "-r",
            &format!("{fn_}/{fd}"),
            "-i",
            "-",
        ])
        .args(o.encode_filters())
        .args(o.codec_args())
        .args(["-an", "-f", "matroska"])
        .arg(part)
        .stdin(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .context("cannot start the ffmpeg encoder")?;

    let smoother = (o.smooth > 0).then(|| Smoother::new(w, h, s, o.smooth));
    let begun = Instant::now();
    let out = dec.last_mut().and_then(|c| c.stdout.take());
    let out = out.context("no decoder output")?;
    let mut sink = enc.stdin.take().context("no encoder input")?;
    let mut frames = 0u64;
    let mut encoder_gone = false;
    let worked: Result<()> = std::thread::scope(|s| {
        let (raw_to, raw) = sync_channel(QUEUE);
        let (pair_to, pair) = sync_channel(QUEUE);
        let (big_to, big) = sync_channel::<Vec<u8>>(QUEUE);
        let reader = s.spawn(move || read_stage(out, w * h * 3, raw_to));
        let (cleaner, clean) = match temporal {
            Some(t) => {
                let (clean_to, clean) = sync_channel(QUEUE);
                let stage = s.spawn(move || denoise_stage(t, (w, h), raw, clean_to));
                (Some(stage), clean)
            }
            None => (None, raw),
        };
        let enlarger = s.spawn(move || enlarge_stage(engine, (w, h), clean, pair_to));
        let steadier = s.spawn(move || smooth_stage(smoother, pair, big_to));
        // Leaving this loop drops `big`, which stops the stages one by one.
        for better in big {
            if STOP.load(Ordering::Relaxed) {
                break;
            }
            let started = Instant::now();
            if busy.startup.is_zero() {
                busy.startup = begun.elapsed();
            }
            if sink.write_all(&better).is_err() {
                // The encoder died: its own message is on screen.
                encoder_gone = true;
                break;
            }
            busy.encode += started.elapsed();
            frames += 1;
            bar.inc(1);
            report(bar);
        }
        busy.smooth += finished(steadier);
        let enlarged = finished(enlarger);
        let cleaned = cleaner.map(finished).transpose();
        let read = finished(reader);
        busy.enlarge += enlarged?;
        busy.denoise += cleaned?.unwrap_or_default();
        busy.decode += read?;
        Ok(())
    });
    drop(sink);
    if STOP.load(Ordering::Relaxed) {
        kill(&mut dec.iter_mut().chain([&mut enc]).collect::<Vec<_>>());
        let _ = std::fs::remove_file(part);
        return Err(Stopped {
            chunks_done: 0,
            chunks_total: 0,
        }
        .into());
    }
    if let Err(e) = worked {
        kill(&mut dec.iter_mut().chain([&mut enc]).collect::<Vec<_>>());
        return Err(e);
    }
    if encoder_gone {
        kill(&mut dec.iter_mut().collect::<Vec<_>>());
        let e = enc.wait()?;
        bail!("the ffmpeg encoder failed ({e})");
    }
    let d = dec
        .iter_mut()
        .map(Child::wait)
        .collect::<std::io::Result<Vec<_>>>()?;
    let e = enc.wait()?;
    // One that fails takes those before it along, so the last is the cause.
    if let Some(i) = d.iter().rposition(|d| !d.success()) {
        let who = if i == 1 {
            "QTGMC"
        } else {
            "the ffmpeg decoder"
        };
        bail!("{who} failed ({})", d[i]);
    }
    if !e.success() {
        bail!("the ffmpeg encoder failed ({e})");
    }
    Ok(frames)
}

/// Joins the chunks without re-encoding and adds the original audio.
fn assemble(o: &Options, info: &VideoInfo, work: &Path, chunks: usize) -> Result<()> {
    let list = work.join("list.txt");
    let mut text = String::new();
    // The last chunk is empty when the video is a little shorter than it says.
    let empty = |i: &usize| {
        work.join(chunk_name(*i))
            .metadata()
            .is_ok_and(|m| m.len() == 0)
    };
    for i in (0..chunks).filter(|i| !empty(i)) {
        text.push_str(&format!("file '{}'\n", chunk_name(i)));
    }
    std::fs::write(&list, text)?;
    let container = ext(&o.output);
    let mp4ish = matches!(container.as_str(), "mp4" | "m4v" | "mov");
    let mut cmd = Command::new(&o.tools.ffmpeg);
    cmd.args(["-v", "error", "-y", "-f", "concat", "-safe", "0", "-i"])
        .arg(&list)
        .arg("-i")
        .arg(&o.input)
        .args(["-map", "0:v:0", "-map", "1:a?", "-c:v", "copy"]);
    if mp4ish && o.codec == Codec::H265 {
        cmd.args(["-tag:v", "hvc1"]);
    }
    if info.has_audio {
        if mp4ish {
            cmd.args(["-c:a", "aac", "-b:a", "192k"]);
        } else {
            cmd.args(["-c:a", "copy"]);
        }
    }
    if mp4ish {
        cmd.args(["-movflags", "+faststart"]);
    }
    let status = cmd
        .arg(&o.output)
        .stderr(Stdio::inherit())
        .status()
        .context("cannot start ffmpeg to join the chunks")?;
    if !status.success() {
        bail!("ffmpeg could not join the chunks ({status})");
    }
    Ok(())
}

/// Largest enlarged frame, in pixels (about 11K x 6K): frame buffers, the
/// model's working memory and the tile accumulator all grow with it.
pub const MAX_OUTPUT_PIXELS: u64 = 100_000_000;

fn check_output_size(o: &Options, info: &VideoInfo, scale: usize) -> Result<()> {
    o.check_picture(info)?;
    let (w, h) = o.frame_size(info);
    let px = (w as u64) * (h as u64) * (scale as u64) * (scale as u64);
    if px > MAX_OUTPUT_PIXELS {
        bail!(
            "{}x{} enlarged {scale}x is {px} pixels a frame; the limit is {MAX_OUTPUT_PIXELS}. Use a smaller --scale",
            w * scale,
            h * scale
        );
    }
    Ok(())
}

/// Lifts the shadows and middle tones of the brightness with a gamma curve
/// over video range (16..235): black stays black and white stays white, so
/// nothing is blown out. Strength 100 is gamma 2 (middle grey 25% -> 50%).
fn brighten_filter(strength: u32) -> String {
    let exponent = 100.0 / (100.0 + f64::from(strength));
    format!("lutyuv=y=if(between(val\\,16\\,235)\\,16+219*pow((val-16)/219\\,{exponent:.4})\\,val)")
}

/// Sideways smoothing of the brightness that cancels a camera's edge
/// sharpening: nine taps that taper off, blended in by `strength` (1..=100).
/// The tap shape was fitted to the edge response measured on real tape (an
/// overshoot of a third falls to 7% at full strength; 40 keeps detail).
/// Weights that jump out at a distance would echo thin lines, so they taper.
fn dehalo_filter(strength: u32) -> String {
    let s = strength.min(100);
    let [a, b, c, d] = [s * 8 / 10, s * 7 / 10, s * 7 / 10, s * 6 / 10];
    let mid = 1000 - 2 * (a + b + c + d);
    format!("convolution=0m='{d} {c} {b} {a} {mid} {a} {b} {c} {d}':0mode=row:0rdiv=0.001")
}

/// What `preview` made.
pub struct Preview {
    pub clip: PathBuf,
    /// A still: the original on the left, the result on the right.
    pub compare: PathBuf,
    /// How long the whole video would take at the speed of this preview.
    pub whole: std::time::Duration,
    /// Seconds before the first frame came out (loading and warming up).
    pub startup: f64,
    /// Seconds each further frame took.
    pub per_frame: f64,
}

/// Splits a sample's time into the one-off start and the pace after it. Too few
/// frames to tell them apart: it is all pace, which errs on the slow side.
fn pace(total: f64, first: f64, frames: u64) -> (f64, f64) {
    if frames >= 10 && first > 0.0 && first < total {
        (first, (total - first) / (frames - 1) as f64)
    } else {
        (0.0, total / frames.max(1) as f64)
    }
}

/// Writes the frame at `at` seconds to `out`, untouched apart from combining the
/// fields of interlaced video and making the pixels square.
pub fn still(tools: &Tools, input: &Path, info: &VideoInfo, at: f64, out: &Path) -> Result<()> {
    let (w, h) = info.square_size();
    let mut filters = String::new();
    if info.interlaced {
        filters.push_str("bwdif=mode=send_frame:parity=auto:deint=all,");
    }
    filters.push_str(&format!("scale={w}:{h}:flags=lanczos,setsar=1"));
    // The very end often holds no whole frame.
    let mut at = at.min((info.duration - 0.5).max(0.0));
    loop {
        let st = Command::new(&tools.ffmpeg)
            .args(["-v", "error", "-y", "-ss", &format!("{at:.3}"), "-i"])
            .arg(input)
            .args([
                "-map",
                "0:v:0",
                "-vf",
                &filters,
                "-frames:v",
                "1",
                "-update",
                "1",
            ])
            .arg(out)
            .stdin(Stdio::null())
            .status()
            .context("cannot start ffmpeg")?;
        if st.success() && out.metadata().is_ok_and(|m| m.len() > 0) {
            return Ok(());
        }
        if at == 0.0 {
            bail!("ffmpeg could not read a frame of the video ({st})");
        }
        at = 0.0;
    }
}

/// Processes only `secs` seconds (from `at`, or else the middle), with the real
/// settings, so they can be judged in seconds instead of hours. The clip has
/// no audio and nothing is resumable; the still compares one frame.
pub fn preview(
    o: &Options,
    engine: &mut dyn Engine,
    temporal: Option<&mut (dyn Temporal + 'static)>,
    info: &VideoInfo,
    secs: f64,
    at: Option<f64>,
) -> Result<Preview> {
    if secs <= 0.0 {
        bail!("--preview needs a number of seconds above 0");
    }
    check_output_size(o, info, engine.scale())?;
    if o.input == o.output {
        bail!("the output must not be the input");
    }
    let dur = secs.min(info.duration);
    let last = (info.duration - dur).max(0.0);
    let start = at.map_or(last / 2.0, |at| at.clamp(0.0, last));
    let (fn_, fd) = o.out_fps(info);
    let total = (dur * fn_ as f64 / fd as f64).ceil() as u64;
    let bar = ProgressBar::with_draw_target(Some(total), indicatif::ProgressDrawTarget::hidden());
    let part = o.output.with_extension("preview.part.mkv");
    let started = Instant::now();
    let mut busy = Busy::default();
    let made = run_chunk(
        o,
        info,
        engine,
        temporal,
        start,
        Span::Seconds(dur),
        &part,
        &bar,
        &mut busy,
    )
    .inspect_err(|_| _ = std::fs::remove_file(&part))?;
    let (startup, per_frame) = pace(
        started.elapsed().as_secs_f64(),
        busy.startup.as_secs_f64(),
        made,
    );
    let all_frames = info.duration * f64::from(fn_) / f64::from(fd);
    let whole = std::time::Duration::from_secs_f64(startup + per_frame * all_frames);

    let mp4ish = matches!(ext(&o.output).as_str(), "mp4" | "m4v" | "mov");
    let mut cmd = Command::new(&o.tools.ffmpeg);
    cmd.args(["-v", "error", "-y", "-i"])
        .arg(&part)
        .args(["-c", "copy"]);
    if mp4ish && o.codec == Codec::H265 {
        cmd.args(["-tag:v", "hvc1"]);
    }
    if mp4ish {
        cmd.args(["-movflags", "+faststart"]);
    }
    let st = cmd.arg(&o.output).status().context("cannot start ffmpeg")?;
    let _ = std::fs::remove_file(&part);
    if !st.success() {
        bail!("ffmpeg could not write the preview clip ({st})");
    }

    // One frame from the middle, before and after, side by side.
    let (w, h) = o.frame_size(info);
    let (ow, oh) = (w * engine.scale(), h * engine.scale());
    let mut plain = o.clone();
    plain.denoise = Denoise::Off;
    plain.colour_shift = None;
    plain.colour_align = None;
    plain.dehalo = 0;
    plain.brighten = 0;
    let compare = o.output.with_extension("compare.png");
    let graph = format!(
        "[0:v]{},scale={ow}:{oh}:flags=neighbor,setsar=1[a];[1:v]scale={ow}:{oh},setsar=1[b];[a][b]hstack",
        plain.decode_filters(info).replace(",format=rgb24", "")
    );
    let st = Command::new(&o.tools.ffmpeg)
        .args(["-v", "error", "-y", "-ss"])
        .arg(format!("{:.3}", start + dur / 2.0))
        .arg("-i")
        .arg(&o.input)
        .arg("-ss")
        .arg(format!("{:.3}", dur / 2.0))
        .arg("-i")
        .arg(&o.output)
        .args(["-filter_complex", &graph, "-frames:v", "1"])
        .arg(&compare)
        .status()
        .context("cannot start ffmpeg")?;
    if !st.success() {
        bail!("ffmpeg could not make the before/after picture ({st})");
    }
    Ok(Preview {
        clip: o.output.clone(),
        compare,
        whole,
        startup,
        per_frame,
    })
}

/// Restores `o.input` into `o.output` with `engine`, resuming an unfinished run.
pub fn run(
    o: &Options,
    engine: &mut dyn Engine,
    mut temporal: Option<&mut (dyn Temporal + 'static)>,
    info: &VideoInfo,
) -> Result<Summary> {
    let started = Instant::now();
    if !(1.0..=86_400.0).contains(&o.chunk_secs) {
        bail!("--chunk-seconds must be 1 to 86400");
    }
    check_output_size(o, info, engine.scale())?;
    if o.input == o.output {
        bail!("the output must not be the input");
    }
    // Chunks hold a whole number of frames, so they join without a frame
    // repeated or lost (29.97 frames a second makes 899.1 in 30 s).
    let fps = o.out_fps(info).0 as f64 / o.out_fps(info).1 as f64;
    let total_frames = ((info.duration * fps).round() as u64).max(1);
    let per_chunk = frames_per_chunk(o.chunk_secs, fps, o.double_rate && o.interlaced(info));
    let chunks = total_frames.div_ceil(per_chunk) as usize;
    let work = work_dir(&o.output);
    let (size, mtime) = file_stamp(&o.input)?;
    let settings = o.settings_key(info, engine, temporal.as_deref());

    if o.restart && work.exists() {
        std::fs::remove_dir_all(&work)?;
    }
    std::fs::create_dir_all(&work)?;
    let state_path = work.join("state.json");
    let mut state = match std::fs::read(&state_path) {
        Ok(b) => {
            let s: State = serde_json::from_slice(&b)
                .context("the unfinished run's state is unreadable; use --restart")?;
            if s.settings != settings
                || s.input_size != size
                || s.input_mtime != mtime
                || s.chunks != chunks
            {
                bail!(
                    "{} holds an unfinished run with other settings or another input; \
                     run with --restart to throw it away and start over",
                    work.display()
                );
            }
            s
        }
        Err(_) => State {
            version: 1,
            input_size: size,
            input_mtime: mtime,
            settings,
            chunks,
            done: Vec::new(),
        },
    };
    // A chunk counts only if its file is there.
    state.done.retain(|&i| work.join(chunk_name(i)).exists());
    let resumed = state.done.len();
    save_state(&work, &state)?;

    let bar = ProgressBar::new(total_frames);
    bar.set_style(
        ProgressStyle::with_template(
            "{bar:40.cyan/blue} {pos}/{len} frames  {per_sec}  eta {eta}  {msg}",
        )
        .unwrap_or_else(|_| ProgressStyle::default_bar()),
    );
    bar.set_position(resumed as u64 * per_chunk);
    report(&bar);
    if resumed > 0 {
        eprintln!("Carrying on: {resumed} of {chunks} chunks were already done.");
    }

    let mut frames = 0u64;
    let mut busy = Busy::default();
    let mut this_run = 0usize;
    for i in 0..chunks {
        if state.done.contains(&i) {
            continue;
        }
        if STOP.load(Ordering::Relaxed) {
            bar.abandon();
            return Err(Stopped {
                chunks_done: state.done.len(),
                chunks_total: chunks,
            }
            .into());
        }
        let (start, span) = chunk_span(i, chunks, per_chunk, fps);
        bar.set_message(format!("chunk {}/{chunks}", i + 1));
        let part = work.join(format!("chunk_{i:05}.part.mkv"));
        match run_chunk(
            o,
            info,
            engine,
            temporal.as_deref_mut(),
            start,
            span,
            &part,
            &bar,
            &mut busy,
        ) {
            // The encoder leaves a broken file when it is given no frames.
            Ok(0) if i > 0 => std::fs::write(&part, [])?,
            Ok(n) => frames += n,
            Err(e) if e.downcast_ref::<Stopped>().is_some() => {
                bar.abandon();
                return Err(Stopped {
                    chunks_done: state.done.len(),
                    chunks_total: chunks,
                }
                .into());
            }
            Err(e) => {
                let _ = std::fs::remove_file(&part);
                return Err(e);
            }
        }
        std::fs::rename(&part, work.join(chunk_name(i)))?;
        state.done.push(i);
        save_state(&work, &state)?;
        this_run += 1;
        if o.stop_after_chunks == Some(this_run) {
            STOP.store(true, Ordering::Relaxed);
        }
    }
    bar.finish_with_message("joining");
    assemble(o, info, &work, chunks)?;
    if !o.keep_work {
        let _ = std::fs::remove_dir_all(&work);
    }
    Ok(Summary {
        frames,
        chunks,
        resumed,
        seconds: started.elapsed().as_secs_f64(),
        busy,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts() -> Options {
        Options {
            input: "in.avi".into(),
            output: "out.mp4".into(),
            tools: Tools {
                ffmpeg: "ffmpeg".into(),
                ffprobe: "ffprobe".into(),
            },
            denoise: Denoise::Medium,
            deinterlace: Deinterlace::Auto,
            double_rate: false,
            qtgmc: None,
            codec: Codec::H265,
            on_gpu: false,
            crf: None,
            preset: None,
            chunk_secs: 20.0,
            restart: false,
            keep_work: false,
            grain: 0,
            stop_after_chunks: None,
            crop: None,
            colour_shift: None,
            colour_align: None,
            dehalo: 0,
            brighten: 0,
            sharpen: 0,
            smooth: 0,
        }
    }

    fn dv() -> VideoInfo {
        VideoInfo {
            width: 720,
            height: 480,
            fps_num: 30000,
            fps_den: 1001,
            duration: 60.0,
            interlaced: true,
            sar: (8, 9),
            has_audio: true,
            lead: 0.0,
            frames: None,
        }
    }

    #[test]
    fn the_card_gets_its_own_quality_numbers_and_never_prores() {
        let mut o = opts();
        o.on_gpu = true;
        let line = |o: &Options| o.codec_args().join(" ");
        assert!(line(&o).contains("hevc_nvenc") && line(&o).contains("-cq 22 "));
        o.crf = Some(50);
        assert!(line(&o).contains("-cq 51 "));
        o.crf = None;
        o.codec = Codec::H264;
        assert!(line(&o).contains("-cq 20 ") && line(&o).ends_with("yuv420p"));
        o.codec = Codec::Prores;
        assert!(line(&o).contains("prores_ks"));
        // ProRes is not encoded by the card: auto falls back, gpu says so.
        o.choose_encoder(Encoder::Auto, 64, 64).unwrap();
        assert!(!o.on_gpu);
        assert!(o.choose_encoder(Encoder::Gpu, 64, 64).is_err());
        o.codec = Codec::H265;
        o.choose_encoder(Encoder::Cpu, 64, 64).unwrap();
        assert!(line(&o).contains("libx265"));
    }

    #[test]
    fn a_dv_tape_is_deinterlaced_denoised_and_made_square_in_that_order() {
        let f = opts().decode_filters(&dv());
        assert_eq!(
            f,
            "bwdif=mode=send_frame:parity=auto:deint=all,hqdn3d=4:3:8:6,\
             scale=640:480:flags=lanczos,setsar=1,format=rgb24"
        );
    }

    #[test]
    fn cropping_and_colour_come_before_squaring_the_pixels() {
        let mut o = opts();
        o.crop = Some([10, 6, 0, 2]);
        o.colour_shift = Some((8, -3));
        let f = o.decode_filters(&dv());
        assert!(f.contains("crop=704:478:10:0,hqdn3d"), "{f}");
        assert!(f.contains("lutyuv=u=clip(val-(8)"), "{f}");
        assert!(f.contains("v=clip(val-(-3)"), "{f}");
        // 704 wide with 8:9 pixels is 625.8, kept even.
        assert!(
            f.contains("scale=624:478") || f.contains("scale=626:478"),
            "{f}"
        );
        assert!(o.check_picture(&dv()).is_ok());
        o.crop = Some([3, 0, 0, 0]);
        assert!(o.check_picture(&dv()).is_err(), "odd");
        o.crop = Some([400, 400, 0, 0]);
        assert!(o.check_picture(&dv()).is_err(), "nothing left");
        o.crop = None;
        o.colour_shift = Some((99, 0));
        assert!(o.check_picture(&dv()).is_err(), "out of range");
    }

    #[test]
    fn tape_repairs_work_on_the_planes_and_keep_brightness_the_same() {
        let mut o = opts();
        o.colour_align = Some((2, 3));
        o.dehalo = 40;
        let f = o.decode_filters(&dv());
        assert!(
            f.contains("format=yuv444p,chromashift=cbv=-2:crv=-3,convolution="),
            "{f}"
        );
        // The nine weights always add up to one whole: flat areas are unchanged.
        for s in 1..=100 {
            let text = dehalo_filter(s);
            let taps: Vec<u32> = text
                .split('\'')
                .nth(1)
                .unwrap()
                .split(' ')
                .map(|n| n.parse().unwrap())
                .collect();
            assert_eq!(taps.len(), 9);
            assert_eq!(taps.iter().sum::<u32>(), 1000, "strength {s}");
            assert!(taps[4] >= taps[3] && taps[3] >= taps[2], "tapers: {taps:?}");
        }
        o.colour_align = Some((9, 0));
        assert!(o.check_picture(&dv()).is_err());
        // The most negative number has no positive twin: it must be refused,
        // not overflow.
        o.colour_align = Some((i32::MIN, 0));
        assert!(o.check_picture(&dv()).is_err());
        o.colour_align = None;
        o.colour_shift = Some((0, i32::MIN));
        assert!(o.check_picture(&dv()).is_err());
        o.colour_shift = None;
        o.colour_align = Some((0, 0));
        o.dehalo = 0;
        assert!(
            !o.decode_filters(&dv()).contains("yuv444p"),
            "nothing to repair"
        );
        o.dehalo = 101;
        assert!(o.check_picture(&dv()).is_err());
    }

    #[test]
    fn brightening_lifts_shadows_after_denoising_and_keeps_black_and_white() {
        let mut o = opts();
        assert!(
            !o.decode_filters(&dv()).contains("lutyuv"),
            "off by default"
        );
        o.brighten = 30;
        let f = o.decode_filters(&dv());
        assert!(
            f.contains("hqdn3d=4:3:8:6,format=yuv444p,lutyuv=y=if(between(val\\,16\\,235)"),
            "{f}"
        );
        assert!(f.contains("pow((val-16)/219\\,0.7692)"), "{f}");
        o.brighten = 101;
        assert!(o.check_picture(&dv()).is_err());
    }

    #[test]
    fn grain_is_added_only_when_asked() {
        let mut o = opts();
        assert!(o.encode_filters().is_empty());
        o.grain = 4;
        assert_eq!(o.encode_filters(), ["-vf", "noise=alls=4:allf=t+u"]);
        o.sharpen = 20;
        assert_eq!(
            o.encode_filters(),
            [
                "-vf",
                "format=yuv444p,cas=strength=0.20:planes=1,noise=alls=4:allf=t+u"
            ]
        );
        o.grain = 0;
        assert_eq!(
            o.encode_filters()[1],
            "format=yuv444p,cas=strength=0.20:planes=1"
        );
        o.smooth = 101;
        assert!(o.check_picture(&dv()).is_err());
        o.smooth = 0;
        o.sharpen = 101;
        assert!(o.check_picture(&dv()).is_err());
    }

    #[test]
    fn options_change_the_chain() {
        let mut o = opts();
        o.double_rate = true;
        assert!(
            o.decode_filters(&dv())
                .starts_with("bwdif=mode=send_field:parity=auto:deint=all,")
        );
        assert_eq!(o.out_fps(&dv()), (60000, 1001));
        o.deinterlace = Deinterlace::Off;
        o.denoise = Denoise::Off;
        let mut v = dv();
        v.sar = (1, 1);
        v.width = 161;
        v.height = 99;
        // Odd sides are cropped to even for the encoder.
        assert_eq!(
            o.decode_filters(&v),
            "crop=160:98:0:0,setsar=1,format=rgb24"
        );
        assert_eq!(o.out_fps(&v), (30000, 1001));
        assert_eq!(o.frame_size(&v), (160, 98));
    }

    #[test]
    fn chunks_hold_whole_frames_and_meet_without_a_gap_or_overlap() {
        // 29.97 frames a second: 30 s would be 899.1 frames; chunks take 899.
        let fps = 30000.0 / 1001.0;
        let per = frames_per_chunk(30.0, fps, false);
        assert_eq!(per, 899);
        // 10 s of both fields would be 599.4 frames: never an odd number.
        assert_eq!(frames_per_chunk(10.0, fps * 2.0, true), 600);
        assert_eq!(chunk_span(0, 3, per, fps), (0.0, Span::Frames(899)));
        let (start, span) = chunk_span(1, 3, per, fps);
        assert_eq!(span, Span::Frames(899));
        // Just before frame 899, and after frame 898.
        assert!(start < 899.0 / fps && start > 898.0 / fps, "{start}");
        assert_eq!(
            chunk_span(2, 3, per, fps).1,
            Span::ToEnd,
            "the last takes the rest"
        );
    }

    #[test]
    fn state_round_trips_and_work_dir_sits_next_to_the_output() {
        assert_eq!(
            work_dir(Path::new("/a/b/out.mp4")),
            Path::new("/a/b/out.mp4.work")
        );
        assert_eq!(chunk_name(7), "chunk_00007.mkv");
        let s = State {
            version: 1,
            input_size: 5,
            input_mtime: 6,
            settings: "x".into(),
            chunks: 3,
            done: vec![0, 1],
        };
        let j = serde_json::to_string(&s).unwrap();
        assert_eq!(serde_json::from_str::<State>(&j).unwrap(), s);
    }

    #[test]
    fn a_samples_slow_start_is_not_counted_for_every_frame() {
        assert_eq!(pace(13.0, 3.0, 101), (3.0, 0.1));
        assert_eq!(pace(10.0, 3.0, 5), (0.0, 2.0));
        assert_eq!(pace(0.0, 0.0, 0), (0.0, 0.0));
    }

    #[test]
    fn frames_are_read_whole_or_the_stream_ends_cleanly() {
        let data = [1u8; 10];
        let mut buf = [0u8; 5];
        let mut r = &data[..];
        assert!(read_frame(&mut r, &mut buf).unwrap());
        assert!(read_frame(&mut r, &mut buf).unwrap());
        assert!(!read_frame(&mut r, &mut buf).unwrap());
        let mut half = &data[..7];
        assert!(read_frame(&mut half, &mut buf).unwrap());
        assert!(read_frame(&mut half, &mut buf).is_err());
    }
}
