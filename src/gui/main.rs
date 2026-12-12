//! The desktop window. It collects settings, runs the `chitra-enhance` program
//! (which sits next to this one) as a child process and shows its progress.
//! Stopping kills the child; finished chunks are kept, so Start carries on.
//!
//! There are two screens, one for video and one for pictures. Each keeps its own
//! settings and files; one job runs at a time.

mod panels;
mod theme;
mod view;

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, Sender, channel};

use chitra_enhance::analyze::Report;
use chitra_enhance::job::{self, Facts, Settings};
use chitra_enhance::steps::{self, Step};
use chitra_enhance::{inspector, legal, models, options, photo, seedvr2};
use eframe::egui::{self, RichText, TextureHandle};
use image::RgbImage;

/// Width and height of the part of a picture that is tried.
const PART: (u32, u32) = (640, 480);

enum Msg {
    Progress(u64, u64),
    Line(String),
}

/// What was asked in the background, or why there is no answer.
type Answer<T> = Receiver<Result<T, String>>;

struct Running {
    child: Child,
    rx: Receiver<Msg>,
}

#[derive(PartialEq)]
enum Phase {
    Idle,
    Running,
    Stopped,
    Done,
    Failed(String),
}

/// What the running (or last) child process is for.
#[derive(Clone, Copy, PartialEq)]
enum Job {
    Whole,
    /// A few seconds of a video, with a before/after picture at the end.
    Preview,
    /// A part of a picture.
    Part,
    /// Three ways of restoring a sample.
    Options,
    /// Adding or fetching models.
    Models,
}

#[derive(Clone, PartialEq)]
enum PictureState {
    Waiting,
    Done,
    Failed(String),
}

struct OnePicture {
    path: PathBuf,
    /// The usual name of its result.
    planned: PathBuf,
    /// The result that was saved last, which can have a number after its name.
    output: PathBuf,
    /// What it was made with.
    made: Vec<String>,
    state: PictureState,
}

/// What to do about a result that is already there.
#[derive(Clone, Copy, PartialEq)]
enum Again {
    KeepBoth,
    Replace,
    /// Only when doing many pictures at once.
    Skip,
}

/// The chosen picture, decoded.
struct Photo {
    pixels: RgbImage,
    tex: TextureHandle,
    /// How much the texture is brightened.
    lit: u32,
    /// What kind of file it is.
    about: String,
}

/// Everything that belongs to one of the two screens.
struct Screen {
    s: Settings,
    step: Step,
    phase: Phase,
    progress: (u64, u64),
    view: view::View,
    /// The original and the result, once something was tried.
    compare: Option<(TextureHandle, TextureHandle)>,
    /// A line about what just happened.
    note: String,

    // Video.
    restart: bool,
    facts: Option<Facts>,
    /// Where the still is from and the next preview starts, in seconds.
    at: f64,
    still: Option<TextureHandle>,
    still_rx: Option<Answer<(Facts, PathBuf)>>,
    preview_clip: Option<PathBuf>,
    /// How long the whole video would take, as said by the last preview.
    estimate: Option<String>,
    measure_rx: Option<Receiver<Option<(f32, f32)>>>,
    /// (measured, suggested) noise level of the chosen video.
    measured: Option<(f32, f32)>,
    measure_note: String,
    titles_rx: Option<Answer<Vec<(u32, f64)>>>,
    /// Titles of the chosen DVD.
    titles: Vec<(u32, f64)>,
    report_rx: Option<Answer<Box<Report>>>,
    report: Option<Box<Report>>,
    /// The three options last tried, and their side-by-side picture.
    offers: Option<Box<options::Report>>,
    offers_tex: Option<TextureHandle>,
    /// The upscaler and denoiser the options were tried with.
    offer_models: (Option<PathBuf>, Option<PathBuf>),

    // Pictures.
    pictures: Vec<OnePicture>,
    current: usize,
    /// Save into this folder; None = next to each original.
    folder: Option<PathBuf>,
    png: bool,
    again: Again,
    photo: Option<Photo>,
    photo_rx: Option<Answer<(RgbImage, String)>>,
    /// The saved result of the chosen picture, while it is being read.
    result_rx: Option<Answer<RgbImage>>,
    /// The middle of the part to try, 0..1.
    part_at: egui::Pos2,
}

impl Screen {
    fn new() -> Screen {
        Screen {
            s: Settings::default(),
            step: Step::Convert,
            phase: Phase::Idle,
            progress: (0, 0),
            view: view::View::default(),
            compare: None,
            note: String::new(),
            restart: false,
            facts: None,
            at: 0.0,
            still: None,
            still_rx: None,
            preview_clip: None,
            estimate: None,
            measure_rx: None,
            measured: None,
            measure_note: String::new(),
            titles_rx: None,
            titles: vec![],
            report_rx: None,
            report: None,
            offers: None,
            offers_tex: None,
            offer_models: (None, None),
            pictures: vec![],
            current: 0,
            folder: None,
            png: false,
            again: Again::KeepBoth,
            photo: None,
            photo_rx: None,
            result_rx: None,
            part_at: egui::pos2(0.5, 0.5),
        }
    }

    /// The screen for pictures, which look best with a little less AI.
    fn for_pictures() -> Screen {
        let mut sc = Screen::new();
        sc.s.ai_strength = 80;
        sc.s.ai_sharpen = 20;
        sc
    }

    /// Forgets everything learnt about the earlier file; the settings stay.
    fn clear(&mut self) {
        let old = std::mem::replace(self, Screen::new());
        self.s = old.s;
        self.s.title = None;
        self.s.preview_at = None;
        self.step = old.step;
        self.folder = old.folder;
        self.png = old.png;
        self.again = old.again;
        self.restart = old.restart;
    }

    /// The part of the current picture that is tried: left, top, width, height.
    /// A small picture has none, as the whole of it takes hardly longer.
    fn part(&self) -> Option<[u32; 4]> {
        let (w, h) = self.photo.as_ref()?.pixels.dimensions();
        if u64::from(w) * u64::from(h) < 4 * u64::from(PART.0 * PART.1) {
            return None;
        }
        let corner =
            |at: f32, all: u32, part: u32| ((at * all as f32) as u32).saturating_sub(part / 2);
        let want = [
            corner(self.part_at.x, w, PART.0),
            corner(self.part_at.y, h, PART.1),
            PART.0,
            PART.1,
        ];
        Some(photo::fit_part(want, w, h))
    }
}

struct App {
    /// The picture screen is shown (else the video screen).
    picture: bool,
    /// The screen that is shown, and the other one.
    sc: Screen,
    other: Screen,
    ort: String,
    log: Vec<String>,
    run: Option<Running>,
    job: Job,
    /// Pictures still to do, and the one being done.
    queue: VecDeque<usize>,
    doing: Option<usize>,
    started: Option<std::time::Instant>,
    /// Every .onnx in the models folder.
    library: Vec<PathBuf>,
    /// The FP16 models suit this computer.
    fp16: bool,
    /// SeedVR2 is installed.
    seedvr2: bool,
    computer: seedvr2::Computer,
    computer_rx: Option<Receiver<seedvr2::Computer>>,
    thumbs: Thumbs,
    /// Stills and tried parts; removed when the window closes.
    tmp: Option<tempfile::TempDir>,
    tmp_count: u32,
    /// Files given on the command line, opened on the first frame.
    open_first: Vec<PathBuf>,
    show_about: bool,
    show_settings: bool,
    show_details: bool,
    /// For development: save a picture of the window here, then close.
    screenshot: Option<PathBuf>,
    frames: u32,
}

/// Small pictures for the strip, made by one background thread when first seen.
struct Thumbs {
    ready: HashMap<PathBuf, Option<TextureHandle>>,
    ask: Sender<PathBuf>,
    rx: Receiver<(PathBuf, Option<RgbImage>)>,
}

impl Thumbs {
    fn new(ctx: &egui::Context) -> Thumbs {
        let (ask, asked) = channel::<PathBuf>();
        let (tx, rx) = channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            for p in asked {
                let small = std::fs::read(&p)
                    .ok()
                    .and_then(|b| photo::view(&b).ok())
                    .map(|i| {
                        let (w, h) = i.dimensions();
                        let side = w.min(h);
                        let mid = image::imageops::crop_imm(
                            &i,
                            (w - side) / 2,
                            (h - side) / 2,
                            side,
                            side,
                        );
                        image::imageops::thumbnail(&*mid, 144, 144)
                    });
                if tx.send((p, small)).is_err() {
                    break;
                }
                ctx.request_repaint();
            }
        });
        Thumbs {
            ready: HashMap::new(),
            ask,
            rx,
        }
    }

    fn get(&mut self, p: &Path) -> Option<&TextureHandle> {
        if !self.ready.contains_key(p) {
            self.ready.insert(p.to_path_buf(), None);
            let _ = self.ask.send(p.to_path_buf());
        }
        self.ready[p].as_ref()
    }

    fn receive(&mut self, ctx: &egui::Context) {
        while let Ok((p, img)) = self.rx.try_recv() {
            let tex = img.map(|i| view::texture(ctx, "thumb", i));
            self.ready.insert(p, tex);
        }
    }
}

fn cli_path() -> PathBuf {
    let name = if cfg!(windows) {
        "chitra-enhance.exe"
    } else {
        "chitra-enhance"
    };
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join(name)))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from(name))
}

/// The command-line program, without a console window of its own.
fn cli(args: &[String]) -> Command {
    let mut cmd = Command::new(cli_path());
    cmd.args(args).stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    cmd
}

/// Asks the command-line program something in the background. What it printed,
/// or why it failed, goes through `read`.
fn ask<T: Send + 'static>(
    ctx: &egui::Context,
    args: Vec<String>,
    read: impl FnOnce(Result<String, String>) -> T + Send + 'static,
) -> Receiver<T> {
    let (tx, rx) = channel();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let done = match cli(&args).output() {
            Ok(o) if o.status.success() => Ok(String::from_utf8_lossy(&o.stdout).into_owned()),
            Ok(o) => Err(String::from_utf8_lossy(&o.stderr)
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("it failed")
                .to_string()),
            Err(e) => Err(e.to_string()),
        };
        let _ = tx.send(read(done));
        ctx.request_repaint();
    });
    rx
}

/// The answer, once there is one; then the question is over.
fn answer<T>(rx: &mut Option<Receiver<T>>) -> Option<T> {
    let got = rx.as_ref()?.try_recv().ok()?;
    *rx = None;
    Some(got)
}

fn pick_file(title: &str, exts: &[&str]) -> Option<PathBuf> {
    let mut d = rfd::FileDialog::new().set_title(title);
    if !exts.is_empty() {
        d = d.add_filter("files", exts);
    }
    d.pick_file()
}

fn pick_folder(title: &str) -> Option<PathBuf> {
    rfd::FileDialog::new().set_title(title).pick_folder()
}

/// Copyright, terms, no warranty and where the source is.
fn about_window(ctx: &egui::Context, open: &mut bool) {
    egui::Window::new("About")
        .open(open)
        .collapsible(false)
        .resizable(false)
        .default_width(420.0)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .show(ctx, |ui| {
            ui.heading(concat!("Chitra Enhancer AI ", env!("CARGO_PKG_VERSION")));
            ui.label(legal::COPYRIGHT);
            ui.add_space(6.0);
            ui.label(legal::TERMS);
            ui.add_space(6.0);
            ui.hyperlink_to(
                "Read the licence",
                format!("{}/blob/main/LICENSE", legal::SOURCE),
            );
            ui.hyperlink_to("Get the source", legal::SOURCE);
            ui.add_space(6.0);
            ui.label(RichText::new(legal::OTHERS).small());
        });
}

/// Opens a file with the system's default program.
fn open_file(p: &Path) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // `start` is part of cmd, which reads `&`, `|`, `<` and `>` in its
        // command line as more commands, and Rust quotes an argument only when
        // it holds a space. So the path is always put in double quotes, which
        // a Windows file name cannot contain and inside which cmd takes those
        // signs literally.
        let _ = Command::new("cmd")
            .raw_arg(format!("/D /C start \"\" {}", cmd_quoted(p)))
            .creation_flags(0x0800_0000) // no console window
            .spawn();
    }
    #[cfg(not(windows))]
    {
        let prog = if cfg!(target_os = "macos") {
            "open"
        } else {
            "xdg-open"
        };
        let _ = Command::new(prog).arg(p).spawn();
    }
}

/// `p` in double quotes for cmd. Windows file names cannot hold `"`; one that
/// somehow does is dropped rather than let it end the quotes.
#[cfg_attr(not(windows), allow(dead_code))]
fn cmd_quoted(p: &Path) -> String {
    format!("\"{}\"", p.to_string_lossy().replace('"', ""))
}

/// Reads a file in the background.
fn read_picture<T: Send + 'static>(
    ctx: &egui::Context,
    path: &Path,
    read: impl FnOnce(&[u8]) -> anyhow::Result<T> + Send + 'static,
) -> Answer<T> {
    let (tx, rx) = channel();
    let (path, ctx) = (path.to_path_buf(), ctx.clone());
    std::thread::spawn(move || {
        let got = std::fs::read(&path)
            .map_err(anyhow::Error::from)
            .and_then(|b| read(&b))
            .map_err(|e| format!("{e:#}"));
        let _ = tx.send(got);
        ctx.request_repaint();
    });
    rx
}

/// What kind of file a picture is.
fn about_picture(bytes: &[u8]) -> String {
    match inspector::inspect(bytes) {
        Some(i) => format!(
            "JPEG, quality about {}{}",
            i.estimated_quality(),
            match i.tier() {
                inspector::Tier::Clean => "",
                inspector::Tier::Compressed => ", strongly compressed",
            }
        ),
        None => "Not a JPEG, so there are no compression marks to clean up".into(),
    }
}

fn has_seedvr2() -> bool {
    seedvr2::usual_folder().is_some_and(|f| seedvr2::is_installed(&f))
}

impl App {
    fn new(ctx: &egui::Context) -> App {
        let (tx, computer_rx) = channel();
        std::thread::spawn(move || tx.send(seedvr2::Computer::look()));
        let mut app = App {
            picture: false,
            sc: Screen::new(),
            other: Screen::for_pictures(),
            ort: models::find_runtime()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            log: vec![],
            run: None,
            job: Job::Whole,
            queue: VecDeque::new(),
            doing: None,
            started: None,
            library: job::models_dir()
                .map(|d| models::library(&d))
                .unwrap_or_default(),
            fp16: models::likely_gpu(),
            seedvr2: has_seedvr2(),
            computer: seedvr2::Computer::default(),
            computer_rx: Some(computer_rx),
            thumbs: Thumbs::new(ctx),
            tmp: tempfile::tempdir().ok(),
            tmp_count: 0,
            open_first: std::env::args_os().skip(1).map(PathBuf::from).collect(),
            // These are for pictures of the window.
            show_about: std::env::var_os("CHITRA_GUI_ABOUT").is_some(),
            show_settings: std::env::var_os("CHITRA_GUI_SETTINGS").is_some(),
            show_details: false,
            screenshot: std::env::var_os("CHITRA_GUI_SCREENSHOT").map(PathBuf::from),
            frames: 0,
        };
        app.find_models();
        if let Ok(step) = std::env::var("CHITRA_GUI_STEP")
            && let Some(s) = steps::VIDEO
                .iter()
                .find(|s| s.name().to_lowercase().starts_with(&step.to_lowercase()))
        {
            app.sc.step = *s;
            app.other.step = *s;
        }
        app
    }

    fn show_screen(&mut self, picture: bool) {
        if self.picture != picture {
            self.picture = picture;
            std::mem::swap(&mut self.sc, &mut self.other);
        }
    }

    fn scratch(&mut self, ext: &str) -> Option<PathBuf> {
        self.tmp_count += 1;
        let d = self.tmp.as_ref()?.path();
        Some(d.join(format!("{}.{ext}", self.tmp_count)))
    }

    /// Opens files: pictures on the picture screen, anything else as a video.
    fn open(&mut self, ctx: &egui::Context, files: Vec<PathBuf>) {
        let pictures = files.iter().filter(|p| job::is_photo(p)).count();
        if pictures > 0 {
            self.show_screen(true);
            self.add_pictures(ctx, &files);
        } else if let Some(p) = files.into_iter().next() {
            self.show_screen(false);
            self.open_video(ctx, p);
        }
    }

    fn open_video(&mut self, ctx: &egui::Context, p: PathBuf) {
        if job::is_photo(&p) {
            self.show_screen(true);
            self.add_pictures(ctx, &[p]);
            return;
        }
        self.sc.clear();
        self.sc.s.output = job::default_output(&p);
        self.sc.s.input = p;
        if chitra_enhance::disc::source(&self.sc.s.input).is_some() {
            let args = vec![
                "-i".into(),
                self.sc.s.input.display().to_string(),
                "--list-titles".into(),
                "--progress".into(),
            ];
            self.sc.titles_rx = Some(ask(ctx, args, |r| {
                r.map(|t| t.lines().filter_map(job::parse_title).collect())
            }));
            self.sc.note = "Reading the disc…".into();
        } else if self.sc.s.input.is_file() {
            self.look(ctx);
        }
    }

    /// Fetches a still and the suggestions for the chosen video. Changes nothing.
    fn look(&mut self, ctx: &egui::Context) {
        self.sc.report = None;
        self.sc.facts = None;
        self.sc.still = None;
        self.sc.compare = None;
        if self.sc.s.title.as_deref() == Some("all") {
            self.sc.report_rx = None;
            self.sc.still_rx = None;
            return;
        }
        // The length is not known yet: a first look near the start.
        self.sc.at = 0.0;
        self.sc.s.preview_at = None;
        self.fetch_still(ctx, 3.0);
        self.sc.report_rx = Some(ask(ctx, self.sc.s.analyze_args(), |r| {
            r.and_then(|t| {
                t.lines()
                    .find_map(job::parse_analysis)
                    .map(Box::new)
                    .ok_or_else(|| "no analysis was returned".to_string())
            })
        }));
    }

    fn fetch_still(&mut self, ctx: &egui::Context, at: f64) {
        let Some(file) = self.scratch("png") else {
            return;
        };
        let args = self.sc.s.still_args(at, &file);
        self.sc.still_rx = Some(ask(ctx, args, move |r| {
            r.and_then(|t| {
                let facts = t.lines().find_map(job::parse_video);
                facts
                    .map(|f| (f, file))
                    .ok_or_else(|| "the video could not be read".to_string())
            })
        }));
    }

    fn add_pictures(&mut self, ctx: &egui::Context, files: &[PathBuf]) {
        let first_new = self.sc.pictures.len();
        for p in steps::find_pictures(files) {
            if !self.sc.pictures.iter().any(|q| q.path == p) {
                self.sc.pictures.push(OnePicture {
                    path: p,
                    planned: PathBuf::new(),
                    output: PathBuf::new(),
                    made: vec![],
                    state: PictureState::Waiting,
                });
            }
        }
        self.name_results();
        if self.sc.pictures.len() > first_new {
            self.choose_picture(ctx, first_new);
            self.sc.note.clear();
        } else {
            self.sc.note = "No new pictures there.".into();
        }
    }

    fn clear_pictures(&mut self) {
        self.sc.clear();
        self.sc.folder = None;
        self.sc.s.input = PathBuf::new();
        self.sc.s.output = PathBuf::new();
        self.thumbs.ready.clear();
    }

    /// Works out where each picture will be saved.
    fn name_results(&mut self) {
        let sc = &mut self.sc;
        let all: Vec<PathBuf> = sc.pictures.iter().map(|p| p.path.clone()).collect();
        let out = steps::picture_outputs(&all, sc.folder.as_deref(), sc.png);
        for (p, o) in sc.pictures.iter_mut().zip(out) {
            p.planned = o;
        }
        if let Some(p) = sc.pictures.get(sc.current) {
            sc.s.input = p.path.clone();
            sc.s.output = p.planned.clone();
        }
    }

    fn choose_picture(&mut self, ctx: &egui::Context, n: usize) {
        let sc = &mut self.sc;
        let Some(p) = sc.pictures.get(n) else { return };
        sc.current = n;
        sc.s.input = p.path.clone();
        sc.s.output = p.planned.clone();
        sc.compare = None;
        sc.photo = None;
        sc.view = view::View::default();
        sc.part_at = egui::pos2(0.5, 0.5);
        sc.photo_rx = Some(read_picture(ctx, &p.path, |b| {
            Ok((photo::view(b)?, about_picture(b)))
        }));
        self.show_result(ctx);
    }

    /// Reads the saved result of the chosen picture, to compare it.
    fn show_result(&mut self, ctx: &egui::Context) {
        let sc = &mut self.sc;
        sc.result_rx = sc
            .pictures
            .get(sc.current)
            .filter(|p| p.state == PictureState::Done)
            .map(|p| read_picture(ctx, &p.output, photo::view));
    }

    /// Starts on the whole video.
    fn start_video(&mut self, ctx: &egui::Context) {
        let mut args = self.sc.s.args();
        if self.sc.restart {
            args.push("--restart".into());
        }
        self.spawn(ctx, args, Job::Whole);
    }

    fn start_preview(&mut self, ctx: &egui::Context) {
        self.sc.preview_clip = Some(job::preview_output(&self.sc.s.input));
        self.sc.offers = None;
        self.spawn(ctx, self.sc.s.preview_args(), Job::Preview);
    }

    /// Tries the settings on a part of the chosen picture.
    fn start_part(&mut self, ctx: &egui::Context) {
        let (Some(part), Some(file)) = (self.sc.part(), self.scratch("png")) else {
            return;
        };
        let args = self.sc.s.part_args(part, &file);
        self.sc.preview_clip = Some(file);
        self.spawn(ctx, args, Job::Part);
    }

    /// What the picture is made with, whatever the result will be called.
    fn recipe(&self, n: usize) -> Vec<String> {
        let mut s = self.sc.s.clone();
        s.input = self.sc.pictures[n].path.clone();
        s.output = self.sc.pictures[n].planned.clone();
        s.overwrite = false;
        s.args()
    }

    fn start_one(&mut self, ctx: &egui::Context, n: usize) {
        self.start_pictures(ctx, vec![n], 0);
    }

    /// Enhances every picture, leaving out those already done with these settings.
    fn start_all(&mut self, ctx: &egui::Context) {
        let (skip, all): (Vec<usize>, Vec<usize>) = (0..self.sc.pictures.len()).partition(|&n| {
            let p = &self.sc.pictures[n];
            let same = p.state == PictureState::Done
                && p.output.exists()
                && p.output.extension() == p.planned.extension()
                && p.made == self.recipe(n);
            same || (self.sc.again == Again::Skip && p.planned.exists())
        });
        self.start_pictures(ctx, all, skip.len());
    }

    fn start_pictures(&mut self, ctx: &egui::Context, which: Vec<usize>, skipped: usize) {
        self.queue = which.into();
        let sc = &mut self.sc;
        for &n in &self.queue {
            sc.pictures[n].state = PictureState::Waiting;
        }
        sc.phase = Phase::Idle;
        sc.note = match (skipped, self.queue.is_empty()) {
            (0, _) => String::new(),
            (_, true) => "All of them are done already.".into(),
            (n, false) => format!("{n} done earlier, left out"),
        };
        if let Some(d) = &sc.folder
            && let Err(e) = std::fs::create_dir_all(d)
        {
            sc.phase = Phase::Failed(format!("cannot make the folder {}: {e}", d.display()));
            self.queue.clear();
            return;
        }
        sc.progress = (0, self.queue.len() as u64);
        self.next_picture(ctx);
    }

    fn next_picture(&mut self, ctx: &egui::Context) {
        self.doing = self.queue.pop_front();
        if let Some(n) = self.doing {
            let mut s = self.sc.s.clone();
            let made = self.recipe(n);
            let p = &mut self.sc.pictures[n];
            s.input = p.path.clone();
            s.overwrite = self.sc.again == Again::Replace;
            s.output = if s.overwrite {
                p.planned.clone()
            } else {
                steps::free_name(&p.planned)
            };
            p.output = s.output.clone();
            p.made = made;
            let progress = self.sc.progress;
            let started = self.started.filter(|_| progress.0 > 0);
            self.spawn(ctx, s.args(), Job::Whole);
            self.sc.progress = progress;
            self.started = started.or(self.started);
            if let Phase::Failed(why) = &self.sc.phase {
                self.sc.pictures[n].state = PictureState::Failed(why.clone());
                self.queue.clear();
                self.doing = None;
            }
        }
    }

    /// Tries three ways of restoring a short sample, for the user to choose.
    fn find_options(&mut self, ctx: &egui::Context) {
        // The models the choices are made with, kept for "Use these settings"
        // even if a choice without AI is taken in between.
        let (upscaler, denoiser) = self.usual_models();
        self.sc.offer_models = (
            self.sc.s.model.clone().or(upscaler),
            self.sc.s.five_frame_model.clone().or(denoiser),
        );
        let mut s = self.sc.s.clone();
        s.model = self.sc.offer_models.0.clone();
        s.five_frame_model = self.sc.offer_models.1.clone();
        self.sc.offers = None;
        self.sc.offers_tex = None;
        self.spawn(ctx, s.options_args(), Job::Options);
    }

    /// Runs the command-line program with `args`, showing its output in the log.
    fn spawn(&mut self, ctx: &egui::Context, args: Vec<String>, job: Job) {
        let mut cmd = cli(&args);
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        if !self.ort.is_empty() {
            cmd.env("ORT_DYLIB_PATH", &self.ort);
        }
        self.log.clear();
        self.job = job;
        self.sc.progress = (0, 0);
        match cmd.spawn() {
            Ok(mut child) => {
                let (tx, rx) = channel();
                let out = child.stdout.take().unwrap();
                let err = child.stderr.take().unwrap();
                let (t1, c1) = (tx.clone(), ctx.clone());
                std::thread::spawn(move || {
                    for l in BufReader::new(out).lines().map_while(Result::ok) {
                        let m = job::parse_progress(&l)
                            .map_or(Msg::Line(l), |(d, t)| Msg::Progress(d, t));
                        if t1.send(m).is_err() {
                            break;
                        }
                        c1.request_repaint();
                    }
                });
                let c2 = ctx.clone();
                std::thread::spawn(move || {
                    for l in BufReader::new(err).split(b'\n').map_while(Result::ok) {
                        let l = String::from_utf8_lossy(&l).trim().to_string();
                        if !l.is_empty() && tx.send(Msg::Line(l)).is_err() {
                            break;
                        }
                        c2.request_repaint();
                    }
                });
                self.run = Some(Running { child, rx });
                self.sc.phase = Phase::Running;
                self.started = Some(std::time::Instant::now());
            }
            Err(e) => {
                self.sc.phase =
                    Phase::Failed(format!("cannot start {}: {e}", cli_path().display()));
            }
        }
    }

    /// The downloaded enlarging model and denoiser that suit this computer.
    fn usual_models(&self) -> (Option<PathBuf>, Option<PathBuf>) {
        let Some(dir) = job::models_dir() else {
            return (None, None);
        };
        (
            job::find_upscaler(&dir, self.fp16),
            job::find_model(&dir, "fastdvdnet", self.fp16),
        )
    }

    /// Fills in models where none is chosen, on both screens.
    fn find_models(&mut self) {
        let (upscaler, denoiser) = self.usual_models();
        for s in [&mut self.sc.s, &mut self.other.s] {
            s.model = s.model.take().or_else(|| upscaler.clone());
            s.five_frame_model = s.five_frame_model.take().or_else(|| denoiser.clone());
        }
    }

    /// Asks the command-line program to measure the noise of the chosen video.
    fn measure(&mut self, ctx: &egui::Context) {
        self.sc.measure_rx = Some(ask(ctx, self.sc.s.measure_args(), |r| {
            r.ok()?.lines().find_map(job::parse_noise)
        }));
        self.sc.measure_note = "Measuring…".into();
    }

    fn use_suggestions(&mut self) {
        let (upscaler, denoiser) = self.usual_models();
        if let Some(r) = &self.sc.report {
            self.sc.s.apply(&r.suggestion, upscaler, denoiser);
            self.sc.note = "Suggestions filled in. Change anything you like.".into();
        }
    }

    fn take_answers(&mut self, ctx: &egui::Context) {
        self.thumbs.receive(ctx);
        if let Some(c) = answer(&mut self.computer_rx) {
            self.computer = c;
        }
        if let Some(r) = answer(&mut self.sc.titles_rx) {
            self.sc.note.clear();
            match r {
                Ok(t) => {
                    self.sc.titles = t;
                    self.look(ctx);
                }
                Err(e) => self.sc.note = e,
            }
        }
        let mut middle = None;
        let sc = &mut self.sc;
        match answer(&mut sc.still_rx) {
            Some(Ok((facts, file))) => {
                sc.still = view::load(ctx, "still", &file);
                let _ = std::fs::remove_file(file);
                if sc.facts.is_none() {
                    // Now the length is known: the start of a tape is often
                    // black, so look at the middle. From here the slider says where.
                    sc.at = facts.seconds / 2.0;
                    sc.s.preview_at = Some(sc.at);
                    middle = Some(sc.at);
                }
                sc.facts = Some(facts);
            }
            Some(Err(e)) => sc.note = e,
            None => {}
        }
        match answer(&mut sc.report_rx) {
            Some(Ok(r)) => sc.report = Some(r),
            Some(Err(e)) => sc.note = format!("No suggestions: {e}"),
            None => {}
        }
        if let Some(found) = answer(&mut sc.measure_rx) {
            sc.measured = found;
            sc.measure_note = match found {
                Some((m, use_)) => {
                    if sc.s.sigma.is_some() {
                        sc.s.sigma = Some(use_);
                    }
                    format!("Measured {m:.1} of 255; {use_:.0} suits it")
                }
                None => "Could not be measured".into(),
            };
        }
        match answer(&mut sc.photo_rx) {
            Some(Ok((pixels, about))) => {
                sc.photo = Some(Photo {
                    tex: view::texture(ctx, "photo", pixels.clone()),
                    lit: 0,
                    pixels,
                    about,
                });
            }
            Some(Err(e)) => sc.note = format!("This picture cannot be shown: {e}"),
            None => {}
        }
        if let Some(f) = &mut sc.photo {
            match answer(&mut sc.result_rx) {
                Some(Ok(after)) => {
                    let before = view::texture(ctx, "before", f.pixels.clone());
                    sc.compare = Some((before, view::texture(ctx, "after", after)));
                    sc.view = view::View::default();
                }
                Some(Err(e)) => sc.note = format!("The result cannot be shown here: {e}"),
                None => {}
            }
            // A big picture is redone when the slider is let go.
            let (w, h) = f.pixels.dimensions();
            let quick = w * h < 6_000_000 || !ctx.input(|i| i.pointer.any_down());
            if f.lit != sc.s.brighten && quick {
                f.lit = sc.s.brighten;
                f.tex = view::texture(ctx, "photo", view::brighter(&f.pixels, f.lit));
            }
        }
        if sc.offers_tex.is_none()
            && let Some(p) = sc.offers.as_ref().and_then(|o| o.together.as_ref())
        {
            sc.offers_tex = view::load(ctx, "options", p);
        }
        if let Some(at) = middle {
            self.fetch_still(ctx, at);
        }
    }

    /// Development aid (`CHITRA_GUI_SCREENSHOT=file.png`): once everything asked
    /// in the background has arrived, saves what the window shows and closes it.
    fn take_screenshot(&mut self, ctx: &egui::Context) {
        let Some(path) = self.screenshot.clone() else {
            return;
        };
        ctx.request_repaint();
        let sc = &self.sc;
        let waiting = sc.titles_rx.is_some()
            || sc.still_rx.is_some()
            || sc.report_rx.is_some()
            || sc.photo_rx.is_some()
            || sc.result_rx.is_some()
            || self.run.is_some();
        if waiting {
            return;
        }
        self.frames += 1;
        if self.frames == 5 {
            // CHITRA_GUI_DO: what to have done before the picture is taken.
            match std::env::var("CHITRA_GUI_DO").as_deref() {
                Ok("suggest") => self.use_suggestions(),
                Ok("preview") if self.picture => self.start_part(ctx),
                Ok("preview") => {
                    self.sc.s.preview_secs = 1;
                    self.start_preview(ctx);
                }
                Ok("options") => {
                    self.sc.s.preview_secs = 1;
                    self.find_options(ctx);
                }
                Ok("seedvr2") => self.sc.s.model = Some(seedvr2::NAME.into()),
                Ok("long") => {
                    self.sc.s.model = Some(format!("/x/{}.onnx", "a_long_name_".repeat(9)).into());
                }
                Ok("start") if self.picture => self.start_all(ctx),
                _ => {}
            }
        }
        if self.frames != 40 {
            return;
        }
        let close = ctx.clone();
        ctx.request_screenshot(move |img: std::sync::Arc<egui::ColorImage>| {
            let (w, h) = (img.resolution()[0] as u32, img.resolution()[1] as u32);
            let bytes: Vec<u8> = img.pixels().iter().flat_map(|p| p.to_array()).collect();
            if let Err(e) = image::save_buffer(&path, &bytes, w, h, image::ColorType::Rgba8) {
                eprintln!("could not save the picture: {e}");
            }
            close.send_viewport_cmd(egui::ViewportCommand::Close);
            close.request_repaint();
        });
    }

    fn stop(&mut self) {
        self.queue.clear();
        self.doing = None;
        if let Some(mut r) = self.run.take() {
            let _ = r.child.kill();
            let _ = r.child.wait();
            self.sc.phase = Phase::Stopped;
        }
    }

    fn take(&mut self, m: Msg) {
        match m {
            // The pictures are counted here, not inside each one.
            Msg::Progress(..) if self.doing.is_some() => {}
            Msg::Progress(d, t) => self.sc.progress = (d, t),
            Msg::Line(l) => {
                if let Some(o) = job::parse_options(&l) {
                    self.sc.offers = Some(Box::new(o));
                    return;
                }
                if l.starts_with("The whole video would take") {
                    self.sc.estimate = Some(l.clone());
                }
                self.log.push(l);
                if self.log.len() > 500 {
                    self.log.remove(0);
                }
            }
        }
    }

    fn poll(&mut self, ctx: &egui::Context) {
        let Some(r) = &mut self.run else { return };
        let mut got: Vec<Msg> = r.rx.try_iter().collect();
        let ended = r.child.try_wait().ok().flatten();
        if ended.is_some() {
            // Let the readers finish the last lines.
            std::thread::sleep(std::time::Duration::from_millis(100));
            got.extend(r.rx.try_iter());
        }
        for m in got {
            self.take(m);
        }
        let Some(status) = ended else { return };
        self.run = None;
        let failure = (!status.success()).then(|| {
            self.log
                .iter()
                .rev()
                .find(|l| l.starts_with("Error") || l.contains("error"))
                .or(self.log.last())
                .cloned()
                .unwrap_or_else(|| format!("the job ended with {status}"))
        });
        if let Some(n) = self.doing.take() {
            self.sc.pictures[n].state = match failure {
                Some(why) => PictureState::Failed(why),
                None => PictureState::Done,
            };
            self.sc.progress.0 += 1;
            if !self.queue.is_empty() {
                self.next_picture(ctx);
                return;
            }
            self.show_result(ctx);
            let failed: Vec<&String> = (self.sc.pictures.iter())
                .filter_map(|p| match &p.state {
                    PictureState::Failed(why) => Some(why),
                    _ => None,
                })
                .collect();
            self.sc.phase = match failed[..] {
                [] => Phase::Done,
                [why] => Phase::Failed(format!("One picture could not be enhanced: {why}")),
                _ => Phase::Failed(format!(
                    "{} pictures could not be enhanced; point at a red mark to see why",
                    failed.len()
                )),
            };
            return;
        }
        let ok = failure.is_none();
        self.sc.phase = failure.map_or(Phase::Done, Phase::Failed);
        match self.job {
            Job::Preview if ok => {
                if let Some(clip) = &self.sc.preview_clip {
                    let file = clip.with_extension("compare.png");
                    self.sc.compare = view::load_halves(ctx, &file);
                }
            }
            Job::Part if ok => self.show_part(ctx),
            // Only after fetching or adding models: otherwise a deliberate
            // "no model" choice would be filled in again.
            Job::Models => {
                self.find_models();
                self.seedvr2 = has_seedvr2();
            }
            _ => {}
        }
        if let Some(d) = job::models_dir() {
            self.library = models::library(&d);
        }
    }

    /// Shows the part that was just tried, next to the same part of the original.
    fn show_part(&mut self, ctx: &egui::Context) {
        let (Some(part), Some(photo), Some(file)) =
            (self.sc.part(), &self.sc.photo, &self.sc.preview_clip)
        else {
            return;
        };
        let [x, y, w, h] = part;
        let before = image::imageops::crop_imm(&photo.pixels, x, y, w, h).to_image();
        if let Some(after) = view::load(ctx, "after", file) {
            self.sc.compare = Some((view::texture(ctx, "before", before), after));
            self.sc.view = view::View::default();
        }
        let _ = std::fs::remove_file(file);
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        let mut files: Vec<PathBuf> = std::mem::take(&mut self.open_first)
            .into_iter()
            .map(|p| std::path::absolute(&p).unwrap_or(p))
            .collect();
        if self.run.is_none() {
            files.extend(ctx.input(|i| {
                let dropped = i.raw.dropped_files.iter();
                dropped.map(|f| f.path().to_path_buf()).collect::<Vec<_>>()
            }));
        }
        if !files.is_empty() {
            self.open(ctx, files);
        }
        self.take_answers(ctx);
        self.poll(ctx);
        self.take_screenshot(ctx);
        if self.run.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
    }

    fn ui(&mut self, root: &mut egui::Ui, _: &mut eframe::Frame) {
        self.draw(root);
        about_window(root.ctx(), &mut self.show_about);
    }

    fn on_exit(&mut self, _: Option<&eframe::glow::Context>) {
        self.stop();
    }
}

fn main() -> eframe::Result {
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1320.0, 840.0])
            .with_min_inner_size([980.0, 600.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Chitra Enhancer AI",
        opts,
        Box::new(|cc| {
            theme::setup(&cc.egui_ctx);
            Ok(Box::new(App::new(&cc.egui_ctx)))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signs_cmd_would_obey_stay_inside_the_quotes() {
        assert_eq!(
            cmd_quoted(Path::new(r"C:\v\a&calc&.mp4")),
            r#""C:\v\a&calc&.mp4""#
        );
        assert_eq!(cmd_quoted(Path::new(r#"x" & calc"#)), r#""x & calc""#);
    }
}
