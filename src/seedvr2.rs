//! SeedVR2, a generative model that draws the most natural detail, as an optional
//! extra for photos.
//!
//! It is a Python program with 4 GB of weights. None of that is part of this
//! program: `models get seedvr2` installs it for the user, and it runs as a
//! separate process, once for each photo. It is made for an NVIDIA card; on a
//! processor it gives the same picture and takes minutes.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::Ordering;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use fast_image_resize::Resizer;

use crate::engine::{Engine, resize_rgb};
use crate::flashvsr::python;
use crate::models::{self, Model};
use crate::video::STOP;

const SCRIPT: &str = include_str!("seedvr2.py");

/// What `--model` is given to use it.
pub const NAME: &str = "seedvr2";

const SOURCE: &str = "https://codeload.github.com/numz/ComfyUI-SeedVR2_VideoUpscaler/tar.gz/f7362118d67db1045f4374428a0f5c814c7d0b7a";
const WEIGHTS: &str =
    "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/09ced71023636e9bc8cdf9cdecfb2625d1e691e8";
/// The big one last: it is the sign that all is there.
const FILES: [Model; 2] = [
    Model {
        file: "ema_vae_fp16.safetensors",
        sha256: "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1",
        bytes: 501_324_814,
        what: "",
    },
    Model {
        file: "seedvr2_ema_3b_fp8_e4m3fn.safetensors",
        sha256: "3bf1e43ebedd570e7e7a0b1b60d6a02e105978f505c8128a241cde99a8240cff",
        bytes: 3_391_544_696,
        what: "",
    },
];

/// Where the extra is usually installed: beside the models.
pub fn usual_folder() -> Option<PathBuf> {
    Some(crate::job::models_dir()?.with_file_name(NAME))
}

fn weights(folder: &Path) -> PathBuf {
    folder.join("src").join("models").join("SEEDVR2")
}

pub fn is_installed(folder: &Path) -> bool {
    python(folder).exists() && weights(folder).join(FILES[1].file).exists()
}

/// What matters about a computer here.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Computer {
    /// The NVIDIA card and its memory in MB.
    pub card: Option<(String, u64)>,
    /// Main memory in MB.
    pub memory: u64,
}

/// How well a computer runs it.
#[derive(Clone, Debug, PartialEq)]
pub enum Suits {
    Well,
    Slowly,
    No,
}

impl Computer {
    /// Asks the system, which can take a second.
    pub fn look() -> Computer {
        let say = |program: &str, args: &[&str]| -> Option<String> {
            let mut c = Command::new(program);
            c.args(args).stdin(Stdio::null());
            hide(&mut c);
            let out = c.output().ok().filter(|o| o.status.success())?;
            Some(String::from_utf8_lossy(&out.stdout).into_owned())
        };
        let card = say(
            "nvidia-smi",
            &[
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
        );
        let bytes = |t: String| t.trim().parse::<u64>().ok().map(|b| b / 1_048_576);
        let memory = if cfg!(windows) {
            let ask = "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory";
            say("powershell", &["-NoProfile", "-Command", ask]).and_then(bytes)
        } else if cfg!(target_os = "macos") {
            say("sysctl", &["-n", "hw.memsize"]).and_then(bytes)
        } else {
            let t = std::fs::read_to_string("/proc/meminfo").ok();
            t.and_then(|t| t.split_whitespace().nth(1)?.parse::<u64>().ok())
                .map(|kb| kb / 1024)
        };
        Computer {
            card: card.as_deref().and_then(parse_card),
            memory: memory.unwrap_or(0),
        }
    }

    fn good_card(&self) -> bool {
        self.card.as_ref().is_some_and(|c| c.1 >= 7500)
    }

    pub fn suits(&self) -> Suits {
        if self.good_card() {
            Suits::Well
        } else if self.memory >= 15_000 && !cfg!(target_os = "macos") {
            Suits::Slowly
        } else {
            Suits::No
        }
    }

    /// About how long a photo of this many pixels (afterwards) takes, in seconds.
    pub fn seconds(&self, pixels: u64) -> f64 {
        let (start, each) = if self.good_card() { CARD } else { PROCESSOR };
        start + each * pixels as f64 / 1e6
    }

    /// What is fetched to install it.
    pub fn download(&self) -> &'static str {
        if self.good_card() { "8 GB" } else { "5 GB" }
    }
}

/// Seconds to start and for each million pixels, as measured on an RTX 4070 Ti
/// and on a Ryzen 7 4800U.
const CARD: (f64, f64) = (21.0, 2.8);
const PROCESSOR: (f64, f64) = (28.0, 305.0);

/// The first line of what `nvidia-smi` says: `NVIDIA GeForce RTX 4070 Ti, 12282`.
fn parse_card(said: &str) -> Option<(String, u64)> {
    let (name, memory) = said.lines().next()?.rsplit_once(',')?;
    Some((name.trim().into(), memory.trim().parse().ok()?))
}

fn hide(c: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000); // no console window
    }
    let _ = c;
}

pub struct SeedVr2 {
    folder: PathBuf,
    scale: usize,
    computer: Computer,
}

impl SeedVr2 {
    pub fn new(folder: Option<PathBuf>, scale: usize) -> Result<SeedVr2> {
        let folder = folder
            .or_else(usual_folder)
            .context("no folder to look for SeedVR2 in; name one with --seedvr2-folder")?;
        if !is_installed(&folder) {
            bail!(
                "SeedVR2 is an optional extra and is not installed in {}. Install it with: \
                 chitra-enhance models get seedvr2",
                folder.display()
            );
        }
        Ok(SeedVr2 {
            folder: std::path::absolute(folder)?,
            scale,
            computer: Computer::look(),
        })
    }
}

impl Engine for SeedVr2 {
    fn scale(&self) -> usize {
        self.scale
    }

    fn describe(&self) -> String {
        let on = match &self.computer.card {
            Some((name, _)) if self.computer.good_card() => name,
            _ => "the processor, which takes minutes",
        };
        format!("SeedVR2 {}x on {on}", self.scale)
    }

    fn process(&mut self, rgb: &[u8], w: usize, h: usize) -> Result<Vec<u8>> {
        let tmp = tempfile::tempdir()?;
        let (from, to) = (tmp.path().join("in.png"), tmp.path().join("out.png"));
        image::save_buffer(&from, rgb, w as u32, h as u32, image::ColorType::Rgb8)?;
        let mut c = Command::new(python(&self.folder));
        // -I: nothing from the current folder or the user's own packages.
        c.args(["-I", "-X", "utf8", "-c", SCRIPT])
            .args([&self.folder, &from, &to])
            .arg((w.min(h) * self.scale).to_string())
            // It ends by itself when this pipe closes, so also if we are killed.
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());
        if !self.computer.good_card() {
            c.env("CUDA_VISIBLE_DEVICES", "-1");
        }
        hide(&mut c);
        let mut child = c.spawn().context("cannot start SeedVR2")?;
        let status = loop {
            if let Some(s) = child.try_wait()? {
                break s;
            }
            if STOP.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                bail!("stopped");
            }
            std::thread::sleep(Duration::from_millis(100));
        };
        if !status.success() || !to.exists() {
            bail!("SeedVR2 failed ({status}); its own message is above");
        }
        let out = image::open(&to)?.into_rgb8();
        let (ow, oh) = (out.width() as usize, out.height() as usize);
        let (nw, nh) = (w * self.scale, h * self.scale);
        if (ow, oh) == (nw, nh) {
            return Ok(out.into_raw());
        }
        resize_rgb(&mut Resizer::new(), out.as_raw(), ow, oh, nw, nh)
    }
}

/// Runs a step of the installation; its messages go to the log.
fn step(what: &str, c: &mut Command) -> Result<()> {
    eprintln!("{what}");
    hide(c);
    let s = c.stdin(Stdio::null()).status();
    let s = s.with_context(|| format!("{what}: cannot start {:?}", c.get_program()))?;
    if !s.success() {
        bail!("{what} failed ({s})");
    }
    Ok(())
}

/// uv, which makes the private Python: on the PATH or where it installs itself.
fn find_uv() -> Result<PathBuf> {
    let exe = format!("uv{}", std::env::consts::EXE_SUFFIX);
    let path = std::env::var_os("PATH").unwrap_or_default();
    std::env::split_paths(&path)
        .chain(
            std::env::home_dir()
                .into_iter()
                .flat_map(|h| [h.join(".local").join("bin"), h.join(".cargo").join("bin")]),
        )
        .map(|d| d.join(&exe))
        .find(|p| p.is_file())
        .context(
            "SeedVR2 needs the free program uv to set up its own Python. Install it from \
             https://docs.astral.sh/uv/ and try again",
        )
}

/// Installs it for this user. What is already there is kept, so after a failure it
/// carries on.
pub fn install(progress: bool) -> Result<()> {
    let folder = usual_folder().context("cannot work out where to install it")?;
    let computer = Computer::look();
    let uv = find_uv()?;
    let src = folder.join("src");
    std::fs::create_dir_all(&folder)?;
    if !src.join("inference_cli.py").exists() {
        eprintln!("Downloading the SeedVR2 program");
        let tgz = folder.join("src.tgz");
        models::download(SOURCE, &tgz, None, |_| ())?;
        std::fs::create_dir_all(&src)?;
        let mut tar = Command::new("tar");
        tar.arg("-xzf").arg(&tgz).arg("-C").arg(&src);
        step("Unpacking it", tar.arg("--strip-components=1"))?;
        std::fs::remove_file(tgz)?;
    }
    let py = python(&folder);
    let run = |args: &[&str]| {
        let mut c = Command::new(&uv);
        c.args(args)
            .env("UV_PYTHON_INSTALL_DIR", folder.join("python-base"))
            .env("UV_PYTHON_PREFERENCE", "only-managed");
        c
    };
    if !py.exists() {
        step(
            "Making a Python environment",
            run(&["venv", "--python", "3.12", "--allow-existing"]).arg(folder.join("venv")),
        )?;
    }
    let mut torch = run(&[
        "pip",
        "install",
        "torch==2.7.1",
        "torchvision==0.22.1",
        "--python",
    ]);
    torch.arg(&py);
    if !cfg!(target_os = "macos") {
        let kind = if computer.good_card() { "cu128" } else { "cpu" };
        torch.arg("--index-url");
        torch.arg(format!("https://download.pytorch.org/whl/{kind}"));
    }
    step("Installing PyTorch", &mut torch)?;
    let mut rest = run(&["pip", "install", "--python"]);
    rest.arg(&py).arg("-r").arg(src.join("requirements.txt"));
    step("Installing the other libraries", &mut rest)?;
    let check = if computer.good_card() {
        "import cv2, torch; assert torch.cuda.is_available(), 'the NVIDIA card cannot be used'"
    } else {
        "import cv2, torch"
    };
    step("Checking them", Command::new(&py).args(["-I", "-c", check]))?;
    let all: u64 = FILES.iter().map(|f| f.bytes).sum();
    let mut before = 0;
    for f in &FILES {
        let dir = weights(&folder);
        if !dir.join(f.file).exists() {
            eprintln!("Downloading {} ({:.1} GB)", f.file, f.bytes as f64 / 1e9);
            let mut last = u64::MAX;
            let url = format!("{WEIGHTS}/{}", f.file);
            models::download(&url, &dir.join(f.file), Some(f), |n| {
                let mb = (before + n) / 1_000_000;
                if progress && mb / 10 != last {
                    last = mb / 10;
                    println!("PROGRESS {mb} {}", all / 1_000_000);
                }
            })?;
        }
        before += f.bytes;
    }
    eprintln!("SeedVR2 is ready, in {}", folder.display());
    Ok(())
}

/// Deletes the installation.
pub fn remove() -> Result<()> {
    let folder = usual_folder().context("cannot work out where it is installed")?;
    if !folder.exists() {
        bail!("SeedVR2 is not installed");
    }
    std::fs::remove_dir_all(&folder)?;
    println!("Removed {}", folder.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_card_is_read_from_what_nvidia_says() {
        let c = parse_card("NVIDIA GeForce RTX 4070 Ti, 12282\nAnother, 1\n").unwrap();
        assert_eq!(c, ("NVIDIA GeForce RTX 4070 Ti".into(), 12282));
        assert_eq!(parse_card("No devices were found"), None);
    }

    #[test]
    fn a_computer_is_told_how_well_it_will_do() {
        let pc = |card: Option<u64>, memory| Computer {
            card: card.map(|m| ("Card".into(), m)),
            memory,
        };
        assert_eq!(pc(Some(12282), 8000).suits(), Suits::Well);
        assert_eq!(pc(Some(4096), 8000).suits(), Suits::No);
        if !cfg!(target_os = "macos") {
            assert_eq!(pc(Some(4096), 32000).suits(), Suits::Slowly);
            assert_eq!(pc(None, 23940).suits(), Suits::Slowly);
        }
        assert!(pc(Some(12282), 0).seconds(2_000_000) < 60.0);
        assert!(pc(None, 23940).seconds(2_000_000) > 300.0);
    }
}
