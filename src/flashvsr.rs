//! FlashVSR+, a generative video upscaler, as an optional extra.
//!
//! It is a Python program with 7 GB of weights that needs an NVIDIA card. None of
//! that is part of this program: it is installed on its own (see the README) and
//! runs as a separate process that is given frames and returns larger ones. It
//! looks at many frames together, so the first comes back long after it went in.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, channel, sync_channel};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use fast_image_resize::Resizer;

use crate::engine::Engine;
use crate::finish::Finish;
use crate::infer::{plane_from_rgb8, rgb8_from_plane};
use crate::video::STOP;

const SCRIPT: &str = include_str!("flashvsr.py");

/// What `--model` is given to use it.
pub const NAME: &str = "flashvsr";

/// Whose colours the result has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Colours {
    /// Those of the video.
    Source,
    /// Those the model makes, which are a little paler.
    Model,
}

/// Where the extra is usually installed: beside the models.
pub fn usual_folder() -> Option<PathBuf> {
    Some(crate::job::models_dir()?.with_file_name(NAME))
}

/// The Python of an extra that is installed in `folder`.
pub(crate) fn python(folder: &Path) -> PathBuf {
    if cfg!(windows) {
        folder.join("venv").join("Scripts").join("python.exe")
    } else {
        folder.join("venv").join("bin").join("python")
    }
}

/// Whether the parts that the installer puts there last are in `folder`.
pub fn is_installed(folder: &Path) -> bool {
    python(folder).exists() && folder.join("src/ckpts/turbo/dit.safetensors").exists()
}

struct Running {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    size: (usize, usize),
    ready: bool,
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub struct FlashVsr {
    folder: PathBuf,
    scale: usize,
    colours: Colours,
    finish: Finish,
    resizer: Resizer,
    /// Loading takes a while, so one process serves all the clips of a job.
    running: Option<Running>,
}

impl FlashVsr {
    pub fn new(
        folder: Option<PathBuf>,
        scale: usize,
        colours: Colours,
        finish: Finish,
    ) -> Result<FlashVsr> {
        let folder = folder
            .or_else(usual_folder)
            .context("no folder to look for FlashVSR in; name one with --flashvsr-folder")?;
        if !is_installed(&folder) {
            bail!(
                "FlashVSR is an optional extra and is not installed in {} (see the README)",
                folder.display()
            );
        }
        Ok(FlashVsr {
            folder: std::path::absolute(folder)?,
            scale,
            colours,
            finish,
            resizer: Resizer::new(),
            running: None,
        })
    }

    fn start(&self, size: (usize, usize)) -> Result<Running> {
        let mut c = Command::new(python(&self.folder));
        // -I: nothing from the current folder or the user's own packages.
        c.args(["-I", "-X", "utf8", "-c", SCRIPT])
            .arg(&self.folder)
            .args([size.0, size.1, self.scale].map(|n| n.to_string()))
            .arg(match self.colours {
                Colours::Source => "source",
                Colours::Model => "model",
            })
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            c.creation_flags(0x0800_0000); // no console window
        }
        eprintln!("Loading FlashVSR. The first frames take a minute or more.");
        let mut child = c.spawn().context("cannot start FlashVSR")?;
        let input = child.stdin.take().context("no way to send frames")?;
        let output = child.stdout.take().context("no way to get frames")?;
        Ok(Running {
            child,
            input,
            output: BufReader::new(output),
            size,
            ready: false,
        })
    }

    fn finished(&mut self, small: &[u8], big: Vec<u8>, (w, h): (usize, usize)) -> Result<Vec<u8>> {
        if self.finish.is_nothing() {
            return Ok(big);
        }
        let big = plane_from_rgb8(&big, w * self.scale, h * self.scale);
        let small = plane_from_rgb8(small, w, h);
        let out = self.finish.apply(&mut self.resizer, &small, big)?;
        Ok(rgb8_from_plane(&out))
    }
}

/// Sends the frames of a clip, and passes each on once it is sent.
fn feed(
    mut to: &ChildStdin,
    from: Receiver<Vec<u8>>,
    sent: impl Fn(Vec<u8>),
) -> std::io::Result<()> {
    let mut any = false;
    for frame in from {
        to.write_all(&[1])?;
        to.write_all(&frame)?;
        any = true;
        sent(frame);
    }
    if any {
        to.write_all(&[0])?;
    }
    Ok(())
}

impl Engine for FlashVsr {
    fn scale(&self) -> usize {
        self.scale
    }

    fn describe(&self) -> String {
        let colours = match self.colours {
            Colours::Source => "colours of the video",
            Colours::Model => "its own colours",
        };
        let finish = match self.finish.is_nothing() {
            true => String::new(),
            false => format!(", {}", self.finish.describe()),
        };
        format!("FlashVSR {}x, {colours}{finish}", self.scale)
    }

    fn process(&mut self, rgb: &[u8], w: usize, h: usize) -> Result<Vec<u8>> {
        let (to, from) = sync_channel(1);
        let (done_to, done) = sync_channel(1);
        to.send(rgb.to_vec())?;
        drop(to);
        self.clip((w, h), from, done_to)?;
        Ok(done.recv().context("FlashVSR was stopped")?.1)
    }

    fn clip(
        &mut self,
        size: (usize, usize),
        from: Receiver<Vec<u8>>,
        to: SyncSender<(Vec<u8>, Vec<u8>)>,
    ) -> Result<Duration> {
        let mut run = match self.running.take() {
            Some(r) if r.size == size => r,
            _ => self.start(size)?,
        };
        let len = size.0 * size.1 * 3 * self.scale * self.scale;
        let mut busy = Duration::ZERO;
        let Running {
            child,
            input,
            output,
            ready,
            ..
        } = &mut run;
        let input = &*input;
        let whole = std::thread::scope(|s| -> Result<bool> {
            let (small_to, small) = channel();
            // Ends the process on a message, or when the user stops the job;
            // whoever waits for the process then carries on.
            let (end, ended) = channel::<()>();
            s.spawn(move || {
                loop {
                    match ended.recv_timeout(Duration::from_millis(200)) {
                        Err(RecvTimeoutError::Timeout) if !STOP.load(Ordering::Relaxed) => {}
                        Err(RecvTimeoutError::Disconnected) => return,
                        _ => break,
                    }
                }
                let _ = child.kill();
            });
            s.spawn(move || {
                // If this fails the process is gone, which the reader notices.
                let _ = feed(input, from, |f| _ = small_to.send(f));
            });
            let work = || -> Result<bool> {
                let mut started = Instant::now();
                if !*ready {
                    let mut line = String::new();
                    output.read_line(&mut line)?;
                    if line.trim_end() != "ready" {
                        bail!("it did not start");
                    }
                    *ready = true;
                }
                for frame in small {
                    let mut big = vec![0u8; len];
                    output.read_exact(&mut big)?;
                    let big = self.finished(&frame, big, size)?;
                    busy += started.elapsed();
                    if to.send((frame, big)).is_err() {
                        return Ok(false);
                    }
                    started = Instant::now();
                }
                Ok(true)
            };
            let whole = work();
            if !matches!(whole, Ok(true)) {
                let _ = end.send(());
            }
            whole
        });
        if STOP.load(Ordering::Relaxed) {
            return Ok(busy);
        }
        match whole {
            Ok(true) => self.running = Some(run),
            Ok(false) => {}
            Err(e) => {
                return Err(anyhow!("FlashVSR failed ({e}); its own message is above"));
            }
        }
        Ok(busy)
    }
}
