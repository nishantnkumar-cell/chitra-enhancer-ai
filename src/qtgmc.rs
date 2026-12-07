//! QTGMC, the best deinterlacer for tape, as an optional extra.
//!
//! It is a VapourSynth script that needs Python and several plugins, some of them
//! under GPL 2 only. None of that is part of this program: it is installed on its
//! own (see the README) and runs as a separate process between two ffmpegs.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};

const SCRIPT: &str = include_str!("qtgmc.py");

/// Where the extra is usually installed: a Python environment beside the models.
pub fn usual_python() -> Option<PathBuf> {
    let folder = crate::job::models_dir()?.with_file_name("qtgmc");
    Some(if cfg!(windows) {
        folder.join("Scripts").join("python.exe")
    } else {
        folder.join("bin").join("python")
    })
}

fn python(p: &Path) -> Command {
    let mut c = Command::new(p);
    // -I: nothing from the current folder or the user's own packages.
    c.args(["-I", "-c", SCRIPT]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000); // no console window
    }
    c
}

/// Fails with the reason if QTGMC cannot run with this Python.
pub fn check(p: &Path) -> Result<()> {
    let out = python(p)
        .arg("check")
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("cannot start {}", p.display()))?;
    if !out.status.success() || !String::from_utf8_lossy(&out.stdout).contains("ok") {
        let log = String::from_utf8_lossy(&out.stderr);
        let why = log.lines().rfind(|l| !l.trim().is_empty());
        bail!("QTGMC does not work: {}", why.unwrap_or("no reason given"));
    }
    Ok(())
}

/// Reads interlaced yuv420p frames (top field first) and writes whole ones.
pub fn command(p: &Path, (w, h): (u32, u32), (num, den): (u32, u32), both_fields: bool) -> Command {
    let mut c = python(p);
    c.args([w, h, num, den].map(|n| n.to_string()))
        .arg(if both_fields { "both" } else { "one" });
    c
}
