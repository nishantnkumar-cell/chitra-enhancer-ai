//! The steps the window shows, what each one is set to in a few words, and
//! names for the AI models. No window code, so it is tested everywhere.

use std::path::{Path, PathBuf};

use crate::job::{self, Settings};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Extract,
    Transform,
    Convert,
    Finish,
    Save,
}

/// The steps of a video, in the order they happen. A picture has none: it is
/// one screen.
pub const VIDEO: &[Step] = &[
    Step::Extract,
    Step::Transform,
    Step::Convert,
    Step::Finish,
    Step::Save,
];

impl Step {
    pub fn name(self) -> &'static str {
        match self {
            Step::Extract => "Extract",
            Step::Transform => "Transform",
            Step::Convert => "Convert with AI",
            Step::Finish => "Finish",
            Step::Save => "Save",
        }
    }
}

/// A friendly name and one line about a model file.
pub fn model_name(p: &Path) -> (String, &'static str) {
    let stem = p
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let low = stem.to_ascii_lowercase();
    if low.contains("nerve_otf_fidelity") {
        ("Natural".into(), "Faithful and clean")
    } else if low.contains("nomos8k_span") {
        ("Nomos SPAN".into(), "Gentle and fast")
    } else if low.contains("realesr-general") {
        ("Real-ESRGAN".into(), "Smoother, hides more noise")
    } else if low == crate::flashvsr::NAME {
        ("FlashVSR".into(), "Invents detail, very slow")
    } else if low == crate::seedvr2::NAME {
        ("SeedVR2".into(), "The most natural detail, slow")
    } else if low.contains("fastdvdnet") {
        ("FastDVDnet".into(), "Removes noise using five frames")
    } else {
        (stem, "Your own model")
    }
}

fn is_denoiser(p: &Path) -> bool {
    p.file_name()
        .is_some_and(|n| n.to_string_lossy().to_lowercase().contains("fastdvdnet"))
}

/// The enlarging models to offer. Of a model kept in two precisions only the one
/// for this computer is listed, unless the other is the one in use.
pub fn upscalers(library: &[PathBuf], fp16: bool, chosen: Option<&Path>) -> Vec<PathBuf> {
    let (want, other) = if fp16 {
        ("fp16", "fp32")
    } else {
        ("fp32", "fp16")
    };
    let mut out: Vec<PathBuf> = library
        .iter()
        .filter(|p| !is_denoiser(p))
        .filter(|p| {
            let name = p.to_string_lossy();
            chosen == Some(p.as_path())
                || !name.contains(other)
                || !library
                    .iter()
                    .any(|q| q.to_string_lossy() == name.replace(other, want))
        })
        .cloned()
        .collect();
    if let Some(c) = chosen
        && !out.iter().any(|p| p == c)
    {
        out.push(c.to_path_buf());
    }
    out
}

/// What a step is set to, in a few words.
pub fn summary(step: Step, s: &Settings) -> String {
    let list = |mut v: Vec<String>, none: &str| {
        if v.is_empty() {
            return none.to_string();
        }
        if v.len() > 3 {
            let more = v.len() - 2;
            v.truncate(2);
            v.push(format!("{more} more"));
        }
        let text = v.join(", ");
        let mut c = text.chars();
        c.next()
            .map(|first| first.to_uppercase().chain(c).collect())
            .unwrap_or_default()
    };
    match step {
        Step::Extract => {
            let mut v = vec![match s.deinterlace.as_str() {
                "on" => "Deinterlace".to_string(),
                "off" => "As it is".to_string(),
                _ => "Deinterlace if needed".to_string(),
            }];
            if s.deinterlacer == "qtgmc" && s.deinterlace != "off" {
                v.push("QTGMC".into());
            }
            if s.double_rate && s.deinterlace != "off" {
                v.push("full motion".into());
            }
            if s.crop.is_some_and(|c| c != [0; 4]) {
                v.push("edges cut".into());
            }
            list(v, "")
        }
        Step::Transform => {
            let mut v = Vec::new();
            if s.five_frame {
                v.push("AI denoise".to_string());
            } else if s.denoise != "off" {
                v.push(format!("Denoise {}", s.denoise));
            }
            if s.brighten > 0 {
                v.push(format!("brighten {}", s.brighten));
            }
            if s.dehalo > 0 {
                v.push(format!("outlines {}", s.dehalo));
            }
            if s.colour_align.is_some_and(|c| c != (0, 0)) {
                v.push("colour lined up".into());
            }
            if s.colour_shift.is_some_and(|c| c != (0, 0)) {
                v.push("colour cast".into());
            }
            list(v, "Nothing changed")
        }
        Step::Convert => {
            let name = s
                .model
                .as_deref()
                .map_or("No AI".to_string(), |m| model_name(m).0);
            let mut t = format!("{name}, {} ×", s.scale);
            if s.model.is_some() && s.ai_strength < 100 {
                t += &format!(", strength {}", s.ai_strength);
            }
            if s.model.is_some() && s.ai_sharpen > 0 {
                t += &format!(", sharpen {}", s.ai_sharpen);
            }
            t
        }
        Step::Finish => {
            let mut v = Vec::new();
            if s.smooth > 0 {
                v.push(format!("Smooth over time {}", s.smooth));
            }
            if s.sharpen > 0 {
                v.push(format!("Sharpen {}", s.sharpen));
            }
            if s.effective_grain() > 0 {
                v.push(format!("film grain {}", s.effective_grain()));
            }
            list(v, "Nothing added")
        }
        Step::Save => codec_name(&s.codec).to_string(),
    }
}

pub fn codec_name(codec: &str) -> &'static str {
    match codec {
        "h264" => "H.264",
        "av1" => "AV1",
        "prores" => "ProRes",
        _ => "H.265",
    }
}

/// Where each picture goes: `name-enhanced.ext`, in `folder` or next to the
/// original. Two originals that differ only in their ending get different names.
pub fn picture_outputs(inputs: &[PathBuf], folder: Option<&Path>, png: bool) -> Vec<PathBuf> {
    let ext = if png { "png" } else { "jxl" };
    let mut used = std::collections::HashSet::new();
    inputs
        .iter()
        .map(|p| {
            let place = |name: PathBuf| match folder {
                Some(d) => d.join(name.file_name().unwrap_or_default()),
                None => name,
            };
            let plain = place(job::default_output(p).with_extension(ext));
            let key = |p: &Path| p.to_string_lossy().to_lowercase();
            let mut out = plain.clone();
            let mut n = 1;
            while !used.insert(key(&out)) {
                n += 1;
                let stem = p.file_stem().unwrap_or_default().to_string_lossy();
                out = plain.with_file_name(format!("{stem}-{n}-enhanced.{ext}"));
            }
            out
        })
        .collect()
}

/// `planned`, or the first of `planned-2`, `planned-3`... that is not there yet.
pub fn free_name(planned: &Path) -> PathBuf {
    let stem = planned.file_stem().unwrap_or_default().to_string_lossy();
    let ext = planned.extension().unwrap_or_default().to_string_lossy();
    (2..)
        .map(|n| planned.with_file_name(format!("{stem}-{n}.{ext}")))
        .find(|p| !p.exists())
        .filter(|_| planned.exists())
        .unwrap_or_else(|| planned.to_path_buf())
}

/// Whether the name is one this program gives its results.
fn is_result(p: &Path) -> bool {
    let stem = p.file_stem().unwrap_or_default().to_string_lossy();
    let name = match stem.rsplit_once('-') {
        Some((name, n)) if !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()) => name,
        _ => &stem,
    };
    name.ends_with("-enhanced")
}

/// The pictures among `files`; a folder stands for the pictures in it, without
/// the results that were saved next to them.
pub fn find_pictures(files: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for f in files {
        if f.is_dir() {
            let mut inside: Vec<PathBuf> = std::fs::read_dir(f)
                .into_iter()
                .flatten()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_file() && job::is_photo(p) && !is_result(p))
                .collect();
            inside.sort();
            out.extend(inside);
        } else if job::is_photo(f) {
            out.push(f.clone());
        }
    }
    out
}

/// 83.4 -> "1:23"; an hour or more -> "1:02:03".
pub fn clock(secs: f64) -> String {
    let s = secs.max(0.0) as u64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
    } else {
        format!("{}:{:02}", s / 60, s % 60)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summaries_say_what_is_set() {
        let mut s = Settings {
            denoise: "off".into(),
            ..Default::default()
        };
        assert_eq!(summary(Step::Transform, &s), "Nothing changed");
        assert_eq!(summary(Step::Finish, &s), "Nothing added");
        s.denoise = "light".into();
        s.brighten = 20;
        s.dehalo = 40;
        assert_eq!(
            summary(Step::Transform, &s),
            "Denoise light, brighten 20, outlines 40"
        );
        s.colour_align = Some((2, 5));
        assert_eq!(
            summary(Step::Transform, &s),
            "Denoise light, brighten 20, 2 more"
        );
        // Grain follows denoising until it is chosen.
        assert_eq!(summary(Step::Finish, &s), "Film grain 3");
        s.model = Some("m/realesr-general-x4v3_fp16.onnx".into());
        s.scale = 2;
        assert_eq!(summary(Step::Convert, &s), "Real-ESRGAN, 2 ×");
        s.ai_strength = 80;
        s.ai_sharpen = 20;
        assert_eq!(
            summary(Step::Convert, &s),
            "Real-ESRGAN, 2 ×, strength 80, sharpen 20"
        );
        s.double_rate = true;
        s.deinterlace = "off".into();
        assert_eq!(summary(Step::Extract, &s), "As it is");
    }

    #[test]
    fn one_precision_of_each_model_is_offered() {
        let lib: Vec<PathBuf> = [
            "a_fp16.onnx",
            "a_fp32.onnx",
            "b_fp16.onnx",
            "fastdvdnet_fp16.onnx",
            "mine.onnx",
        ]
        .map(PathBuf::from)
        .to_vec();
        let names = |v: Vec<PathBuf>| {
            v.iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            names(upscalers(&lib, true, None)),
            ["a_fp16.onnx", "b_fp16.onnx", "mine.onnx"]
        );
        // b exists in one precision only, so it is still offered.
        assert_eq!(
            names(upscalers(&lib, false, None)),
            ["a_fp32.onnx", "b_fp16.onnx", "mine.onnx"]
        );
        let other = Path::new("elsewhere/x.onnx");
        assert!(upscalers(&lib, true, Some(other)).contains(&other.to_path_buf()));
        assert_eq!(upscalers(&lib, true, Some(&lib[1])).len(), 4);
    }

    #[test]
    fn pictures_never_share_a_result() {
        let v: Vec<PathBuf> = ["p/a.jpg", "p/a.png", "p/b.jpg"]
            .map(PathBuf::from)
            .to_vec();
        let out = picture_outputs(&v, None, false);
        assert_eq!(out[0], Path::new("p/a-enhanced.jxl"));
        assert_eq!(out[1], Path::new("p/a-2-enhanced.jxl"));
        let out = picture_outputs(&v, Some(Path::new("q")), true);
        assert_eq!(out[2], Path::new("q/b-enhanced.png"));
    }

    #[test]
    fn a_new_result_never_takes_the_name_of_an_old_one() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("a-enhanced.jxl");
        assert_eq!(free_name(&p), p);
        std::fs::write(&p, b"x").unwrap();
        assert_eq!(free_name(&p), d.path().join("a-enhanced-2.jxl"));
        std::fs::write(d.path().join("a-enhanced-2.jxl"), b"x").unwrap();
        assert_eq!(free_name(&p), d.path().join("a-enhanced-3.jxl"));
    }

    #[test]
    fn a_folder_stands_for_its_pictures() {
        let d = tempfile::tempdir().unwrap();
        let results = ["b-enhanced.jxl", "b-enhanced-2.png"];
        for n in ["b.jpg", "a.png", "film.mp4", "notes.txt"]
            .into_iter()
            .chain(results)
        {
            std::fs::write(d.path().join(n), b"x").unwrap();
        }
        let found = find_pictures(&[d.path().to_path_buf(), "c.txt".into()]);
        assert_eq!(found, [d.path().join("a.png"), d.path().join("b.jpg")]);
        // Chosen by itself, a result is a picture like any other.
        let one = [d.path().join(results[0])];
        assert_eq!(find_pictures(&one), one);
    }

    #[test]
    fn times_read_like_a_clock() {
        assert_eq!(clock(83.4), "1:23");
        assert_eq!(clock(3723.0), "1:02:03");
        assert_eq!(clock(-1.0), "0:00");
    }
}
