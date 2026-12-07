//! Needs ffmpeg; skipped quietly when it is missing.
use std::path::Path;
use std::process::Command;

fn have_ffmpeg() -> bool {
    Command::new("ffmpeg").arg("-version").output().is_ok()
}

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_chitra-enhance"))
}

fn make_clip(p: &Path) {
    let st = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=25:duration=6",
        ])
        .args([
            "-f",
            "lavfi",
            "-i",
            "sine=duration=6",
            "-vf",
            "noise=alls=20:allf=t,interlace",
        ])
        .args([
            "-c:v",
            "libx264",
            "-flags",
            "+ilme+ildct",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
        ])
        .arg(p)
        .status()
        .unwrap();
    assert!(st.success());
}

fn frames(p: &Path) -> (String, String) {
    let o = Command::new("ffprobe")
        .args(["-v", "error", "-count_frames", "-select_streams", "v:0"])
        .args([
            "-show_entries",
            "stream=width,height,nb_read_frames",
            "-of",
            "csv=p=0",
        ])
        .arg(p)
        .output()
        .unwrap();
    let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
    let a = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "csv=p=0",
        ])
        .arg(p)
        .output()
        .unwrap();
    (s, String::from_utf8_lossy(&a.stdout).trim().to_string())
}

#[test]
fn stops_resumes_and_finishes_with_audio() {
    if !have_ffmpeg() {
        eprintln!("ffmpeg missing: skipped");
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let (i, o) = (d.path().join("in.mp4"), d.path().join("out.mp4"));
    make_clip(&i);
    let run = |extra: &[&str]| {
        bin()
            .args(["-i", i.to_str().unwrap(), "-o", o.to_str().unwrap()])
            .args([
                "--chunk-seconds",
                "2",
                "--codec",
                "h264",
                "--preset",
                "ultrafast",
            ])
            .args(if extra.contains(&"--denoise") {
                &[][..]
            } else {
                &["--denoise", "light"][..]
            })
            .args(extra)
            .output()
            .unwrap()
    };
    let first = run(&["--stop-after-chunks", "1"]);
    assert_eq!(
        first.status.code(),
        Some(130),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert!(!o.exists());
    let work = d.path().join("out.mp4.work");
    assert!(work.join("chunk_00000.mkv").exists());
    assert!(!work.join("chunk_00001.mkv").exists());

    // Other settings must not be mixed into the unfinished run.
    let other = run(&["--denoise", "strong"]);
    assert!(!other.status.success());
    assert!(String::from_utf8_lossy(&other.stderr).contains("--restart"));

    let second = run(&[]);
    assert!(
        second.status.success(),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );
    assert!(String::from_utf8_lossy(&second.stderr).contains("(1 resumed)"));
    let (video, audio) = frames(&o);
    assert_eq!(
        video, "320,240,75",
        "320x240 (2x), 6 s at 12.5 fps (interlace halves the rate)"
    );
    assert_eq!(audio, "aac");
    assert!(!work.exists(), "work folder is removed when done");
}

#[test]
fn refuses_the_input_as_output_and_a_missing_file() {
    let d = tempfile::tempdir().unwrap();
    let f = d.path().join("a.mp4");
    std::fs::write(&f, b"x").unwrap();
    let r = bin()
        .args(["-i", f.to_str().unwrap(), "-o", f.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!r.status.success());
    let r = bin()
        .args(["-i", "/nonexistent.mp4", "-o", "/tmp/x.mp4"])
        .output()
        .unwrap();
    assert!(!r.status.success());
}

/// Runs a real ONNX model when `ORT_DYLIB_PATH` and `CHITRA_TEST_MODEL` (any
/// scale) are set and the binary was built with `--features onnx`.
#[cfg(feature = "onnx")]
#[test]
fn an_onnx_model_doubles_the_frame_size() {
    let (Some(_), Some(model)) = (
        std::env::var_os("ORT_DYLIB_PATH"),
        std::env::var_os("CHITRA_TEST_MODEL"),
    ) else {
        eprintln!("no ONNX Runtime/model configured: skipped");
        return;
    };
    if !have_ffmpeg() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let (i, o) = (d.path().join("in.mp4"), d.path().join("out.mkv"));
    make_clip(&i);
    let r = bin()
        .args(["-i", i.to_str().unwrap(), "-o", o.to_str().unwrap()])
        .args(["--model", model.to_str().unwrap(), "--device", "cpu"])
        .args(["--scale", "2"])
        .args([
            "--codec",
            "h264",
            "--preset",
            "ultrafast",
            "--denoise",
            "off",
        ])
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert_eq!(frames(&o).0, "320,240,75");
}

/// A five-frame denoiser sees the whole clip: every frame comes out once, in
/// every chunk, including the last frames of a chunk that trail the decoder.
#[test]
fn a_temporal_stage_keeps_every_frame_of_every_chunk() {
    use chitra_enhance::{engine::Lanczos, ffmpeg, temporal::Identity, video};
    if !have_ffmpeg() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let (i, o) = (d.path().join("in.mp4"), d.path().join("out.mkv"));
    make_clip(&i);
    let tools = ffmpeg::Tools::locate(None).unwrap();
    let info = ffmpeg::probe(&tools, &i).unwrap();
    let opts = video::Options {
        input: i,
        output: o.clone(),
        tools,
        denoise: video::Denoise::Off,
        deinterlace: video::Deinterlace::Off,
        double_rate: false,
        qtgmc: None,
        codec: video::Codec::H264,
        on_gpu: false,
        crf: Some(20),
        preset: Some("ultrafast".into()),
        chunk_secs: 2.0,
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
    };
    let mut engine = Lanczos::new(1);
    let mut temporal = Identity;
    let s = video::run(&opts, &mut engine, Some(&mut temporal), &info).unwrap();
    assert_eq!(s.chunks, 3);
    assert_eq!(s.frames, 75);
    assert_eq!(frames(&o).0, "160,120,75");
}

/// A real five-frame model (FastDVDnet), when `CHITRA_TEST_TEMPORAL_MODEL` is set.
#[cfg(feature = "onnx")]
#[test]
fn a_five_frame_onnx_model_denoises_without_changing_the_size() {
    let (Some(_), Some(model)) = (
        std::env::var_os("ORT_DYLIB_PATH"),
        std::env::var_os("CHITRA_TEST_TEMPORAL_MODEL"),
    ) else {
        eprintln!("no ONNX Runtime/temporal model configured: skipped");
        return;
    };
    if !have_ffmpeg() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let (i, o) = (d.path().join("in.mp4"), d.path().join("out.mkv"));
    make_clip(&i);
    let r = bin()
        .args(["-i", i.to_str().unwrap(), "-o", o.to_str().unwrap()])
        .args(["--temporal-model", model.to_str().unwrap()])
        .args(["--device", "cpu", "--scale", "1", "--denoise", "off"])
        .args(["--codec", "h264", "--preset", "ultrafast", "--grain", "0"])
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert_eq!(frames(&o).0, "160,120,75");
}

#[test]
fn a_preview_makes_a_short_clip_and_a_before_after_picture_without_touching_real_output() {
    if !have_ffmpeg() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let (i, o) = (d.path().join("in.mp4"), d.path().join("prev.mp4"));
    make_clip(&i);
    let run = |extra: &[&str]| {
        bin()
            .args(["-i", i.to_str().unwrap(), "-o", o.to_str().unwrap()])
            .args(["--preview", "2", "--denoise", "off", "--codec", "h264"])
            .args(["--preset", "ultrafast", "--scale", "2"])
            .args(extra)
            .output()
            .unwrap()
    };
    let r = run(&[]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    // 2 s of the 12.5 fps (interlaced-halved) test clip, doubled in size.
    let (w, h, n) = {
        let s = frames(&o).0;
        let v: Vec<&str> = s.split(',').collect();
        (
            v[0].to_string(),
            v[1].to_string(),
            v[2].parse::<u32>().unwrap(),
        )
    };
    assert_eq!((w.as_str(), h.as_str()), ("320", "240"));
    assert!((24..=26).contains(&n), "{n} frames");
    let still = image::open(d.path().join("prev.compare.png")).unwrap();
    assert_eq!(
        (still.width(), still.height()),
        (640, 240),
        "two pictures side by side"
    );
    // A second preview must not silently replace an existing file.
    let again = run(&[]);
    assert!(!again.status.success());
    assert!(String::from_utf8_lossy(&again.stderr).contains("--force"));
    assert!(run(&["--force"]).status.success());
}

#[test]
fn noise_can_be_measured_and_previews_are_capped_at_30_seconds() {
    if !have_ffmpeg() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let (i, o) = (d.path().join("in.mp4"), d.path().join("out.mp4"));
    make_clip(&i);
    let r = bin()
        .args([
            "-i",
            i.to_str().unwrap(),
            "-o",
            o.to_str().unwrap(),
            "--measure-noise",
        ])
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let out = String::from_utf8_lossy(&r.stdout);
    let (measured, suggested) = chitra_enhance::job::parse_noise(out.trim()).expect(&out);
    assert!((0.0..40.0).contains(&measured), "{measured}");
    let want = (measured * 1.6).clamp(3.0, 60.0);
    assert!((suggested - want).abs() < 1.0, "{suggested} vs {want}");
    assert!(!o.exists(), "measuring writes nothing");
    let r = bin()
        .args([
            "-i",
            i.to_str().unwrap(),
            "-o",
            o.to_str().unwrap(),
            "--preview",
            "31",
        ])
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("1 to 30"));
}

/// An upscaler and a five-frame denoiser in the same run (ONNX Runtime allows
/// one environment per process, so they must share it). Needs ORT_DYLIB_PATH,
/// CHITRA_TEST_MODEL and CHITRA_TEST_TEMPORAL_MODEL.
#[cfg(feature = "onnx")]
#[test]
fn an_upscaler_and_a_denoiser_work_together() {
    let (Some(_), Some(up), Some(dn)) = (
        std::env::var_os("ORT_DYLIB_PATH"),
        std::env::var_os("CHITRA_TEST_MODEL"),
        std::env::var_os("CHITRA_TEST_TEMPORAL_MODEL"),
    ) else {
        eprintln!("models not configured: skipped");
        return;
    };
    if !have_ffmpeg() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let (i, o) = (d.path().join("in.mp4"), d.path().join("out.mkv"));
    make_clip(&i);
    let r = bin()
        .args(["-i", i.to_str().unwrap(), "-o", o.to_str().unwrap()])
        .args(["--model", up.to_str().unwrap()])
        .args(["--temporal-model", dn.to_str().unwrap()])
        .args(["--device", "cpu", "--denoise", "off", "--grain", "0"])
        .args(["--codec", "h264", "--preset", "ultrafast", "--scale", "2"])
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert_eq!(frames(&o).0, "320,240,75");
}

#[test]
fn an_existing_video_result_is_not_replaced_without_force_and_dashed_names_are_safe() {
    if !have_ffmpeg() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    // A file name that starts with "-" must not be taken for an ffmpeg option.
    let (i, o) = (d.path().join("-in.mp4"), d.path().join("-out.mp4"));
    make_clip(&i);
    let run = |extra: &[&str]| {
        bin()
            .current_dir(d.path())
            .args(["-i", "./-in.mp4", "-o", "./-out.mp4", "--scale", "1"])
            .args([
                "--denoise",
                "off",
                "--codec",
                "h264",
                "--preset",
                "ultrafast",
            ])
            .args(extra)
            .output()
            .unwrap()
    };
    let r = run(&[]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let before = std::fs::metadata(&o).unwrap().len();
    let again = run(&[]);
    assert!(!again.status.success());
    assert!(String::from_utf8_lossy(&again.stderr).contains("--force"));
    assert_eq!(
        std::fs::metadata(&o).unwrap().len(),
        before,
        "left untouched"
    );
    assert!(run(&["--force"]).status.success());
}

#[test]
fn an_enormous_enlargement_is_refused_up_front() {
    if !have_ffmpeg() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let (i, o) = (d.path().join("in.mp4"), d.path().join("out.mp4"));
    // 4000x3000 enlarged 4x is 192 million pixels a frame.
    let st = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=4000x3000:r=5:d=1",
        ])
        .args(["-c:v", "libx264", "-preset", "ultrafast"])
        .arg(&i)
        .status()
        .unwrap();
    assert!(st.success());
    let r = bin()
        .args([
            "-i",
            i.to_str().unwrap(),
            "-o",
            o.to_str().unwrap(),
            "--scale",
            "4",
        ])
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert!(
        String::from_utf8_lossy(&r.stderr).contains("limit"),
        "{}",
        String::from_utf8_lossy(&r.stderr)
    );
    assert!(!o.exists());
}

/// Interlaced pictures in a file whose header says nothing about fields (as
/// many captures do) are still recognised; progressive ones are left alone.
#[test]
fn interlacing_is_found_even_when_the_header_is_silent() {
    use chitra_enhance::ffmpeg;
    if !have_ffmpeg() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let tools = ffmpeg::Tools::locate(None).unwrap();
    let make = |name: &str, vf: &str| {
        let p = d.path().join(name);
        let st = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i"])
            .arg("testsrc2=size=320x240:rate=50:duration=3")
            .args(["-vf", vf, "-c:v", "mjpeg", "-q:v", "2"])
            .arg(&p)
            .status()
            .unwrap();
        assert!(st.success());
        p
    };
    // `setfield=prog` removes the flags, so only the picture shows the combing.
    // In AVI the header says nothing about fields.
    let woven = make("woven.avi", "interlace,setfield=prog");
    let flat = make("flat.avi", "fps=25");
    assert!(ffmpeg::probe(&tools, &woven).unwrap().interlaced);
    assert!(!ffmpeg::probe(&tools, &flat).unwrap().interlaced);
}

#[test]
fn analyze_suggests_settings_that_run_and_changes_nothing() {
    if !have_ffmpeg() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let i = d.path().join("in.mp4");
    make_clip(&i);
    let before = std::fs::read(&i).unwrap();
    let r = bin()
        .args(["-i", i.to_str().unwrap(), "--analyze", "--progress"])
        // No downloaded models, so the suggestion must work with what is built in.
        .env("XDG_DATA_HOME", d.path())
        .env("LOCALAPPDATA", d.path())
        .env("HOME", d.path())
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let out = String::from_utf8_lossy(&r.stdout);
    let report = out
        .lines()
        .find_map(chitra_enhance::job::parse_analysis)
        .expect(&out);
    assert_eq!((report.width, report.height), (160, 120));
    assert!(!report.suggestion.five_frame && !report.suggestion.ai_upscaler);
    assert!(out.contains("Command with these settings"), "{out}");
    assert_eq!(std::fs::read(&i).unwrap(), before);
    assert_eq!(
        std::fs::read_dir(d.path()).unwrap().count(),
        1,
        "nothing new written"
    );
    // The command it prints really runs, however the program was built.
    #[cfg(unix)]
    {
        let line = out
            .lines()
            .find(|l| l.trim_start().starts_with("chitra-enhance "))
            .expect(&out);
        let program = chitra_enhance::job::quote(env!("CARGO_BIN_EXE_chitra-enhance"));
        let line = line.trim_start().replacen("chitra-enhance", &program, 1);
        let r = Command::new("sh")
            .arg("-c")
            .arg(format!("{line} --dry-run"))
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&r.stderr);
        assert!(r.status.success(), "{line}\n{err}");
    }
    // Without --analyze an output is still required.
    let r = bin().args(["-i", i.to_str().unwrap()]).output().unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("-o"));
}

/// A real DVD image, when `CHITRA_TEST_DVD` names one (at least two titles) and
/// ffmpeg can read DVDs: list, analyse, restore every title, refuse a title that
/// is not there.
#[test]
fn a_dvd_image_is_listed_analysed_and_restored() {
    let Some(iso) = std::env::var_os("CHITRA_TEST_DVD") else {
        eprintln!("CHITRA_TEST_DVD not set: skipped");
        return;
    };
    let iso = std::path::PathBuf::from(iso);
    let d = tempfile::tempdir().unwrap();
    let run = |args: &[&str]| {
        bin()
            .arg("-i")
            .arg(&iso)
            .args(args)
            .current_dir(d.path())
            .output()
            .unwrap()
    };
    let r = run(&["--list-titles", "--progress"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let titles: Vec<(u32, f64)> = String::from_utf8_lossy(&r.stdout)
        .lines()
        .filter_map(chitra_enhance::job::parse_title)
        .collect();
    assert!(titles.len() >= 2, "{titles:?}");
    let r = run(&["--analyze", "--progress"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert!(
        String::from_utf8_lossy(&r.stdout)
            .lines()
            .any(|l| chitra_enhance::job::parse_analysis(l).is_some())
    );
    let fast = [
        "--scale",
        "1",
        "--denoise",
        "off",
        "--codec",
        "h264",
        "--preset",
        "ultrafast",
    ];
    let r = run(&[&["-o", "all", "--title", "all"][..], &fast].concat());
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let made: Vec<_> = std::fs::read_dir(d.path().join("all"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        made.len(),
        titles.len(),
        "one result per title, no leftover copies: {made:?}"
    );
    assert!(made.iter().all(|n| n.ends_with(".mp4")), "{made:?}");
    assert!(!run(&["-o", "x.mp4", "--title", "98"]).status.success());
}

#[test]
fn black_edges_can_be_cut_and_a_preview_estimates_the_whole_job() {
    if !have_ffmpeg() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let (i, o) = (d.path().join("in.mp4"), d.path().join("out.mp4"));
    make_clip(&i);
    let run = |out: &std::path::Path, extra: &[&str]| {
        bin()
            .args(["-i", i.to_str().unwrap(), "-o", out.to_str().unwrap()])
            .args(["--scale", "1", "--denoise", "off", "--codec", "h264"])
            .args(["--preset", "ultrafast", "--grain", "0"])
            .args(extra)
            .output()
            .unwrap()
    };
    let r = run(
        &o,
        &[
            "--crop",
            "10:6:2:2",
            "--colour-shift",
            "-5:3",
            "--colour-align",
            "-2:3",
            "--dehalo",
            "40",
            "--brighten",
            "30",
            "--sharpen",
            "20",
            "--smooth",
            "50",
        ],
    );
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert_eq!(frames(&o).0, "144,116,75");
    let r = run(&d.path().join("p.mp4"), &["--preview", "1"]);
    assert!(r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("whole video would take about"));
    for bad in [
        ["--crop", "3:0:0:0"],
        ["--crop", "100:100:0:0"],
        ["--colour-shift", "90:0"],
        ["--colour-align", "20:0"],
        ["--dehalo", "101"],
        ["--brighten", "101"],
        ["--sharpen", "101"],
        ["--smooth", "101"],
    ] {
        let r = run(&d.path().join("bad.mp4"), &bad);
        assert!(!r.status.success(), "{bad:?}");
    }
    assert!(!d.path().join("bad.mp4").exists());
}

#[test]
fn the_models_command_lists_and_refuses_unknown_names_without_touching_the_network() {
    let d = tempfile::tempdir().unwrap();
    let run = |args: &[&str]| {
        bin()
            .arg("models")
            .args(args)
            // Keep the models folder inside the temp dir on every OS.
            .env("XDG_DATA_HOME", d.path())
            .env("LOCALAPPDATA", d.path())
            .env("HOME", d.path())
            .output()
            .unwrap()
    };
    let r = run(&["list"]);
    assert!(r.status.success());
    let out = String::from_utf8_lossy(&r.stdout);
    assert!(
        out.contains("fastdvdnet_fp16.onnx") && out.contains("not installed"),
        "{out}"
    );
    let r = run(&["get", "no-such-model"]);
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("no model matches"));
    assert!(!run(&["frobnicate"]).status.success());
}

#[test]
fn a_folder_is_a_batch_that_skips_finished_files_and_survives_a_bad_one() {
    if !have_ffmpeg() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let (inp, out) = (d.path().join("tapes"), d.path().join("done"));
    std::fs::create_dir(&inp).unwrap();
    make_clip(&inp.join("a.mp4"));
    image::RgbImage::from_fn(30, 20, |x, y| {
        image::Rgb([(x * 8) as u8, (y * 12) as u8, 90])
    })
    .save(inp.join("b.png"))
    .unwrap();
    std::fs::write(inp.join("notes.txt"), "not media").unwrap();
    std::fs::write(inp.join("broken.avi"), "not a video").unwrap();
    let run = || {
        bin()
            .args(["-i", inp.to_str().unwrap(), "-o", out.to_str().unwrap()])
            .args(["--scale", "1", "--denoise", "off", "--codec", "h264"])
            .args(["--preset", "ultrafast", "--grain", "0"])
            .output()
            .unwrap()
    };
    let r = run();
    let err = String::from_utf8_lossy(&r.stderr);
    assert!(
        !r.status.success(),
        "the broken file makes the batch fail overall"
    );
    assert!(
        err.contains("FAILED") && err.contains("broken.avi"),
        "{err}"
    );
    assert!(err.contains("2 done") || err.contains("2 done,"), "{err}");
    assert_eq!(frames(&out.join("a-enhanced.mp4")).0, "160,120,75");
    assert!(out.join("b-enhanced.jxl").is_file());
    assert!(!out.join("notes-enhanced.mp4").exists());
    // Without the bad file, a second run only skips.
    std::fs::remove_file(inp.join("broken.avi")).unwrap();
    let r = run();
    let err = String::from_utf8_lossy(&r.stderr);
    assert!(r.status.success(), "{err}");
    assert_eq!(err.matches("already done").count(), 2, "{err}");
    // The output folder may not be the input folder.
    let same = bin()
        .args(["-i", inp.to_str().unwrap(), "-o", inp.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!same.status.success());
    assert!(String::from_utf8_lossy(&same.stderr).contains("must not be the input folder"));
}

#[test]
fn photo_mode_writes_16_bit_png_and_refuses_to_overwrite() {
    let d = tempfile::tempdir().unwrap();
    let i = d.path().join("p.png");
    let img = image::RgbImage::from_fn(30, 20, |x, y| {
        image::Rgb([(x * 8) as u8, (y * 12) as u8, 90])
    });
    img.save(&i).unwrap();
    let o = d.path().join("big.png");
    let run = |extra: &[&str]| {
        bin()
            .args([
                "-i",
                i.to_str().unwrap(),
                "-o",
                o.to_str().unwrap(),
                "--scale",
                "2",
            ])
            .args(extra)
            .output()
            .unwrap()
    };
    let r = run(&[]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert!(String::from_utf8_lossy(&r.stderr).contains("30x20 -> 60x40"));
    let again = run(&[]);
    assert!(!again.status.success());
    assert!(String::from_utf8_lossy(&again.stderr).contains("--force"));
    assert!(run(&["--force"]).status.success());
    let jxl = d.path().join("big.jxl");
    let r = bin()
        .args([
            "-i",
            i.to_str().unwrap(),
            "-o",
            jxl.to_str().unwrap(),
            "--scale",
            "2",
            "--jxl-distance",
            "0.5",
        ])
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert!(jxl.metadata().unwrap().len() > 0);
}

#[test]
fn three_options_are_tried_on_a_sample_and_nothing_else_is_touched() {
    if !have_ffmpeg() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let input = d.path().join("tape.mp4");
    make_clip(&input);
    let before = std::fs::read(&input).unwrap();
    // No models in this home, so the choices are three ways of cleaning.
    let run = |extra: &[&str]| {
        bin()
            .env("HOME", d.path())
            .env("USERPROFILE", d.path())
            .env("LOCALAPPDATA", d.path())
            .env_remove("XDG_DATA_HOME")
            .arg("-i")
            .arg(&input)
            .args([
                "--options",
                "--preview",
                "1",
                "--codec",
                "h264",
                "--progress",
            ])
            .args(extra)
            .output()
            .unwrap()
    };
    let o = run(&[]);
    let out = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let found = out
        .lines()
        .find_map(chitra_enhance::job::parse_options)
        .expect("an OPTIONS line");
    assert_eq!(found.offers.len(), 3);
    assert_eq!(
        found.offers.iter().filter(|o| o.choice.recommended).count(),
        1
    );
    for offer in &found.offers {
        assert!(offer.speed.is_some(), "{:?}", offer.error);
        // One second, enlarged 2x (more frames if both half-pictures are kept).
        let (picture, count) = {
            let s = frames(&offer.clip).0;
            let (picture, count) = s.rsplit_once(',').unwrap();
            (picture.to_string(), count.parse::<u32>().unwrap())
        };
        assert_eq!(picture, "320,240");
        assert!((11..=30).contains(&count), "{count} frames");
        assert!(offer.picture.is_file());
    }
    assert!(found.together.is_some_and(|p| p.is_file()));
    // The samples are in a folder of their own; the full result was not made.
    assert!(d.path().join("tape-options").is_dir());
    assert!(!d.path().join("tape-enhanced.mp4").exists());
    assert_eq!(std::fs::read(&input).unwrap(), before);
    // Each choice comes with a command that carries the user's own settings.
    assert_eq!(out.matches("To use it: chitra-enhance").count(), 3);
    assert_eq!(out.matches("--codec h264").count(), 3);

    let again = run(&[]);
    assert!(!again.status.success());
    assert!(String::from_utf8_lossy(&again.stderr).contains("--force"));
    assert!(run(&["--force"]).status.success());
}

#[test]
fn a_still_shows_the_video_and_a_preview_can_start_anywhere() {
    if !have_ffmpeg() {
        eprintln!("ffmpeg not found: skipped");
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let clip = d.path().join("clip.mp4");
    make_clip(&clip);
    let still = |at: &str, name: &str| {
        let png = d.path().join(name);
        let out = bin()
            .arg("-i")
            .arg(&clip)
            .arg("-o")
            .arg(&png)
            .args(["--still", at])
            .output()
            .unwrap();
        (out, png)
    };
    let (out, png) = still("1", "still.png");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let facts = String::from_utf8_lossy(&out.stdout)
        .lines()
        .find_map(chitra_enhance::job::parse_video)
        .expect("a VIDEO line");
    let picture = image::open(&png).unwrap();
    assert!(facts.seconds > 1.0);
    assert_eq!(
        (picture.width(), picture.height()),
        (facts.width, facts.height)
    );
    // Past the end still gives a frame; an existing file and a bad time do not.
    assert!(still("9999", "late.png").0.status.success());
    assert!(!still("1", "still.png").0.status.success());
    assert!(!still("-1", "bad.png").0.status.success());
    assert!(!still("1", "bad.mp4").0.status.success());

    let preview = |at: &str| {
        let o = d.path().join("p.mp4");
        bin()
            .arg("-i")
            .arg(&clip)
            .arg("-o")
            .arg(&o)
            .args(["--preview", "1", "--scale", "1", "--denoise", "off"])
            .args(["--force", "--preview-at", at])
            .output()
            .unwrap()
            .status
            .success()
    };
    assert!(preview("0"));
    let first = std::fs::read(d.path().join("p.compare.png")).unwrap();
    assert!(preview("9999"), "moved back to fit");
    let last = std::fs::read(d.path().join("p.compare.png")).unwrap();
    assert!(first != last, "another place in the video");
    assert!(!preview("nan"));
}

/// Needs ORT_DYLIB_PATH and CHITRA_TEST_MODEL (a 4x upscaler).
#[cfg(feature = "onnx")]
#[test]
fn shrinking_inside_the_model_matches_shrinking_afterwards() {
    use chitra_enhance::engine::{Engine, Rescaled};
    use chitra_enhance::finish::{Finish, Finished};
    use chitra_enhance::onnx::{Device, OnnxEngine};
    let (Some(_), Some(model)) = (
        std::env::var_os("ORT_DYLIB_PATH"),
        std::env::var_os("CHITRA_TEST_MODEL"),
    ) else {
        eprintln!("CHITRA_TEST_MODEL not set: skipped");
        return;
    };
    let load = |tile| OnnxEngine::load(Path::new(&model), Device::Cpu, 2048, tile).unwrap();
    if load(None).scale() != 4 {
        return;
    }
    assert!(
        !load(None).adjust_anywhere(3, Finish::default()),
        "only halving is done"
    );
    let finishes = [(100, 0), (60, 0), (100, 50), (70, 30)]
        .map(|(strength, sharpen)| Finish { strength, sharpen });
    // One tile, and several with a size that needs padding.
    for ((w, h, tile), finish) in [(70usize, 45usize, None), (150, 90, Some(64))]
        .into_iter()
        .flat_map(|size| finishes.map(|f| (size, f)))
    {
        let mut inside = load(tile);
        assert!(
            inside.adjust_anywhere(2, finish),
            "the model can be changed"
        );
        assert_eq!(inside.scale(), 2);
        assert!(inside.describe().contains("4x shrunk to 2x"));
        let mut after = Finished::wrap(Rescaled::wrap(Box::new(load(tile)), 2), finish);
        // Slopes and hard edges.
        let picture: Vec<u8> = (0..w * h * 3)
            .map(|i| {
                let (x, y, c) = (i / 3 % w, i / 3 / w, i % 3);
                if (x / 9 + y / 7) % 2 == 0 {
                    ((x * 3 + y * 2 + c * 40) % 256) as u8
                } else {
                    230
                }
            })
            .collect();
        let a = inside.process(&picture, w, h).unwrap();
        let b = after.process(&picture, w, h).unwrap();
        assert_eq!((a.len(), b.len()), (w * h * 12, w * h * 12));
        // Away from the border, where the two filters treat the edge alike.
        let (mut sum, mut n) = (0.0f64, 0u64);
        for y in 6..h * 2 - 6 {
            for x in 6..w * 2 - 6 {
                for c in 0..3 {
                    let i = (y * w * 2 + x) * 3 + c;
                    let d = f64::from(a[i]) - f64::from(b[i]);
                    sum += d * d;
                    n += 1;
                }
            }
        }
        let psnr = 10.0 * (255.0f64 * 255.0 / (sum / n as f64).max(1e-9)).log10();
        eprintln!("{w}x{h} {finish:?}: {psnr:.1} dB");
        assert!(psnr > 45.0, "{w}x{h} {finish:?}: only {psnr:.1} dB alike");
    }
}

/// The mean brightness of every frame.
fn brightness(p: &Path) -> Vec<f64> {
    let o = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(p)
        .args(["-vf", "scale=1:1:flags=area,format=gray"])
        .args(["-fps_mode", "passthrough"])
        .args(["-f", "rawvideo", "-"])
        .output()
        .unwrap();
    o.stdout.iter().map(|&v| f64::from(v)).collect()
}

#[test]
fn a_picture_that_starts_after_the_sound_stays_in_step_across_chunks() {
    if !have_ffmpeg() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let (i, o) = (d.path().join("late.mkv"), d.path().join("out.mkv"));
    // Every frame a little brighter than the one before; the sound is 0.4 s ahead.
    let st = Command::new("ffmpeg")
        .args(["-v", "error", "-f", "lavfi", "-i", "sine=duration=5.4"])
        .args(["-itsoffset", "0.4", "-f", "lavfi", "-i"])
        .arg("color=gray:size=64x64:rate=25:duration=5,format=gray,geq=lum=40+N,format=yuv420p")
        .args([
            "-map",
            "0",
            "-map",
            "1",
            "-c:v",
            "ffv1",
            "-c:a",
            "pcm_s16le",
        ])
        .arg(&i)
        .status()
        .unwrap();
    assert!(st.success());
    let r = bin()
        .arg("-i")
        .arg(&i)
        .arg("-o")
        .arg(&o)
        .args(["--denoise", "off", "--grain", "0", "--chunk-seconds", "2"])
        .args(["--crf", "1", "--encoder", "cpu"])
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let seen = brightness(&o);
    // 10 frames until the picture starts, then the 125 of the source.
    assert_eq!(seen.len(), 135);
    let source = brightness(&i);
    for (n, v) in seen.iter().enumerate() {
        let want = source[n.saturating_sub(10)];
        assert!((v - want).abs() <= 1.0, "frame {n}: {v}, not {want}");
    }
}

/// ffmpeg cannot find the exact place in a DVD's kind of file: it starts with the next
/// whole picture after it, up to half a second late.
#[test]
fn chunks_of_a_dvd_file_join_without_a_frozen_picture() {
    if !have_ffmpeg() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let i = d.path().join("in.mpg");
    let st = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "lavfi", "-i"])
        .arg("testsrc2=size=160x120:rate=25:duration=8")
        .args(["-c:v", "mpeg2video", "-q:v", "2", "-g", "15", "-bf", "2"])
        .args(["-f", "dvd"])
        .arg(&i)
        .status()
        .unwrap();
    assert!(st.success());
    let make = |name: &str, secs: &str| {
        let o = d.path().join(name);
        let r = bin()
            .arg("-i")
            .arg(&i)
            .arg("-o")
            .arg(&o)
            .args(["--denoise", "off", "--scale", "1", "--codec", "h264"])
            .args(["--encoder", "cpu", "--crf", "5", "--chunk-seconds", secs])
            .output()
            .unwrap();
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        o
    };
    let (whole, joined) = (make("whole.mkv", "60"), make("joined.mkv", "1.9"));
    assert_eq!(frames(&whole).0, frames(&joined).0);
    let r = Command::new("ffmpeg")
        .args(["-hide_banner", "-i"])
        .arg(&whole)
        .arg("-i")
        .arg(&joined)
        .args(["-lavfi", "psnr=stats_file=-", "-f", "null", "-"])
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&r.stdout).into_owned();
    let psnr = |l: &str| -> Option<f64> {
        let v = l.split("psnr_avg:").nth(1)?.split_whitespace().next()?;
        v.parse().ok()
    };
    let each: Vec<f64> = log.lines().filter_map(psnr).collect();
    assert!(each.len() >= 195, "{}", each.len());
    let wrong = each.iter().filter(|v| **v < 35.0).count();
    assert_eq!(wrong, 0, "frames out of place: {each:?}");
}

/// Stands in for the Python that runs QTGMC: passes the frames on as they are.
#[cfg(unix)]
#[test]
fn qtgmc_runs_between_two_ffmpegs_and_its_failure_is_not_hidden() {
    use std::os::unix::fs::PermissionsExt;
    if !have_ffmpeg() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let (i, o) = (d.path().join("in.mp4"), d.path().join("out.mkv"));
    make_clip(&i);
    let python = |name: &str, body: &str| {
        let p = d.path().join(name);
        // Arguments: -I -c <script> check, or -I -c <script> width height ...
        std::fs::write(
            &p,
            format!("#!/bin/sh\nif [ \"$4\" = check ]; then {body}\n"),
        )
        .unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
        p
    };
    let run = |python: &Path, want: &str| {
        bin()
            .arg("-i")
            .arg(&i)
            .arg("-o")
            .arg(&o)
            .args(["--force", "--restart", "--chunk-seconds", "2"])
            .args(["--deinterlacer", want, "--qtgmc-python"])
            .arg(python)
            .output()
            .unwrap()
    };
    let good = python("good", "echo ok; exit 0; fi; exec cat");
    let r = run(&good, "qtgmc");
    let log = String::from_utf8_lossy(&r.stderr).into_owned();
    assert!(r.status.success() && log.contains("QTGMC"), "{log}");
    assert_eq!(frames(&o).0, "320,240,75");

    // Not installed properly: an error if asked for, else bwdif.
    let bad = python("bad", "echo no mvtools >&2; exit 1; fi; exit 1");
    let r = run(&bad, "qtgmc");
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("no mvtools"));
    let r = run(&bad, "auto");
    let log = String::from_utf8_lossy(&r.stderr).into_owned();
    assert!(r.status.success() && log.contains("bwdif instead"), "{log}");

    // Breaks off half-way: the job fails rather than leaving a short video.
    let dies = python("dies", "echo ok; exit 0; fi; head -c 300000; exit 3");
    let r = run(&dies, "qtgmc");
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("QTGMC failed"));
}

/// A stand-in for FlashVSR that returns each clip only once it has all of it, with
/// every pixel doubled, as the real one returns frames long after they went in.
#[cfg(unix)]
#[test]
fn flashvsr_serves_every_chunk_from_one_process_and_its_failure_is_not_hidden() {
    use std::os::unix::fs::PermissionsExt;
    if !have_ffmpeg() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let (i, o) = (d.path().join("in.mp4"), d.path().join("out.mkv"));
    make_clip(&i);
    let install = |name: &str, per_clip: &str| {
        let f = d.path().join(name);
        for part in ["venv/bin", "src/ckpts/turbo"] {
            std::fs::create_dir_all(f.join(part)).unwrap();
        }
        std::fs::write(f.join("src/ckpts/turbo/dit.safetensors"), "").unwrap();
        // Arguments: -I -X utf8 -c <script> folder width height scale colours.
        let body = format!(
            "#!/usr/bin/env python3
import sys
folder, w, h, s = sys.argv[6], *map(int, sys.argv[7:10])
open(folder + '/starts', 'a').write(sys.argv[10] + '\\n')
i, o = sys.stdin.buffer, sys.stdout.buffer
o.write(b'ready\\n'); o.flush()
while i.read(1) == b'\\1':
    clip = [i.read(w * h * 3)]
    while i.read(1) == b'\\1':
        clip.append(i.read(w * h * 3))
    {per_clip}
    for f in clip:
        for y in range(h):
            row = f[y * w * 3:(y + 1) * w * 3]
            o.write(b''.join(row[x:x + 3] * s for x in range(0, w * 3, 3)) * s)
    o.flush()
"
        );
        let p = f.join("venv/bin/python");
        std::fs::write(&p, body).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
        f
    };
    let run = |folder: &Path, more: &[&str]| {
        let r = bin()
            .arg("-i")
            .arg(&i)
            .arg("-o")
            .arg(&o)
            .args(["--force", "--restart", "--chunk-seconds", "2"])
            .args(["--model", "flashvsr", "--flashvsr-folder"])
            .arg(folder)
            .args(more)
            .output()
            .unwrap();
        (
            r.status.success(),
            String::from_utf8_lossy(&r.stderr).into_owned(),
        )
    };
    let good = install("good", "pass");
    let (ok, log) = run(&good, &["--smooth", "50", "--ai-strength", "50"]);
    assert!(ok && log.contains("FlashVSR 2x"), "{log}");
    assert_eq!(frames(&o).0, "320,240,75");
    let starts = || std::fs::read_to_string(good.join("starts")).unwrap();
    assert_eq!(starts(), "source\n", "one process for all three chunks");
    let (ok, log) = run(&good, &["--flashvsr-colours", "model", "--scale", "1"]);
    assert!(ok, "{log}");
    assert_eq!(frames(&o).0, "160,120,75");
    assert_eq!(starts(), "source\nmodel\n");

    // Breaks off: the job fails rather than leaving a short video.
    let (ok, log) = run(&install("dies", "sys.exit('no memory')"), &[]);
    assert!(
        !ok && log.contains("no memory") && log.contains("FlashVSR failed"),
        "{log}"
    );
    let (ok, log) = run(&d.path().join("nowhere"), &[]);
    assert!(!ok && log.contains("optional extra"), "{log}");
}

/// A stand-in for SeedVR2 that writes the photo with a size of its own choosing.
#[cfg(unix)]
#[test]
fn seedvr2_enlarges_a_photo_exactly_and_its_failure_is_not_hidden() {
    use std::os::unix::fs::PermissionsExt;
    let d = tempfile::tempdir().unwrap();
    let (i, o) = (d.path().join("in.png"), d.path().join("out.png"));
    let px: Vec<u8> = (0..45 * 30 * 3).map(|i| (i % 251) as u8).collect();
    image::save_buffer(&i, &px, 45, 30, image::ColorType::Rgb8).unwrap();
    // The stand-in returns this, a little too large.
    image::save_buffer(
        d.path().join("big.png"),
        &vec![90u8; 144 * 96 * 3],
        144,
        96,
        image::ColorType::Rgb8,
    )
    .unwrap();
    let install = |name: &str, body: &str| {
        let f = d.path().join(name);
        let weights = f.join("src/models/SEEDVR2");
        std::fs::create_dir_all(f.join("venv/bin")).unwrap();
        std::fs::create_dir_all(&weights).unwrap();
        std::fs::write(weights.join("seedvr2_ema_3b_fp8_e4m3fn.safetensors"), "").unwrap();
        // Arguments: -I -X utf8 -c <script> folder in out short-side.
        let p = f.join("venv/bin/python");
        std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
        f
    };
    let run = |folder: &Path, input: &Path| {
        let r = bin()
            .arg("-i")
            .arg(input)
            .arg("-o")
            .arg(&o)
            .args(["--force", "--scale", "3", "--ai-strength", "80"])
            .args(["--model", "seedvr2", "--seedvr2-folder"])
            .arg(folder)
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&r.stderr).into_owned();
        (r.status.success(), log)
    };
    let good = install("good", r#"[ "$9" = 90 ] && cp "$6/../big.png" "$8""#);
    let (ok, log) = run(&good, &i);
    assert!(ok && log.contains("SeedVR2 3x"), "{log}");
    assert_eq!(image::image_dimensions(&o).unwrap(), (135, 90));

    let (ok, log) = run(&install("dies", "echo no memory >&2; exit 3"), &i);
    assert!(
        !ok && log.contains("no memory") && log.contains("SeedVR2 failed"),
        "{log}"
    );
    let (ok, log) = run(&d.path().join("nowhere"), &i);
    assert!(!ok && log.contains("models get seedvr2"), "{log}");
}
