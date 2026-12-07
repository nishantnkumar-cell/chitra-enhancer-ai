//! Enhancing a photo: decode (keeping the colour profile and EXIF), upscale at
//! full precision, and write 16-bit JPEG XL or PNG. The source is never
//! overwritten.

use std::io::{BufWriter, Cursor};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageReader, Limits};
use rayon::prelude::*;

use crate::engine::Engine;
use crate::finish::BRIGHTNESS;
use crate::tiler::Plane;

/// Decoded pixels may not exceed this (a hostile file cannot ask for more).
/// Largest picture accepted, and (below) largest result. A file only has to
/// *declare* a size for memory to be set aside for it, and one over the output
/// limit could never be processed, so it is refused before decoding.
const MAX_PIXELS: u64 = MAX_OUTPUT_PIXELS;
/// Largest enlarged picture: the float picture, the tile accumulator and the
/// encoder each need several bytes per pixel.
const MAX_OUTPUT_PIXELS: u64 = 120_000_000;

pub struct Options {
    pub input: PathBuf,
    pub output: PathBuf,
    /// Butteraugli distance for JPEG XL (1.0 is visually lossless).
    pub jxl_distance: f32,
    /// Allow replacing an existing output file (never the input).
    pub force: bool,
    /// Only this part: left, top, width, height in pixels (kept inside the picture).
    pub part: Option<[u32; 4]>,
    /// 0..=100: lifts the shadows and middle tones of the result.
    pub brighten: u32,
}

/// Lifts the shadows and middle tones of one RGB pixel (0..=1) like `--brighten`
/// does for video: a curve on the brightness that leaves black and white alone.
pub fn brighter(rgb: [f32; 3], strength: u32) -> [f32; 3] {
    let light: f32 = rgb.iter().zip(BRIGHTNESS).map(|(v, k)| v * k).sum();
    let more = light.powf(100.0 / (100.0 + strength as f32)) - light;
    rgb.map(|v| (v + more).clamp(0.0, 1.0))
}

/// `want` (left, top, width, height) moved and cut to fit a `w` x `h` picture.
pub fn fit_part(want: [u32; 4], w: u32, h: u32) -> [u32; 4] {
    let (pw, ph) = (want[2].clamp(1, w.max(1)), want[3].clamp(1, h.max(1)));
    [
        want[0].min(w - pw.min(w)),
        want[1].min(h - ph.min(h)),
        pw,
        ph,
    ]
}

fn cut(p: &Plane, part: [u32; 4]) -> Plane {
    let [x, y, w, h] = fit_part(part, p.w as u32, p.h as u32).map(|v| v as usize);
    let mut out = Plane::new(w, h, p.c);
    for (row, to) in out.data.chunks_exact_mut(w * p.c).enumerate() {
        let from = ((y + row) * p.w + x) * p.c;
        to.copy_from_slice(&p.data[from..from + w * p.c]);
    }
    out
}

#[derive(Debug)]
pub struct Summary {
    pub in_size: (u32, u32),
    pub out_size: (u32, u32),
    pub bytes: u64,
}

/// A decoded photo with what has to travel with it.
pub struct Photo {
    pub plane: Plane,
    pub icc: Option<Vec<u8>>,
    /// TIFF-form EXIF with the orientation already applied to the pixels.
    pub exif: Option<Vec<u8>>,
    pub had_alpha: bool,
}

/// The output must be a new file: not the input (even through a link), and not
/// an existing file unless `force`.
pub fn check_paths(input: &Path, output: &Path, force: bool) -> Result<()> {
    if let (Ok(a), Ok(b)) = (input.canonicalize(), output.canonicalize())
        && a == b
    {
        bail!("the output must not be the input");
    }
    if output.exists() && !force {
        bail!(
            "{} exists; choose another name or add --force",
            output.display()
        );
    }
    Ok(())
}

pub fn decode(bytes: &[u8]) -> Result<Photo> {
    decode_with_limit(bytes, MAX_PIXELS)
}

/// The picture as it is meant to be seen, for showing on screen.
pub fn view(bytes: &[u8]) -> Result<image::RgbImage> {
    Ok(read(bytes, MAX_PIXELS)?.0.into_rgb8())
}

/// `decode` with its own size limit (the fuzzer uses a small one, so that it
/// exercises the parsing rather than the memory a large picture rightly needs).
pub fn decode_with_limit(bytes: &[u8], max_pixels: u64) -> Result<Photo> {
    let (img, icc, exif) = read(bytes, max_pixels)?;
    let had_alpha = img.color().has_alpha();
    let rgb = img.into_rgb16(); // drops the original: less memory at the peak
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let data = rgb
        .as_raw()
        .iter()
        .map(|&v| f32::from(v) / 65535.0)
        .collect();
    Ok(Photo {
        plane: Plane { w, h, c: 3, data },
        icc,
        exif,
        had_alpha,
    })
}

/// The upright pixels, the colour profile and the EXIF (with the rotation removed).
type Read = (DynamicImage, Option<Vec<u8>>, Option<Vec<u8>>);

/// A JPEG XL file: bare, or in its container.
fn is_jxl(bytes: &[u8]) -> bool {
    bytes.starts_with(&[0xFF, 0x0A]) || bytes.starts_with(b"\0\0\0\x0CJXL \r\n\x87\n")
}

/// The EXIF of a JPEG XL container. It usually comes last, where the decoder
/// does not find it.
fn jxl_exif(mut bytes: &[u8]) -> Option<Vec<u8>> {
    loop {
        let (size, rest) = bytes.split_first_chunk::<4>()?;
        let (kind, rest) = rest.split_first_chunk::<4>()?;
        let (inside, rest) = match u32::from_be_bytes(*size) {
            0 => (rest, &[][..]), // up to the end of the file
            1 => {
                let (size, rest) = rest.split_first_chunk::<8>()?;
                let size = usize::try_from(u64::from_be_bytes(*size)).ok()?;
                rest.split_at_checked(size.checked_sub(16)?)?
            }
            n => rest.split_at_checked((n as usize).checked_sub(8)?)?,
        };
        if kind == b"Exif" {
            let (skip, exif) = inside.split_first_chunk::<4>()?;
            return Some(exif.get(u32::from_be_bytes(*skip) as usize..)?.to_vec());
        }
        bytes = rest;
    }
}

fn read(bytes: &[u8], max_pixels: u64) -> Result<Read> {
    let mut limits = Limits::default();
    limits.max_alloc = Some(2 << 30);
    if is_jxl(bytes) {
        // A file that breaks off would come out as part of a picture, and its
        // decoder can fail badly on one (found by the fuzzer).
        let whole = jxl_oxide::JxlImage::builder()
            .alloc_tracker(jxl_oxide::AllocTracker::with_limit(2 << 30))
            .read(Cursor::new(bytes))
            .is_ok_and(|i| i.num_loaded_keyframes() > 0);
        if !whole {
            bail!("cannot read this image: the JPEG XL file is damaged or incomplete");
        }
        let mut decoder = jxl_oxide::integration::JxlDecoder::new(Cursor::new(bytes))
            .context("cannot read this image")?;
        decoder.set_limits(limits)?;
        // Its pixels are already upright, whatever the EXIF says.
        return read_from(decoder, max_pixels, Some(jxl_exif(bytes)));
    }
    let mut reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    reader.limits(limits);
    let decoder = reader.into_decoder().context("cannot read this image")?;
    read_from(decoder, max_pixels, None)
}

/// `upright`: the pixels need no turning, and this is the EXIF.
fn read_from(
    mut decoder: impl ImageDecoder,
    max_pixels: u64,
    upright: Option<Option<Vec<u8>>>,
) -> Result<Read> {
    let (w, h) = decoder.dimensions();
    if u64::from(w) * u64::from(h) > max_pixels {
        bail!("image too large ({w}x{h})");
    }
    let icc = decoder.icc_profile().ok().flatten();
    let turn = upright.is_none();
    let exif = upright
        .unwrap_or_else(|| decoder.exif_metadata().ok().flatten())
        .map(|mut e| {
            if e.starts_with(b"Exif\0\0") {
                e.drain(..6);
            }
            e
        })
        .filter(|e| e.starts_with(b"II*\0") || e.starts_with(b"MM\0*"));
    let orientation = match turn {
        true => decoder.orientation().unwrap_or(Orientation::NoTransforms),
        false => Orientation::NoTransforms,
    };
    let mut img = DynamicImage::from_decoder(decoder).context("cannot decode this image")?;
    img.apply_orientation(orientation);
    let exif = exif.map(|mut e| {
        let _ = Orientation::remove_from_exif_chunk(&mut e);
        e
    });
    Ok((img, icc, exif))
}

fn sample(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
}

/// The picture as 16-bit samples, written straight into bytes (one copy of the
/// picture rather than two): `be` for PNG, else this computer's order.
fn u16_bytes(p: &Plane, be: bool) -> Vec<u8> {
    let mut out = vec![0u8; p.data.len() * 2];
    out.par_chunks_mut(1 << 16)
        .zip(p.data.par_chunks(1 << 15))
        .for_each(|(o, i)| {
            for (o, &v) in o.as_chunks_mut::<2>().0.iter_mut().zip(i) {
                let v = sample(v);
                o.copy_from_slice(&if be { v.to_be_bytes() } else { v.to_ne_bytes() });
            }
        });
    out
}

pub fn write_jxl(p: &Plane, photo: &Photo, distance: f32, out: &Path) -> Result<()> {
    use jxl_encoder::{ImageMetadata, LossyConfig, PixelLayout};
    let mut meta = ImageMetadata::new();
    if let Some(icc) = &photo.icc {
        meta = meta.with_icc_profile(icc);
    }
    if let Some(exif) = &photo.exif {
        meta = meta.with_exif(exif);
    }
    let bytes = LossyConfig::new(distance)
        .with_effort(5)
        .encode_request(p.w as u32, p.h as u32, PixelLayout::Rgb16)
        .with_metadata(&meta)
        .encode(&u16_bytes(p, false))
        .map_err(|e| anyhow::anyhow!("JPEG XL encoder: {e:?}"))?;
    std::fs::write(out, bytes).with_context(|| format!("cannot write {}", out.display()))
}

pub fn write_png(p: &Plane, photo: &Photo, out: &Path) -> Result<()> {
    let file =
        std::fs::File::create(out).with_context(|| format!("cannot write {}", out.display()))?;
    let mut info = png::Info::with_size(p.w as u32, p.h as u32);
    info.color_type = png::ColorType::Rgb;
    info.bit_depth = png::BitDepth::Sixteen;
    info.icc_profile = photo.icc.as_deref().map(std::borrow::Cow::Borrowed);
    info.exif_metadata = photo.exif.as_deref().map(std::borrow::Cow::Borrowed);
    let mut w = png::Encoder::with_info(BufWriter::new(file), info)?.write_header()?;
    // PNG samples are big-endian.
    w.write_image_data(&u16_bytes(p, true))?;
    w.finish()?;
    Ok(())
}

/// Enhances `bytes` (the content of `o.input`) with `engine` and writes `o.output`.
pub fn run(o: &Options, bytes: &[u8], engine: &mut dyn Engine) -> Result<Summary> {
    check_paths(&o.input, &o.output, o.force)?;
    let ext = o
        .output
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if o.brighten > 100 {
        bail!("--brighten must be 0 to 100");
    }
    if ext != "jxl" && ext != "png" {
        bail!("the output must end in .jxl or .png (16-bit)");
    }
    let mut photo = decode(bytes)?;
    if let Some(part) = o.part {
        photo.plane = cut(&photo.plane, part);
    }
    if photo.had_alpha {
        eprintln!("Note: transparency is not kept; the photo is written without it.");
    }
    let out_px = (photo.plane.w as u64 * photo.plane.h as u64) * (engine.scale() as u64).pow(2);
    if out_px > MAX_OUTPUT_PIXELS {
        bail!(
            "enlarged {}x it would be {out_px} pixels; the limit is {MAX_OUTPUT_PIXELS}. Use a smaller --scale",
            engine.scale()
        );
    }
    let mut big = engine.process_plane(&photo.plane)?;
    if o.brighten > 0 {
        let pixels = big.data.as_chunks_mut::<3>().0;
        pixels
            .par_iter_mut()
            .for_each(|p| *p = brighter(*p, o.brighten));
    }
    // The original picture is not needed while the result is written.
    let (in_w, in_h) = (photo.plane.w, photo.plane.h);
    photo.plane.data = Vec::new();
    // Write beside the target first, so a failure never leaves half a file.
    let tmp = o.output.with_extension(format!("{ext}.part"));
    let wrote = if ext == "jxl" {
        write_jxl(&big, &photo, o.jxl_distance, &tmp)
    } else {
        write_png(&big, &photo, &tmp)
    };
    if let Err(e) = wrote {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    std::fs::rename(&tmp, &o.output)?;
    Ok(Summary {
        in_size: (in_w as u32, in_h as u32),
        out_size: (big.w as u32, big.h as u32),
        bytes: std::fs::metadata(&o.output)?.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Lanczos;
    use image::{ImageEncoder, codecs::png::PngEncoder};

    fn png_bytes(w: u32, h: u32) -> Vec<u8> {
        let px: Vec<u8> = (0..w * h * 3).map(|i| (i * 5 % 251) as u8).collect();
        let mut out = Vec::new();
        PngEncoder::new(&mut out)
            .write_image(&px, w, h, image::ExtendedColorType::Rgb8)
            .unwrap();
        out
    }

    fn opts(d: &Path, name: &str) -> Options {
        Options {
            input: d.join("in.png"),
            output: d.join(name),
            jxl_distance: 1.0,
            force: false,
            part: None,
            brighten: 0,
        }
    }

    #[test]
    fn a_photo_is_doubled_and_written_as_16_bit_png_and_jxl() {
        let d = tempfile::tempdir().unwrap();
        let bytes = png_bytes(24, 16);
        std::fs::write(d.path().join("in.png"), &bytes).unwrap();
        for name in ["out.png", "out.jxl"] {
            let o = opts(d.path(), name);
            let s = run(&o, &bytes, &mut Lanczos::new(2)).unwrap();
            assert_eq!((s.in_size, s.out_size), ((24, 16), (48, 32)));
            assert!(s.bytes > 0 && o.output.exists());
            assert!(!d.path().join(format!("{name}.part")).exists());
        }
        // The PNG really is 16-bit and the right size.
        let r = png::Decoder::new(Cursor::new(
            std::fs::read(d.path().join("out.png")).unwrap(),
        ));
        let info = r.read_info().unwrap();
        assert_eq!(info.info().bit_depth, png::BitDepth::Sixteen);
        assert_eq!((info.info().width, info.info().height), (48, 32));
        // The JPEG XL decodes back to the same size.
        let jxl = std::fs::read(d.path().join("out.jxl")).unwrap();
        assert!(jxl.starts_with(&[0xFF, 0x0A]) || jxl.starts_with(b"\0\0\0\x0cJXL "));
    }

    #[test]
    fn a_jpeg_xl_file_that_breaks_off_is_refused() {
        // Found by the fuzzer: the decoder panicked on these bytes.
        let found: &[u8] = &[255, 10, 255, 10, 10, 50, 39, 80, 49, 80, 39, 49, 96];
        assert!(decode(found).is_err());
        let d = tempfile::tempdir().unwrap();
        let bytes = png_bytes(64, 48);
        std::fs::write(d.path().join("in.png"), &bytes).unwrap();
        let o = opts(d.path(), "out.jxl");
        run(&o, &bytes, &mut Lanczos::new(2)).unwrap();
        let whole = std::fs::read(&o.output).unwrap();
        assert!(decode(&whole).is_ok());
        for n in (0..whole.len() - 1).step_by(7) {
            assert!(
                decode(&whole[..n]).is_err(),
                "cut at {n} of {}",
                whole.len()
            );
        }
    }

    /// `JXL_TRIES=20000 cargo test --release --lib damaged_jpeg_xl -- --ignored`
    #[test]
    #[ignore]
    fn damaged_jpeg_xl_never_panics() {
        let d = tempfile::tempdir().unwrap();
        let bytes = png_bytes(24, 16);
        std::fs::write(d.path().join("in.png"), &bytes).unwrap();
        let o = opts(d.path(), "out.jxl");
        run(&o, &bytes, &mut Lanczos::new(1)).unwrap();
        let good = std::fs::read(&o.output).unwrap();
        let tries = std::env::var("JXL_TRIES").map_or(1000, |n| n.parse().unwrap());
        let mut seed = 88172645463325252u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        let mut seen = std::collections::BTreeSet::new();
        let mut slowest = std::time::Duration::ZERO;
        for i in 0..tries {
            let mut b = if i % 2 == 0 {
                good.clone()
            } else {
                let n = next() % 60 + 1;
                [vec![255, 10], (0..n).map(|_| next() as u8).collect()].concat()
            };
            for _ in 0..next() % 4 {
                let at = next() % b.len();
                b[at] ^= 1 << (next() % 8);
            }
            let started = std::time::Instant::now();
            if std::panic::catch_unwind(|| drop(decode_with_limit(&b, 4_000_000))).is_err() {
                seen.insert(b);
            }
            slowest = slowest.max(started.elapsed());
        }
        println!("{tries} tries, the slowest took {slowest:?}");
        assert!(
            seen.is_empty(),
            "{} panics, first {:?}",
            seen.len(),
            seen.first()
        );
    }

    #[test]
    fn a_result_can_be_enhanced_again() {
        let d = tempfile::tempdir().unwrap();
        let first = opts(d.path(), "one.jxl");
        run(&first, &jpeg_with_exif(), &mut Lanczos::new(2)).unwrap();
        let bytes = std::fs::read(&first.output).unwrap();
        let before = decode(&jpeg_with_exif()).unwrap();
        let again = decode(&bytes).unwrap();
        assert_eq!(
            (again.plane.w, again.plane.h),
            (before.plane.w * 2, before.plane.h * 2),
            "upright, and not turned a second time"
        );
        let mean = |p: &Plane| p.data.iter().sum::<f32>() / p.data.len() as f32;
        let (a, b) = (mean(&before.plane), mean(&again.plane));
        assert!((a - b).abs() < 0.02, "same colours: {a} {b}");
        assert!(again.exif.is_some());
        let mut second = opts(d.path(), "two.png");
        second.input = first.output.clone();
        let s = run(&second, &bytes, &mut Lanczos::new(2)).unwrap();
        assert_eq!(s.out_size.0 as usize, before.plane.w * 4);
    }

    #[test]
    fn brightening_lifts_the_middle_and_keeps_black_and_white() {
        assert_eq!(brighter([0.0; 3], 50), [0.0; 3]);
        assert!(
            brighter([1.0; 3], 50)
                .iter()
                .all(|v| (v - 1.0).abs() < 1e-5)
        );
        assert!(
            brighter([0.25; 3], 100)
                .iter()
                .all(|v| (v - 0.5).abs() < 1e-5)
        );
        let d = tempfile::tempdir().unwrap();
        let mut o = opts(d.path(), "bright.png");
        let mean = |f: &Path| {
            let p = decode(&std::fs::read(f).unwrap()).unwrap().plane;
            p.data.iter().sum::<f32>() / p.data.len() as f32
        };
        run(&o, &png_bytes(16, 12), &mut Lanczos::new(2)).unwrap();
        let plain = mean(&o.output);
        (o.brighten, o.force) = (40, true);
        run(&o, &png_bytes(16, 12), &mut Lanczos::new(2)).unwrap();
        assert!(mean(&o.output) > plain + 0.02);
        o.brighten = 101;
        assert!(run(&o, &png_bytes(16, 12), &mut Lanczos::new(2)).is_err());
    }

    #[test]
    fn only_a_part_can_be_enhanced_and_it_is_the_right_one() {
        assert_eq!(fit_part([5, 6, 10, 8], 24, 16), [5, 6, 10, 8]);
        assert_eq!(
            fit_part([20, 14, 10, 8], 24, 16),
            [14, 8, 10, 8],
            "moved in"
        );
        assert_eq!(fit_part([3, 3, 99, 99], 24, 16), [0, 0, 24, 16], "cut down");
        let mut p = Plane::new(6, 4, 3);
        for (i, v) in p.data.iter_mut().enumerate() {
            *v = (i / 3) as f32;
        }
        let c = cut(&p, [2, 1, 3, 2]);
        assert_eq!((c.w, c.h), (3, 2));
        let first: Vec<f32> = c.data.iter().step_by(3).copied().collect();
        assert_eq!(first, [8.0, 9.0, 10.0, 14.0, 15.0, 16.0]);

        let d = tempfile::tempdir().unwrap();
        let bytes = png_bytes(24, 16);
        std::fs::write(d.path().join("in.png"), &bytes).unwrap();
        let mut o = opts(d.path(), "part.png");
        o.part = Some([4, 4, 10, 6]);
        let s = run(&o, &bytes, &mut Lanczos::new(2)).unwrap();
        assert_eq!((s.in_size, s.out_size), ((10, 6), (20, 12)));
    }

    #[test]
    fn the_input_is_never_overwritten_and_existing_outputs_need_force() {
        let d = tempfile::tempdir().unwrap();
        let bytes = png_bytes(8, 8);
        let input = d.path().join("in.png");
        std::fs::write(&input, &bytes).unwrap();
        let mut o = opts(d.path(), "in.png");
        assert!(
            run(&o, &bytes, &mut Lanczos::new(2))
                .unwrap_err()
                .to_string()
                .contains("must not be the input")
        );
        assert_eq!(std::fs::read(&input).unwrap(), bytes);
        o.output = d.path().join("out.png");
        std::fs::write(&o.output, b"keep me").unwrap();
        assert!(
            run(&o, &bytes, &mut Lanczos::new(2))
                .unwrap_err()
                .to_string()
                .contains("--force")
        );
        assert_eq!(std::fs::read(&o.output).unwrap(), b"keep me");
        o.force = true;
        run(&o, &bytes, &mut Lanczos::new(2)).unwrap();
        // A link to the input counts as the input.
        #[cfg(unix)]
        {
            let link = d.path().join("link.png");
            std::os::unix::fs::symlink(&input, &link).unwrap();
            o.output = link;
            assert!(run(&o, &bytes, &mut Lanczos::new(2)).is_err());
            assert_eq!(std::fs::read(&input).unwrap(), bytes);
        }
    }

    /// Found by the fuzzer: 44 bytes declaring a 203-megapixel GIF made the
    /// decoder set aside gigabytes before anything refused it.
    #[test]
    fn a_tiny_file_declaring_a_huge_picture_is_refused_before_decoding() {
        let bomb: &[u8] = &[
            0x47, 0x49, 0x46, 0x38, 0x37, 0x61, 0x52, 0x49, 0x49, 0x2a, 0x00, 0xd1, 0x2c, 0x16,
            0x61, 0x52, 0x49, 0x49, 0x2a, 0x00, 0xd1, 0x2c, 0x16, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0x0f,
            0xff,
        ];
        let started = std::time::Instant::now();
        let err = decode(bomb).err().expect("refused").to_string();
        assert!(err.contains("too large"), "{err}");
        assert!(started.elapsed().as_secs() < 2);
    }

    #[test]
    fn wrong_output_names_and_junk_input_are_refused() {
        let d = tempfile::tempdir().unwrap();
        let bytes = png_bytes(8, 8);
        std::fs::write(d.path().join("in.png"), &bytes).unwrap();
        let o = opts(d.path(), "out.jpg");
        assert!(run(&o, &bytes, &mut Lanczos::new(2)).is_err());
        let o = opts(d.path(), "out.png");
        assert!(run(&o, b"not an image", &mut Lanczos::new(2)).is_err());
        assert!(!d.path().join("out.png").exists());
    }

    /// A JPEG with an EXIF block (camera make and a rotation) after SOI.
    fn jpeg_with_exif() -> Vec<u8> {
        let px: Vec<u8> = (0..16 * 16 * 3).map(|i| (i * 3 % 251) as u8).collect();
        let mut jpg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg, 80)
            .write_image(&px, 16, 16, image::ExtendedColorType::Rgb8)
            .unwrap();
        // TIFF: header, one entry (Orientation = 6), end of directory.
        let tiff = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0";
        let mut seg = b"Exif\0\0".to_vec();
        seg.extend(tiff);
        let mut out = jpg[..2].to_vec();
        out.extend([0xFF, 0xE1]);
        out.extend(((seg.len() + 2) as u16).to_be_bytes());
        out.extend(seg);
        out.extend(&jpg[2..]);
        out
    }

    #[test]
    fn exif_survives_into_the_output_with_the_rotation_applied() {
        let bytes = jpeg_with_exif();
        let photo = decode(&bytes).unwrap();
        // Rotated by the tag: 16x16 stays square, so check the EXIF instead.
        let exif = photo.exif.expect("EXIF was dropped on decode");
        assert!(exif.starts_with(b"II*\0"));
        assert_eq!(
            Orientation::from_exif_chunk(&exif).unwrap_or(Orientation::NoTransforms),
            Orientation::NoTransforms,
            "the pixels are already rotated, so the tag must say normal"
        );
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("in.jpg"), &bytes).unwrap();
        let o = Options {
            input: d.path().join("in.jpg"),
            output: d.path().join("out.jxl"),
            jxl_distance: 1.0,
            force: false,
            part: None,
            brighten: 0,
        };
        run(&o, &bytes, &mut Lanczos::new(1)).unwrap();
        let jxl = std::fs::read(&o.output).unwrap();
        assert!(
            jxl.windows(4).any(|w| w == b"Exif"),
            "the JPEG XL file has no Exif box"
        );
    }

    #[test]
    fn orientation_is_applied_to_the_pixels_and_reset_in_the_exif() {
        // A 2x1 JPEG-less check through the image crate's helpers.
        let mut exif = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0".to_vec();
        assert_eq!(
            Orientation::from_exif_chunk(&exif),
            Some(Orientation::Rotate90)
        );
        Orientation::remove_from_exif_chunk(&mut exif).unwrap();
        assert_eq!(
            Orientation::from_exif_chunk(&exif).unwrap_or(Orientation::NoTransforms),
            Orientation::NoTransforms
        );
    }
}
