//! Two adjustments to an AI model's result, before it leaves the AI step:
//!
//! - **strength**: below 100, a plain (Lanczos) enlargement of the input is mixed
//!   in, so the result stays closer to the original.
//! - **sharpen**: differences in brightness from the neighbourhood are raised.
//!   No pixel goes beyond the darkest and brightest of its neighbours, so edges
//!   get steeper without gaining bright outlines.
//!
//! The graphics card does both, as extra steps in the model (see `shrink`).
//! Where that is not possible, `Finished` does the same on the processor.

use anyhow::Result;
use fast_image_resize::Resizer;
use rayon::prelude::*;

use crate::engine::{Engine, resize_plane};
use crate::infer::{plane_from_rgb8, rgb8_from_plane};
use crate::tiler::Plane;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Finish {
    /// 0 (only a plain enlargement) to 100 (only the model).
    pub strength: u32,
    /// 0 (off) to 100.
    pub sharpen: u32,
}

impl Default for Finish {
    fn default() -> Finish {
        Finish {
            strength: 100,
            sharpen: 0,
        }
    }
}

/// Reach of the sharpening filter in pixels.
pub const REACH: usize = 2;
/// Width of the sharpening filter.
pub const WIDTH: usize = 2 * REACH + 1;
/// How much each colour counts for brightness (BT.709).
pub const BRIGHTNESS: [f32; 3] = [0.2126, 0.7152, 0.0722];

impl Finish {
    pub fn is_nothing(self) -> bool {
        self == Finish::default()
    }

    /// The share of the model in the result, 0..=1.
    pub fn share(self) -> f32 {
        self.strength.min(100) as f32 / 100.0
    }

    /// How strongly differences are raised.
    pub fn amount(self) -> f32 {
        self.sharpen.min(100) as f32 / 50.0
    }

    /// Adjusts `out`, which a model made from `src`.
    pub fn apply(self, resizer: &mut Resizer, src: &Plane, mut out: Plane) -> Result<Plane> {
        out.data.par_iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
        let share = self.share();
        if share < 1.0 {
            let plain = resize_plane(resizer, src, out.w, out.h)?;
            out.data
                .par_iter_mut()
                .zip(plain.data.par_iter())
                .for_each(|(v, p)| *v = *v * share + p * (1.0 - share));
        }
        if self.sharpen > 0 {
            out = sharpen(&out, self.amount());
        }
        Ok(out)
    }

    /// For the log, and to tell unfinished runs with other settings apart.
    pub fn describe(self) -> String {
        format!("AI strength {}, sharpen {}", self.strength, self.sharpen)
    }
}

/// The blur that "the neighbourhood" means: a small bell shape, `WIDTH` wide.
pub fn blur() -> [f32; WIDTH] {
    let raw: [f32; WIDTH] = std::array::from_fn(|i| {
        let x = i as f32 - REACH as f32;
        (-x * x / 2.0).exp()
    });
    let sum: f32 = raw.iter().sum();
    raw.map(|v| v / sum)
}

/// `src` sharpened by `amount`.
fn sharpen(src: &Plane, amount: f32) -> Plane {
    let (w, h) = (src.w, src.h);
    let light: Vec<f32> = src
        .data
        .as_chunks::<3>()
        .0
        .par_iter()
        .map(|p| p.iter().zip(BRIGHTNESS).map(|(v, k)| v * k).sum())
        .collect();
    // An edge pixel stands in for what is beyond the edge.
    let near = |i: usize, by: usize, n: usize| (i + by).saturating_sub(REACH).min(n - 1);
    let bell = blur();
    let mut across = vec![0.0f32; w * h];
    across
        .par_chunks_mut(w)
        .zip(light.par_chunks(w))
        .for_each(|(out, row)| {
            for (x, o) in out.iter_mut().enumerate() {
                *o = (0..WIDTH).map(|k| bell[k] * row[near(x, k, w)]).sum();
            }
        });
    let mut out = Plane::new(w, h, 3);
    out.data
        .par_chunks_mut(w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let rows = y.saturating_sub(1)..=(y + 1).min(h - 1);
            for x in 0..w {
                let soft: f32 = (0..WIDTH)
                    .map(|k| bell[k] * across[near(y, k, h) * w + x])
                    .sum();
                let more = amount * (light[y * w + x] - soft);
                for c in 0..3 {
                    let (mut low, mut high) = (f32::MAX, f32::MIN);
                    for yy in rows.clone() {
                        for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                            let v = src.data[(yy * w + xx) * 3 + c];
                            low = low.min(v);
                            high = high.max(v);
                        }
                    }
                    let v = src.data[(y * w + x) * 3 + c] + more;
                    row[x * 3 + c] = v.clamp(low, high);
                }
            }
        });
    out
}

/// An engine with the adjustments applied to its result.
pub struct Finished {
    inner: Box<dyn Engine>,
    finish: Finish,
    resizer: Resizer,
}

impl Finished {
    pub fn wrap(inner: Box<dyn Engine>, finish: Finish) -> Box<dyn Engine> {
        if finish.is_nothing() {
            return inner;
        }
        Box::new(Finished {
            inner,
            finish,
            resizer: Resizer::new(),
        })
    }
}

impl Engine for Finished {
    fn scale(&self) -> usize {
        self.inner.scale()
    }

    fn process(&mut self, rgb: &[u8], w: usize, h: usize) -> Result<Vec<u8>> {
        let out = self.process_plane(&plane_from_rgb8(rgb, w, h))?;
        Ok(rgb8_from_plane(&out))
    }

    fn describe(&self) -> String {
        format!("{}, {}", self.inner.describe(), self.finish.describe())
    }

    fn process_plane(&mut self, src: &Plane) -> Result<Plane> {
        let out = self.inner.process_plane(src)?;
        self.finish.apply(&mut self.resizer, src, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Lanczos;

    /// An "AI" that paints everything white.
    struct White;
    impl Engine for White {
        fn scale(&self) -> usize {
            2
        }
        fn process(&mut self, _: &[u8], w: usize, h: usize) -> Result<Vec<u8>> {
            Ok(vec![255; w * h * 12])
        }
        fn describe(&self) -> String {
            "white".into()
        }
    }

    #[test]
    fn strength_mixes_in_the_plain_enlargement() {
        let black = vec![0u8; 8 * 8 * 3];
        for (strength, want) in [(0, 0), (40, 102), (100, 255)] {
            let f = Finish {
                strength,
                sharpen: 0,
            };
            let out = Finished::wrap(Box::new(White), f)
                .process(&black, 8, 8)
                .unwrap();
            assert_eq!(out.len(), 16 * 16 * 3);
            assert!(out.iter().all(|&v| v == want), "{strength}: {}", out[0]);
        }
    }

    #[test]
    fn sharpening_steepens_an_edge_without_outlines() {
        // A soft edge from 0.3 to 0.7.
        let mut p = Plane::new(16, 8, 3);
        for (i, v) in p.data.iter_mut().enumerate() {
            let x = (i / 3 % 16) as f32;
            *v = 0.3 + 0.4 * ((x - 5.0) / 5.0).clamp(0.0, 1.0);
        }
        let out = sharpen(&p, 2.0);
        let at = |q: &Plane, x: usize| q.data[(4 * 16 + x) * 3];
        assert!(at(&out, 6) < at(&p, 6) && at(&out, 9) > at(&p, 9));
        assert!(out.data.iter().all(|v| (0.2999..=0.7001).contains(v)));
        let flat = Plane {
            data: vec![0.5; 16 * 8 * 3],
            ..p
        };
        assert!(
            sharpen(&flat, 2.0)
                .data
                .iter()
                .all(|v| (v - 0.5).abs() < 1e-5)
        );
    }

    #[test]
    fn nothing_to_do_leaves_the_engine_as_it_is() {
        let e = Finished::wrap(Box::new(Lanczos::new(2)), Finish::default());
        assert_eq!(e.describe(), Lanczos::new(2).describe());
        assert!((blur().iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
}
