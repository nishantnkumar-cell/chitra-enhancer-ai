//! Smoothing over time, after enlarging.
//!
//! A model that looks at one frame at a time draws fine detail slightly
//! differently in each, which shows as shimmer. Here every small block of a frame
//! is averaged with the same block in up to two frames before and two after,
//! followed along its movement. The movement is looked for in the pictures from
//! *before* enlarging, so the shimmer cannot mislead it, and a block that cannot
//! be found again (something new, a cut, a blur) is left as it is.

use std::collections::VecDeque;

use rayon::prelude::*;

/// Frames used on each side.
pub const REACH: usize = 2;
/// Side of a block, and the distance between blocks, in pixels before enlarging.
/// Blocks overlap by half and fade into each other.
const BLOCK: usize = 8;
const STEP: usize = BLOCK / 2;
/// Smaller pictures than this are passed on unchanged.
const MIN_SIDE: usize = 32;

#[derive(Clone)]
struct Gray {
    w: usize,
    h: usize,
    px: Vec<u8>,
}

impl Gray {
    fn from_rgb(rgb: &[u8], w: usize, h: usize) -> Gray {
        let px = rgb
            .par_chunks_exact(3)
            .with_min_len(1 << 14)
            .map(|p| ((77 * p[0] as u32 + 150 * p[1] as u32 + 29 * p[2] as u32 + 128) >> 8) as u8)
            .collect();
        Gray { w, h, px }
    }

    fn halved(&self) -> Gray {
        let (w, h) = (self.w / 2, self.h / 2);
        let mut px = vec![0u8; w * h];
        for (y, row) in px.chunks_exact_mut(w).enumerate() {
            let a = &self.px[2 * y * self.w..][..2 * w];
            let b = &self.px[(2 * y + 1) * self.w..][..2 * w];
            for ((o, a), b) in row
                .iter_mut()
                .zip(a.as_chunks::<2>().0)
                .zip(b.as_chunks::<2>().0)
            {
                *o = ((a[0] as u16 + a[1] as u16 + b[0] as u16 + b[1] as u16 + 2) / 4) as u8;
            }
        }
        Gray { w, h, px }
    }

    /// Twice the size with the in-between values filled in, for half-pixel steps.
    fn doubled(&self) -> Gray {
        let (w, h) = (self.w * 2, self.h * 2);
        let mut px = vec![0u8; w * h];
        px.par_chunks_exact_mut(2 * w)
            .enumerate()
            .for_each(|(y, rows)| {
                let a = &self.px[y * self.w..][..self.w];
                let b = &self.px[(y + 1).min(self.h - 1) * self.w..][..self.w];
                let (even, odd) = rows.split_at_mut(w);
                for x in 0..self.w {
                    let r = (x + 1).min(self.w - 1);
                    let (a0, a1, b0, b1) = (a[x] as u16, a[r] as u16, b[x] as u16, b[r] as u16);
                    even[2 * x] = a[x];
                    even[2 * x + 1] = (a0 + a1).div_ceil(2) as u8;
                    odd[2 * x] = (a0 + b0).div_ceil(2) as u8;
                    odd[2 * x + 1] = ((a0 + a1 + b0 + b1 + 2) / 4) as u8;
                }
            });
        Gray { w, h, px }
    }
}

/// Sum of differences between two `N` x `N` blocks, looking at every `SKIP`th row.
fn sad<const N: usize, const SKIP: usize>(
    a: &Gray,
    (ax, ay): (usize, usize),
    b: &Gray,
    (bx, by): (usize, usize),
) -> u32 {
    let mut sum = 0;
    for y in (0..N).step_by(SKIP) {
        let p: &[u8; N] = a.px[(ay + y) * a.w + ax..][..N].try_into().unwrap();
        let q: &[u8; N] = b.px[(by + y) * b.w + bx..][..N].try_into().unwrap();
        sum += p
            .iter()
            .zip(q)
            .map(|(p, q)| p.abs_diff(*q) as u32)
            .sum::<u32>();
    }
    sum
}

/// How many blocks fit along a side (the last may be pushed back inside).
fn blocks(side: usize) -> usize {
    side.div_ceil(STEP).saturating_sub(1).max(1)
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Move {
    x: i32,
    y: i32,
    /// Mean difference per pixel where the block was found.
    off: f32,
}

/// Looks for the best place for one block near the given guesses.
fn search<const N: usize, const SKIP: usize>(
    now: &Gray,
    then: &Gray,
    at: (usize, usize),
    guesses: &[(i32, i32)],
    rounds: usize,
) -> Move {
    let reach = |v: (i32, i32)| {
        let x = (at.0 as i32 + v.0).clamp(0, (now.w - N) as i32);
        let y = (at.1 as i32 + v.1).clamp(0, (now.h - N) as i32);
        (x - at.0 as i32, y - at.1 as i32)
    };
    let first = reach(guesses[0]);
    let look = |v: (i32, i32)| {
        let place = ((at.0 as i32 + v.0) as usize, (at.1 as i32 + v.1) as usize);
        let s = sad::<N, SKIP>(now, at, then, place);
        // A far-off match must be clearly better, or flat areas wander.
        (s + 2 * (v.0.abs_diff(first.0) + v.1.abs_diff(first.1)), s)
    };
    let mut best = (look(first), first);
    for g in &guesses[1..] {
        let v = reach(*g);
        if v != best.1 {
            let c = look(v);
            if c.0 < best.0.0 {
                best = (c, v);
            }
        }
    }
    for _ in 0..rounds {
        let centre = best.1;
        for (dx, dy) in [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (1, -1),
            (-1, 1),
            (1, 1),
        ] {
            let v = reach((centre.0 + dx, centre.1 + dy));
            if v == centre {
                continue;
            }
            let c = look(v);
            if c.0 < best.0.0 {
                best = (c, v);
            }
        }
        if best.1 == centre {
            break;
        }
    }
    Move {
        x: best.1.0,
        y: best.1.1,
        off: best.0.1 as f32 / (N * N / SKIP) as f32,
    }
}

/// One frame: the enlarged picture, and the one it was made from at several sizes.
struct Frame {
    big: Vec<u8>,
    /// Double, full, half and quarter size.
    sizes: [Gray; 4],
}

/// Where each block of `now` is in `then`, in half pixels.
fn movement(now: &Frame, then: &Frame) -> Vec<Move> {
    let mut coarse: Option<(Vec<Move>, usize, usize)> = None;
    for level in [3, 2, 1] {
        let (a, b) = (&now.sizes[level], &then.sizes[level]);
        let (bw, bh) = (blocks(a.w), blocks(a.h));
        let mut field = vec![Move::default(); bw * bh];
        field
            .par_chunks_exact_mut(bw)
            .enumerate()
            .for_each(|(j, row)| {
                let mut left = (0, 0);
                for (i, m) in row.iter_mut().enumerate() {
                    let at = ((i * STEP).min(a.w - BLOCK), (j * STEP).min(a.h - BLOCK));
                    *m = match &coarse {
                        None => search::<BLOCK, 1>(a, b, at, &[(0, 0), left], 12),
                        Some((c, cw, ch)) => {
                            let from = c[(j / 2).min(ch - 1) * cw + (i / 2).min(cw - 1)];
                            let guess = (from.x * 2, from.y * 2);
                            search::<BLOCK, 1>(a, b, at, &[guess, (0, 0), left], 3)
                        }
                    };
                    left = (m.x, m.y);
                }
            });
        coarse = Some((field, bw, bh));
    }
    let (mut field, bw, _) = coarse.unwrap_or_default();
    let (a, b) = (&now.sizes[0], &then.sizes[0]);
    field
        .par_chunks_exact_mut(bw)
        .enumerate()
        .for_each(|(j, row)| {
            for (i, m) in row.iter_mut().enumerate() {
                let at = (
                    (2 * i * STEP).min(a.w - 2 * BLOCK),
                    (2 * j * STEP).min(a.h - 2 * BLOCK),
                );
                *m = search::<{ 2 * BLOCK }, 2>(a, b, at, &[(2 * m.x, 2 * m.y)], 1);
            }
        });
    field
}

/// Smooths a stream of frames; they come out `REACH` frames later.
pub struct Smoother {
    w: usize,
    h: usize,
    scale: usize,
    /// Mean difference per pixel at which another frame stops counting.
    limit: f32,
    frames: VecDeque<Frame>,
    /// Which of `frames` comes out next.
    next: usize,
}

impl Smoother {
    /// For frames of `w` x `h` enlarged `scale` times; `strength` is 1 to 100.
    pub fn new(w: usize, h: usize, scale: usize, strength: u32) -> Smoother {
        Smoother {
            w,
            h,
            scale,
            limit: strength as f32 / 8.0,
            frames: VecDeque::new(),
            next: 0,
        }
    }

    /// Adds a frame (before and after enlarging, RGB).
    pub fn push(&mut self, small: &[u8], big: Vec<u8>) {
        let full = Gray::from_rgb(small, self.w, self.h);
        let (half, double) = (full.halved(), full.doubled());
        let quarter = half.halved();
        self.frames.push_back(Frame {
            big,
            sizes: [double, full, half, quarter],
        });
    }

    /// The next finished frame, if the frames it needs are here. `last`: no more
    /// frames are coming.
    pub fn pull(&mut self, last: bool) -> Option<Vec<u8>> {
        let ahead = self.frames.len().checked_sub(self.next + 1)?;
        if ahead < REACH && !last {
            return None;
        }
        let out = if self.w < MIN_SIDE || self.h < MIN_SIDE {
            self.frames[self.next].big.clone()
        } else {
            self.blend()
        };
        self.next += 1;
        if self.next > REACH {
            self.frames.pop_front();
            self.next -= 1;
        }
        Some(out)
    }

    fn blend(&self) -> Vec<u8> {
        let now = &self.frames[self.next];
        let first = self.next.saturating_sub(REACH);
        let others: Vec<&Frame> = (first..=self.next + REACH)
            .filter(|&i| i != self.next)
            .filter_map(|i| self.frames.get(i))
            .collect();
        let moves: Vec<Vec<Move>> = others.par_iter().map(|o| movement(now, o)).collect();
        let (bw, bh) = (blocks(self.w), blocks(self.h));

        // Shares out of 256 for each block: this frame first, then the others.
        let shares: Vec<[u16; 1 + 2 * REACH]> = (0..bw * bh)
            .map(|b| {
                let mut part = [0f32; 1 + 2 * REACH];
                part[0] = 1.0;
                for (p, m) in part[1..].iter_mut().zip(&moves) {
                    let r = (m[b].off / self.limit).powi(2);
                    *p = ((1.0 - r) / (1.0 + r)).max(0.0);
                }
                let sum: f32 = part.iter().sum();
                let mut out = part.map(|p| (256.0 * p / sum) as u16);
                out[0] = 256 - out[1..].iter().sum::<u16>();
                out
            })
            .collect();

        let s = self.scale;
        let cell = STEP * s;
        let row_len = self.w * s * 3;
        // How much the block that starts at a cell counts across it; the block
        // before it has the rest.
        let rise: Vec<u32> = (0..cell).map(|i| 2 * i as u32 + 1).collect();
        let full = 2 * cell as u32;
        let to_byte = 1.0 / (256.0 * (full * full) as f32);
        let mut out = vec![0u8; now.big.len()];
        out.par_chunks_mut(cell * row_len)
            .enumerate()
            .for_each(|(cy, band)| {
                let mut sum = vec![0u32; row_len];
                let mut mix = vec![0u16; cell * 3];
                for (y, line) in band.chunks_exact_mut(row_len).enumerate() {
                    sum.fill(0);
                    let at_y = cy * cell + y;
                    let source = &now.big[at_y * row_len..][..row_len];
                    for (cx, sums) in sum.chunks_mut(cell * 3).enumerate() {
                        let x0 = cx * cell * 3;
                        let n = sums.len();
                        let mix = &mut mix[..n];
                        for (j, wy) in [
                            (cy.saturating_sub(1), full - rise[y]),
                            (cy.min(bh - 1), rise[y]),
                        ] {
                            for (i, left) in [(cx.saturating_sub(1), true), (cx.min(bw - 1), false)]
                            {
                                let b = j * bw + i;
                                let share = &shares[b];
                                for (m, p) in mix.iter_mut().zip(&source[x0..][..n]) {
                                    *m = *p as u16 * share[0];
                                }
                                for (k, other) in others.iter().enumerate() {
                                    let part = share[k + 1];
                                    if part == 0 {
                                        continue;
                                    }
                                    let m = moves[k][b];
                                    // Half pixels to pixels of the enlarged picture.
                                    let dx = m.x * s as i32 / 2 * 3;
                                    let dy = m.y * s as i32 / 2;
                                    let from = (at_y as i32 + dy) as usize * row_len
                                        + (x0 as i32 + dx) as usize;
                                    for (m, p) in mix.iter_mut().zip(&other.big[from..][..n]) {
                                        *m += *p as u16 * part;
                                    }
                                }
                                for ((s, m), r) in sums
                                    .as_chunks_mut::<3>()
                                    .0
                                    .iter_mut()
                                    .zip(mix.as_chunks::<3>().0)
                                    .zip(&rise)
                                {
                                    let w = wy * if left { full - r } else { *r };
                                    s[0] += m[0] as u32 * w;
                                    s[1] += m[1] as u32 * w;
                                    s[2] += m[2] as u32 * w;
                                }
                            }
                        }
                    }
                    for (o, s) in line.iter_mut().zip(&sum) {
                        *o = (*s as f32 * to_byte + 0.5) as u8;
                    }
                }
            });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 90;
    const H: usize = 70;

    /// A soft random pattern, moved by (dx, dy) pixels of the small picture and
    /// drawn `s` times larger, with some noise.
    fn picture(s: usize, dx: f32, dy: f32, noise: i32, seed: u32) -> Vec<u8> {
        let mut r = seed.wrapping_mul(747_796_405).wrapping_add(1);
        let mut out = Vec::with_capacity(W * H * s * s * 3);
        for y in 0..H * s {
            for x in 0..W * s {
                let u = (x as f32 + 0.5) / s as f32 - dx;
                let v = (y as f32 + 0.5) / s as f32 - dy;
                let t = (u * 0.31).sin() * (v * 0.27).cos() + (u * 0.11 + v * 0.17).sin();
                for c in 0..3 {
                    r = r.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let n = if noise == 0 {
                        0
                    } else {
                        (r >> 16) as i32 % (2 * noise + 1) - noise
                    };
                    out.push((128.0 + t * (40.0 + 5.0 * c as f32)) as u8 as i32 + n);
                }
            }
        }
        out.into_iter().map(|v| v.clamp(0, 255) as u8).collect()
    }

    fn run(strength: u32, s: usize, frames: Vec<(Vec<u8>, Vec<u8>)>) -> Vec<Vec<u8>> {
        let mut m = Smoother::new(W, H, s, strength);
        let mut out = vec![];
        for (small, big) in frames {
            m.push(&small, big);
            while let Some(f) = m.pull(false) {
                out.push(f);
            }
        }
        while let Some(f) = m.pull(true) {
            out.push(f);
        }
        out
    }

    fn error(a: &[u8], b: &[u8]) -> f64 {
        let sum: f64 = a
            .iter()
            .zip(b)
            .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
            .sum();
        (sum / a.len() as f64).sqrt()
    }

    #[test]
    fn a_still_clean_picture_is_not_changed() {
        for s in [1, 2, 3, 4] {
            let f = (picture(1, 0.0, 0.0, 0, 0), picture(s, 0.0, 0.0, 0, 0));
            let out = run(100, s, vec![f.clone(); 6]);
            assert_eq!(out.len(), 6);
            assert!(out.iter().all(|o| *o == f.1), "scale {s}");
        }
    }

    #[test]
    fn shimmer_is_averaged_away_also_on_a_moving_picture() {
        for s in [1, 2, 4] {
            let at = |n: usize| (n as f32 * 3.0, n as f32 * -2.0);
            let frames = (0..7)
                .map(|n| {
                    let (x, y) = at(n);
                    let small = picture(1, x, y, 0, 0);
                    (small, picture(s, x, y, 12, n as u32 + 1))
                })
                .collect::<Vec<_>>();
            let out = run(50, s, frames.clone());
            let clean = picture(s, at(3).0, at(3).1, 0, 0);
            let (before, after) = (error(&frames[3].1, &clean), error(&out[3], &clean));
            assert!(after < before * 0.6, "scale {s}: {before} to {after}");
        }
    }

    #[test]
    fn movement_is_found() {
        let frame = |dx, dy| {
            let mut m = Smoother::new(W, H, 1, 50);
            let p = picture(1, dx, dy, 0, 0);
            m.push(&p, p.clone());
            m.frames.pop_front().unwrap()
        };
        let field = movement(&frame(0.0, 0.0), &frame(5.0, -3.5));
        let right = field
            .iter()
            .filter(|m| (m.x - 10).abs() < 2 && (m.y + 7).abs() < 2);
        assert!(right.count() * 10 > field.len() * 7);
    }

    #[test]
    fn a_cut_is_left_alone() {
        let (dark, light) = (vec![30u8; W * H * 3], vec![200u8; W * H * 3]);
        let mut frames = vec![(dark.clone(), dark.clone()); 3];
        frames.extend(vec![(light.clone(), light.clone()); 3]);
        let out = run(100, 1, frames);
        assert!(out[..3].iter().all(|f| *f == dark));
        assert!(out[3..].iter().all(|f| *f == light));
    }

    #[test]
    fn every_frame_comes_out_even_of_short_or_tiny_clips() {
        for n in 0..6 {
            let f = picture(1, 0.0, 0.0, 0, 0);
            assert_eq!(run(50, 1, vec![(f.clone(), f); n]).len(), n);
        }
        let mut m = Smoother::new(16, 16, 2, 50);
        m.push(&[9; 16 * 16 * 3], vec![7; 32 * 32 * 3]);
        assert_eq!(m.pull(true), Some(vec![7; 32 * 32 * 3]));
        assert_eq!(m.pull(true), None);
    }

    /// `cargo test --release --lib smooth_speed -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement"]
    fn smooth_speed() {
        let (w, h) = (720, 576);
        let noisy = |len: usize, k: u32| -> Vec<u8> {
            (0..len as u32)
                .map(|i| 100 + ((i / 3 % 97) + (i.wrapping_mul(k) >> 13) % 5) as u8)
                .collect()
        };
        let mut m = Smoother::new(w, h, 2, 50);
        let t = std::time::Instant::now();
        let n = 40;
        for k in 0..n {
            m.push(&noisy(w * h * 3, 1), noisy(w * h * 12, k));
            m.pull(false);
        }
        println!(
            "{:.1} frames a second",
            n as f64 / t.elapsed().as_secs_f64()
        );
    }
}
