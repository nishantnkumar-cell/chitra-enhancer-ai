//! Adds steps to the end of an upscaling model, so that the graphics card does
//! them: shrinking the result to half size (a 4x model asked for a 2x picture;
//! only a quarter of the data has to come back), mixing in a plain enlargement,
//! and sharpening (see `finish`).
//!
//! The shrinking filter is the Lanczos-3 the program otherwise applies afterwards,
//! written as two convolutions added to the end of the ONNX graph (after
//! clipping to black..white). An ONNX file
//! is a protobuf message; only the few fields involved are read here, and
//! everything else is copied byte for byte. Anything unexpected means "leave the
//! model alone".

use crate::finish::{self, Finish};

/// ONNX's numbers for the element types used.
const FLOAT: u64 = 1;
const INT64: u64 = 7;
const FLOAT16: u64 = 10;

/// The oldest operator set in which `Pad` takes its pads as an input.
const OLDEST_OPSET: u64 = 11;

/// Taps of the filter: it reaches 3 samples of the smaller picture each way.
const TAPS: usize = 12;

#[derive(Clone, Copy)]
enum Value<'a> {
    Number(u64),
    Bytes(&'a [u8]),
    Fixed,
}

#[derive(Clone, Copy)]
struct Field<'a> {
    number: u64,
    value: Value<'a>,
    /// The field as it stands in the file, key included.
    whole: &'a [u8],
}

fn read_varint(data: &[u8], at: &mut usize) -> Option<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *data.get(*at)?;
        *at += 1;
        v |= u64::from(byte & 0x7f) << shift;
        if byte < 0x80 {
            return Some(v);
        }
    }
    None
}

/// The fields of one message, or None if it is not well formed.
fn fields(data: &[u8]) -> Option<Vec<Field<'_>>> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < data.len() {
        let start = at;
        let key = read_varint(data, &mut at)?;
        let take = |at: &mut usize, n: usize| {
            let end = at.checked_add(n)?;
            let s = data.get(*at..end)?;
            *at = end;
            Some(s)
        };
        let value = match key & 7 {
            0 => Value::Number(read_varint(data, &mut at)?),
            1 => take(&mut at, 8).map(|_| Value::Fixed)?,
            2 => {
                let n = usize::try_from(read_varint(data, &mut at)?).ok()?;
                Value::Bytes(take(&mut at, n)?)
            }
            5 => take(&mut at, 4).map(|_| Value::Fixed)?,
            _ => return None,
        };
        out.push(Field {
            number: key >> 3,
            value,
            whole: &data[start..at],
        });
    }
    Some(out)
}

fn bytes_of<'a>(list: &[Field<'a>], number: u64) -> Option<&'a [u8]> {
    list.iter().find_map(|f| match f.value {
        Value::Bytes(b) if f.number == number => Some(b),
        _ => None,
    })
}

fn number_of(list: &[Field<'_>], number: u64) -> Option<u64> {
    list.iter().find_map(|f| match f.value {
        Value::Number(n) if f.number == number => Some(n),
        _ => None,
    })
}

fn varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn put_number(out: &mut Vec<u8>, field: u64, v: u64) {
    varint(out, field << 3);
    varint(out, v);
}

fn put_bytes(out: &mut Vec<u8>, field: u64, v: &[u8]) {
    varint(out, field << 3 | 2);
    varint(out, v.len() as u64);
    out.extend_from_slice(v);
}

fn message(build: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
    let mut out = Vec::new();
    build(&mut out);
    out
}

/// An attribute holding one string.
fn text(name: &str, value: &str) -> Vec<u8> {
    message(|a| {
        put_bytes(a, 1, name.as_bytes());
        put_bytes(a, 4, value.as_bytes());
        put_number(a, 20, 3);
    })
}

fn one(name: &str, value: u64) -> Vec<u8> {
    message(|a| {
        put_bytes(a, 1, name.as_bytes());
        put_number(a, 3, value);
        put_number(a, 20, 2);
    })
}

fn many(name: &str, values: &[u64]) -> Vec<u8> {
    message(|a| {
        put_bytes(a, 1, name.as_bytes());
        for &v in values {
            put_number(a, 8, v);
        }
        put_number(a, 20, 7);
    })
}

fn node(op: &str, inputs: &[&str], output: &str, attributes: &[Vec<u8>]) -> Vec<u8> {
    message(|n| {
        for i in inputs {
            put_bytes(n, 1, i.as_bytes());
        }
        put_bytes(n, 2, output.as_bytes());
        put_bytes(n, 3, output.as_bytes());
        put_bytes(n, 4, op.as_bytes());
        for a in attributes {
            put_bytes(n, 5, a);
        }
    })
}

fn tensor(name: &str, kind: u64, dims: &[u64], raw: &[u8]) -> Vec<u8> {
    message(|t| {
        for &d in dims {
            put_number(t, 1, d);
        }
        put_number(t, 2, kind);
        put_bytes(t, 8, name.as_bytes());
        put_bytes(t, 9, raw);
    })
}

fn lanczos(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    if x.abs() >= 3.0 {
        return 0.0;
    }
    let p = std::f64::consts::PI * x;
    3.0 * p.sin() * (p / 3.0).sin() / (p * p)
}

/// Weights for enlarging `n` times: what each input sample adds to the output
/// samples around it. Every output sample gets 1 in all.
fn spread(n: usize) -> Vec<f32> {
    let len = 6 * n - n % 2;
    let middle = (len - 1) as f64 / 2.0;
    let raw: Vec<f64> = (0..len)
        .map(|i| lanczos((i as f64 - middle) / n as f64))
        .collect();
    (0..len)
        .map(|i| {
            let all: f64 = raw.iter().skip(i % n).step_by(n).sum();
            (raw[i] / all) as f32
        })
        .collect()
}

/// Weights for halving: output sample `i` sits at input position `2i + 0.5`
/// and the filter is stretched to twice its width.
fn taps() -> [f32; TAPS] {
    let raw: [f64; TAPS] = std::array::from_fn(|j| lanczos((j as f64 - 5.5) / 2.0));
    let sum: f64 = raw.iter().sum();
    raw.map(|w| (w / sum) as f32)
}

/// IEEE half precision, rounded to nearest. The weights are all well inside
/// its normal range or small enough to be nothing.
fn half_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    if exponent <= 0 {
        return sign;
    }
    if exponent >= 31 {
        return sign | 0x7c00;
    }
    let rounded = ((exponent as u32) << 10) + (((bits & 0x7f_ffff) + 0x1000) >> 13);
    sign | rounded as u16
}

fn floats(name: &str, kind: u64, dims: &[u64], values: &[f32]) -> Vec<u8> {
    let raw: Vec<u8> = if kind == FLOAT16 {
        let bits = values.iter().map(|&v| half_bits(v));
        bits.flat_map(u16::to_le_bytes).collect()
    } else {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    };
    tensor(name, kind, dims, &raw)
}

/// Steps and weights being added to a graph, all named `chitra_...`.
struct Added {
    kind: u64,
    nodes: Vec<Vec<u8>>,
    weights: Vec<Vec<u8>>,
}

impl Added {
    fn values(&mut self, name: &str, dims: &[u64], values: &[f32]) -> String {
        let name = format!("chitra_{name}");
        self.weights.push(floats(&name, self.kind, dims, values));
        name
    }

    /// The same weights once for each colour.
    fn kernel(&mut self, name: &str, dims: [u64; 4], one: &[f32]) -> String {
        self.values(name, &dims, &one.repeat(3))
    }

    fn step(&mut self, op: &str, inputs: &[&str], output: &str, attributes: &[Vec<u8>]) -> String {
        let output = format!("chitra_{output}");
        self.nodes.push(node(op, inputs, &output, attributes));
        output
    }

    /// The edge samples repeated `by` times outwards on every side.
    fn pad(&mut self, input: &str, by: i64, output: &str) -> String {
        let name = format!("chitra_{output}_by");
        let raw: Vec<u8> = [0, 0, by, by, 0, 0, by, by]
            .iter()
            .flat_map(|v: &i64| v.to_le_bytes())
            .collect();
        self.weights.push(tensor(&name, INT64, &[8], &raw));
        self.step("Pad", &[input, &name], output, &[text("mode", "edge")])
    }

    fn clip(&mut self, input: &str, output: &str) -> String {
        // The limits are the same each time, under one name each.
        if !self.nodes.iter().any(|n| contains(n, b"chitra_least")) {
            self.values("least", &[], &[0.0]);
            self.values("most", &[], &[1.0]);
        }
        self.step("Clip", &[input, "chitra_least", "chitra_most"], output, &[])
    }

    fn halve(&mut self, input: &str) -> String {
        let n = TAPS as u64;
        let across = self.kernel("across", [3, 1, 1, n], &taps());
        let down = self.kernel("down", [3, 1, n, 1], &taps());
        let padded = self.pad(input, 5, "padded");
        let how = |stride: [u64; 2], size: [u64; 2]| {
            [
                one("group", 3),
                many("strides", &stride),
                many("kernel_shape", &size),
            ]
        };
        let narrow = self.step("Conv", &[&padded, &across], "narrow", &how([1, 2], [1, n]));
        self.step("Conv", &[&narrow, &down], "small", &how([2, 1], [n, 1]))
    }

    /// `input` (the model's own input) enlarged `n` times without AI.
    fn enlarge(&mut self, input: &str, n: usize) -> String {
        if n == 1 {
            return input.to_string();
        }
        let weights = spread(n);
        let (len, n) = (weights.len() as u64, n as u64);
        let wide = self.kernel("wider", [3, 1, 1, len], &weights);
        let high = self.kernel("higher", [3, 1, len, 1], &weights);
        let padded = self.pad(input, 3, "around");
        // What the filter spreads past the edge, and the padding, is cut off.
        let cut = (len - n) / 2 + 3 * n;
        let how = |stride: [u64; 2], size: [u64; 2], cut: [u64; 4]| {
            [
                one("group", 3),
                many("strides", &stride),
                many("kernel_shape", &size),
                many("pads", &cut),
            ]
        };
        let a = how([1, n], [1, len], [0, cut, 0, cut]);
        let b = how([n, 1], [len, 1], [cut, 0, cut, 0]);
        let wider = self.step("ConvTranspose", &[&padded, &wide], "plain_wide", &a);
        let plain = self.step("ConvTranspose", &[&wider, &high], "plain", &b);
        self.clip(&plain, "plain_clipped")
    }

    fn mix(&mut self, ai: &str, plain: &str, share: f32) -> String {
        let a = self.values("share", &[], &[share]);
        let b = self.values("rest", &[], &[1.0 - share]);
        let ai = self.step("Mul", &[ai, &a], "ai_share", &[]);
        let plain = self.step("Mul", &[plain, &b], "plain_share", &[]);
        self.step("Add", &[&ai, &plain], "mixed", &[])
    }

    fn sharpen(&mut self, input: &str, amount: f32) -> String {
        // One filter gives, for every colour, how much brighter the pixel is
        // than its neighbourhood, times `amount`.
        let bell = finish::blur();
        let mut k = Vec::new();
        for _ in 0..3 {
            for share in finish::BRIGHTNESS {
                for (y, a) in bell.iter().enumerate() {
                    for (x, b) in bell.iter().enumerate() {
                        let middle = (x, y) == (finish::REACH, finish::REACH);
                        k.push(amount * share * (f32::from(u8::from(middle)) - a * b));
                    }
                }
            }
        }
        let n = finish::WIDTH as u64;
        let k = self.values("raise", &[3, 3, n, n], &k);
        let padded = self.pad(input, finish::REACH as i64, "near");
        let size = [many("kernel_shape", &[n, n])];
        let more = self.step("Conv", &[&padded, &k], "more", &size);
        let raised = self.step("Add", &[input, &more], "raised", &[]);
        // Never beyond the neighbours.
        let pool = [many("kernel_shape", &[3, 3]), many("pads", &[1, 1, 1, 1])];
        let high = self.step("MaxPool", &[input], "high", &pool);
        let negative = self.step("Neg", &[input], "negative", &[]);
        let low = self.step("MaxPool", &[&negative], "low_negative", &pool);
        let low = self.step("Neg", &[&low], "low", &[]);
        let raised = self.step("Min", &[&raised, &high], "not_above", &[]);
        self.step("Max", &[&raised, &low], "sharp", &[])
    }
}

fn contains(all: &[u8], part: &[u8]) -> bool {
    all.windows(part.len()).any(|w| w == part)
}

/// The model with its result adjusted: halved if `halve`, then `finish` applied.
/// `scale` is how much larger than the input the adjusted result is. None if
/// the model cannot be changed this way.
pub fn change_output(model: &[u8], halve: bool, scale: usize, finish: Finish) -> Option<Vec<u8>> {
    if !(1..=8).contains(&scale) {
        return None;
    }
    let top = fields(model)?;
    // The default operator set (an empty domain) must be new enough.
    let opset = top
        .iter()
        .filter(|f| f.number == 8)
        .find_map(|f| match f.value {
            Value::Bytes(b) => {
                let set = fields(b)?;
                let domain = bytes_of(&set, 1).unwrap_or_default();
                (domain.is_empty() || domain == b"ai.onnx")
                    .then(|| number_of(&set, 2))
                    .flatten()
            }
            _ => None,
        })?;
    if opset < OLDEST_OPSET {
        return None;
    }
    let graph = fields(bytes_of(&top, 7)?)?;
    let mut outputs = graph.iter().filter(|f| f.number == 12);
    let (only, None) = (outputs.next()?, outputs.next()) else {
        return None;
    };
    let Value::Bytes(info) = only.value else {
        return None;
    };
    let info = fields(info)?;
    let old = std::str::from_utf8(bytes_of(&info, 1)?).ok()?;
    let tensor_type = fields(bytes_of(&fields(bytes_of(&info, 2)?)?, 1)?)?;
    let kind = number_of(&tensor_type, 1)?;
    if kind != FLOAT && kind != FLOAT16 {
        return None;
    }

    let mut add = Added {
        kind,
        nodes: vec![],
        weights: vec![],
    };
    // A model may overshoot black and white; cut that off first, as the
    // program does when it adjusts the picture itself.
    let mut result = add.clip(old, "clipped");
    if halve {
        result = add.halve(&result);
    }
    if finish.strength < 100 {
        // The input is the one that is not a stored weight.
        let stored: Vec<&[u8]> = graph
            .iter()
            .filter(|f| f.number == 5)
            .filter_map(|f| match f.value {
                Value::Bytes(b) => fields(b).and_then(|t| bytes_of(&t, 8)),
                _ => None,
            })
            .collect();
        let input = graph.iter().filter(|f| f.number == 11).find_map(|f| {
            let Value::Bytes(b) = f.value else {
                return None;
            };
            bytes_of(&fields(b)?, 1).filter(|n| !stored.contains(n))
        })?;
        let plain = add.enlarge(std::str::from_utf8(input).ok()?, scale);
        if halve {
            // The shrinking filter overshoots a little, too.
            result = add.clip(&result, "small_clipped");
        }
        result = add.mix(&result, &plain, finish.share());
    }
    if finish.sharpen > 0 {
        result = add.sharpen(&result, finish.amount());
    }
    let new_output = message(|v| {
        let shape = message(|s| {
            for fixed in [1u64, 3] {
                put_bytes(s, 1, &message(|d| put_number(d, 1, fixed)));
            }
            for free in ["chitra_h", "chitra_w"] {
                put_bytes(s, 1, &message(|d| put_bytes(d, 2, free.as_bytes())));
            }
        });
        let kind_and_shape = message(|t| {
            put_number(t, 1, kind);
            put_bytes(t, 2, &shape);
        });
        put_bytes(v, 1, result.as_bytes());
        put_bytes(v, 2, &message(|t| put_bytes(t, 1, &kind_and_shape)));
    });

    let new_graph = message(|g| {
        // New steps go after the old ones, which keeps them in order.
        for f in graph.iter().filter(|f| f.number != 12) {
            g.extend_from_slice(f.whole);
        }
        for n in &add.nodes {
            put_bytes(g, 1, n);
        }
        for w in &add.weights {
            put_bytes(g, 5, w);
        }
        put_bytes(g, 12, &new_output);
    });
    Some(message(|m| {
        for f in &top {
            if f.number == 7 {
                put_bytes(m, 7, &new_graph);
            } else {
                m.extend_from_slice(f.whole);
            }
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn halve_output(model: &[u8]) -> Option<Vec<u8>> {
        change_output(model, true, 2, Finish::default())
    }

    /// A model with one output of element type `kind`.
    fn model(opset: u64, kind: u64, outputs: usize) -> Vec<u8> {
        let info = message(|v| {
            let t = message(|t| put_number(t, 1, kind));
            put_bytes(v, 1, b"picture");
            put_bytes(v, 2, &message(|m| put_bytes(m, 1, &t)));
        });
        let graph = message(|g| {
            put_bytes(g, 1, &node("Identity", &["in"], "picture", &[]));
            put_bytes(g, 2, b"g");
            put_bytes(g, 11, &message(|v| put_bytes(v, 1, b"in")));
            for _ in 0..outputs {
                put_bytes(g, 12, &info);
            }
        });
        message(|m| {
            put_number(m, 1, 8);
            put_bytes(m, 7, &graph);
            put_bytes(m, 8, &message(|s| put_number(s, 2, opset)));
        })
    }

    #[test]
    fn the_shrinking_steps_are_added_and_the_output_is_replaced() {
        for kind in [FLOAT, FLOAT16] {
            let before = model(17, kind, 1);
            let after = halve_output(&before).unwrap();
            let top = fields(&after).unwrap();
            assert_eq!(number_of(&top, 1), Some(8), "other fields are kept");
            let graph = fields(bytes_of(&top, 7).unwrap()).unwrap();
            let count = |n| graph.iter().filter(|f| f.number == n).count();
            assert_eq!((count(1), count(5), count(12)), (5, 5, 1));
            let out = fields(bytes_of(&graph, 12).unwrap()).unwrap();
            assert_eq!(bytes_of(&out, 1), Some(&b"chitra_small"[..]));
        }
    }

    #[test]
    fn anything_unexpected_leaves_the_model_alone() {
        assert!(
            halve_output(&model(10, FLOAT, 1)).is_none(),
            "old operators"
        );
        assert!(
            halve_output(&model(17, INT64, 1)).is_none(),
            "not a picture"
        );
        assert!(halve_output(&model(17, FLOAT, 2)).is_none(), "two outputs");
        assert!(halve_output(&model(17, FLOAT, 0)).is_none(), "no output");
        assert!(halve_output(b"not a model").is_none());
        assert!(halve_output(&[]).is_none());
        // Cut short anywhere, it must give up rather than fail.
        let whole = model(17, FLOAT, 1);
        for cut in 0..whole.len() {
            let _ = halve_output(&whole[..cut]);
        }
        // A length far beyond the file.
        assert!(halve_output(&[0x3a, 0xff, 0xff, 0xff, 0xff, 0x0f]).is_none());
    }

    #[test]
    fn the_filter_keeps_brightness_and_is_symmetrical() {
        let t = taps();
        assert!((t.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        for i in 0..TAPS / 2 {
            assert!((t[i] - t[TAPS - 1 - i]).abs() < 1e-7);
        }
        assert!(t[5] > 0.4 && t[5] == t[6]);
    }

    #[test]
    fn enlarging_gives_every_sample_the_same_in_all() {
        for n in 1..=4 {
            let k = spread(n);
            assert_eq!((k.len() - n) % 2, 0);
            for phase in 0..n {
                let all: f32 = k.iter().skip(phase).step_by(n).sum();
                assert!((all - 1.0).abs() < 1e-6, "{n}x, {phase}");
            }
        }
    }

    #[test]
    fn mixing_needs_the_input_and_sharpening_comes_last() {
        let f = Finish {
            strength: 60,
            sharpen: 30,
        };
        let out = |model: &[u8]| {
            let after = change_output(model, true, 2, f)?;
            let top = fields(&after)?;
            let graph = fields(bytes_of(&top, 7)?)?;
            let out = fields(bytes_of(&graph, 12)?)?;
            Some(bytes_of(&out, 1)?.to_vec())
        };
        assert_eq!(out(&model(17, FLOAT16, 1)).unwrap(), b"chitra_sharp");
        assert!(change_output(&model(17, FLOAT, 1), false, 0, f).is_none());
    }

    #[test]
    fn half_precision_is_rounded_correctly() {
        for (v, bits) in [
            (0.0f32, 0x0000u16),
            (1.0, 0x3c00),
            (-2.0, 0xc000),
            (0.5, 0x3800),
            (0.1, 0x2e66),
            (1.0e-9, 0x0000),
            (1.0e9, 0x7c00),
        ] {
            assert_eq!(half_bits(v), bits, "{v}");
        }
    }
}
