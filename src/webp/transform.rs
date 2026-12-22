//! The block transforms of VP8, and choosing what to keep of their results.

use super::bits::{BlockPrices, BANDS, MAX_LEVEL};

pub(super) const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// Differences to coefficients, which are twice as large as with a transform
/// that keeps lengths.
#[inline(always)]
pub(super) fn forward(d: &[i16; 16]) -> [i16; 16] {
    let mut t = [0i32; 16];
    for i in 0..4 {
        let r = &d[i * 4..][..4];
        let r: [i32; 4] = [r[0].into(), r[1].into(), r[2].into(), r[3].into()];
        let (a, b) = ((r[0] + r[3]) * 8, (r[1] + r[2]) * 8);
        let (c, d) = ((r[1] - r[2]) * 8, (r[0] - r[3]) * 8);
        t[i * 4] = a + b;
        t[i * 4 + 2] = a - b;
        t[i * 4 + 1] = (c * 2217 + d * 5352 + 14500) >> 12;
        t[i * 4 + 3] = (d * 2217 - c * 5352 + 7500) >> 12;
    }
    let mut out = [0; 16];
    for i in 0..4 {
        let (a, b) = (t[i] + t[12 + i], t[4 + i] + t[8 + i]);
        let (c, d) = (t[4 + i] - t[8 + i], t[i] - t[12 + i]);
        out[i] = ((a + b + 7) >> 4) as i16;
        out[8 + i] = ((a - b + 7) >> 4) as i16;
        out[4 + i] = (((c * 2217 + d * 5352 + 12000) >> 16) + i32::from(d != 0)) as i16;
        out[12 + i] = ((d * 2217 - c * 5352 + 51000) >> 16) as i16;
    }
    out
}

/// Adds what the coefficients stand for to `at` in `pixels`. This has to be exactly
/// what a decoder does.
#[inline(always)]
pub(super) fn add_inverse(c: &[i16; 16], pixels: &mut [u8], at: usize, stride: usize) {
    // Damaged files can hold values that are too large. Any result will do then.
    let mul1 = |v: i32| v + (v.wrapping_mul(20091) >> 16);
    let mul2 = |v: i32| v.wrapping_mul(35468) >> 16;
    let mut t = [0i32; 16];
    for i in 0..4 {
        let v = |j: usize| i32::from(c[j * 4 + i]);
        let (a, b) = (v(0) + v(2), v(0) - v(2));
        let (c, d) = (mul2(v(1)) - mul1(v(3)), mul1(v(1)) + mul2(v(3)));
        t[i] = a + d;
        t[12 + i] = a - d;
        t[4 + i] = b + c;
        t[8 + i] = b - c;
    }
    for i in 0..4 {
        let v = &t[i * 4..][..4];
        let (a, b) = (v[0] + v[2] + 4, v[0] - v[2] + 4);
        let (c, d) = (mul2(v[1]) - mul1(v[3]), mul1(v[1]) + mul2(v[3]));
        let row = &mut pixels[at + i * stride..][..4];
        for (p, v) in row.iter_mut().zip([a + d, b + c, b - c, a - d]) {
            *p = (i32::from(*p) + (v >> 3)).clamp(0, 255) as u8;
        }
    }
}

/// The second transform, for the averages of the blocks.
pub(super) fn forward_averages(d: &[i16; 16]) -> [i16; 16] {
    let mut t = [0i32; 16];
    for i in 0..4 {
        let v = |j: usize| i32::from(d[i * 4 + j]) * 4;
        let (a, d) = (v(0) + v(2), v(1) + v(3));
        let (c, b) = (v(1) - v(3), v(0) - v(2));
        t[i * 4] = a + d + i32::from(a != 0);
        t[i * 4 + 1] = b + c;
        t[i * 4 + 2] = b - c;
        t[i * 4 + 3] = a - d;
    }
    let mut out = [0; 16];
    for i in 0..4 {
        let (a, d) = (t[i] + t[8 + i], t[4 + i] + t[12 + i]);
        let (c, b) = (t[4 + i] - t[12 + i], t[i] - t[8 + i]);
        for (j, v) in [a + d, b + c, b - c, a - d].into_iter().enumerate() {
            out[j * 4 + i] = ((v + i32::from(v < 0) + 3) >> 3) as i16;
        }
    }
    out
}

pub(super) fn inverse_averages(c: &[i16; 16]) -> [i16; 16] {
    let mut t = [0i32; 16];
    for i in 0..4 {
        let v = |j: usize| i32::from(c[j * 4 + i]);
        let (a, b) = (v(0) + v(3), v(1) + v(2));
        let (c, d) = (v(1) - v(2), v(0) - v(3));
        t[i] = a + b;
        t[4 + i] = c + d;
        t[8 + i] = a - b;
        t[12 + i] = d - c;
    }
    let mut out = [0; 16];
    for i in 0..4 {
        let v = &t[i * 4..][..4];
        let (a, b) = (v[0] + v[3], v[1] + v[2]);
        let (c, d) = (v[1] - v[2], v[0] - v[3]);
        for (j, v) in [a + b, c + d, a - b, d - c].into_iter().enumerate() {
            out[i * 4 + j] = ((v + 3) >> 3) as i16;
        }
    }
    out
}

/// How much detail there is in a block of differences.
#[inline(always)]
pub(super) fn detail(d: &[i16; 16]) -> u32 {
    let mut t = [0i16; 16];
    for i in 0..4 {
        let (a, b) = (d[i] + d[8 + i], d[4 + i] + d[12 + i]);
        let (c, e) = (d[i] - d[8 + i], d[4 + i] - d[12 + i]);
        t[i] = a + b;
        t[4 + i] = a - b;
        t[8 + i] = c + e;
        t[12 + i] = c - e;
    }
    let mut sum = 0;
    for r in t.chunks_exact(4) {
        let (a, b) = (r[0] + r[2], r[1] + r[3]);
        let (c, e) = (r[0] - r[2], r[1] - r[3]);
        for v in [a + b, a - b, c + e, c - e] {
            sum += u32::from(v.unsigned_abs());
        }
    }
    sum
}

/// The steps for the average and for the rest.
#[derive(Clone, Copy)]
pub(super) struct Steps {
    step: [i32; 2],
    inverse: [i32; 2],
}

impl Steps {
    pub(super) fn new(average: i32, rest: i32) -> Self {
        let step = [average, rest];
        Self {
            step,
            inverse: step.map(|s| (1 << 17) / s),
        }
    }
}

/// A block as it will be stored.
#[derive(Clone, Copy)]
pub(super) struct Block {
    /// In zigzag order.
    pub levels: [i16; 16],
    /// Just past the last level that is not zero, or zero.
    pub end: usize,
    /// What a decoder makes of it.
    pub coefficients: [i16; 16],
}

/// What a choice costs: squared error of the coefficients, and 1/256 bits.
#[derive(Clone, Copy, Default)]
pub(super) struct Cost {
    pub error: f32,
    pub bits: f32,
}

/// Picks the levels with the best sum of error and `lambda` times size.
///
/// Rounding to the nearest is not the best: a smaller level can save more than
/// it harms, more so at the end of a block. This goes through all useful
/// combinations by keeping the best way to each of the three contexts.
#[inline(always)]
pub(super) fn quantise(
    coefficients: &[i16; 16],
    steps: &Steps,
    first: usize,
    context: usize,
    lambda: f32,
    prices: &BlockPrices,
    large: &[u16],
) -> (Block, Cost) {
    let mut block = Block {
        levels: [0; 16],
        end: 0,
        coefficients: [0; 16],
    };
    let mut nearest = [0i32; 16];
    let mut count = first;
    let mut total = 0.0;
    for i in first..16 {
        let c = i32::from(coefficients[ZIGZAG[i]]);
        total += (c * c) as f32;
        let level = (c.abs() * steps.inverse[usize::from(i > 0)] + (1 << 16)) >> 17;
        nearest[i] = level.min(MAX_LEVEL);
        if level > 0 {
            count = i + 1;
        }
    }
    let empty = f32::from(prices.end[BANDS[first]][context]);
    if count == first {
        let cost = Cost {
            error: total,
            bits: empty,
        };
        return (block, cost);
    }

    // The error compared to leaving out everything, and the bits, for each
    // context, as one number and apart.
    #[derive(Clone, Copy)]
    struct Way {
        score: f32,
        error: f32,
        bits: f32,
    }
    const NO_WAY: Way = Way {
        score: f32::INFINITY,
        error: 0.0,
        bits: 0.0,
    };
    let mut ways = [NO_WAY; 3];
    let start = f32::from(prices.more[BANDS[first]][context]);
    ways[context] = Way {
        score: start * lambda,
        error: 0.0,
        bits: start,
    };
    let mut back = [[(0u8, 0i16); 3]; 16];
    let mut best = Way {
        score: empty * lambda,
        error: 0.0,
        bits: empty,
    };
    let mut best_end = None;
    for i in first..count {
        let mut next = [NO_WAY; 3];
        let band = BANDS[i];
        let c = i32::from(coefficients[ZIGZAG[i]]).abs();
        let step = steps.step[usize::from(i > 0)];
        let most = nearest[i];
        let mut consider = |level: i32| {
            let left = c - level * step;
            let error = (left * left - c * c) as f32;
            let to = level.min(2) as usize;
            for (from, way) in ways.iter().enumerate() {
                if way.score == f32::INFINITY {
                    continue;
                }
                let bits = prices.level(band, from, level as usize, large) as f32;
                let score = way.score + error + bits * lambda;
                if score < next[to].score {
                    next[to] = Way {
                        score,
                        error: way.error + error,
                        bits: way.bits + bits,
                    };
                    back[i][to] = (from as u8, level as i16);
                }
            }
        };
        consider(0);
        if most > 1 {
            consider(most - 1);
        }
        if most > 0 {
            consider(most);
        }
        for to in 1..3 {
            let way = &mut next[to];
            let (end, more) = if i == 15 {
                (0.0, 0.0)
            } else {
                let band = BANDS[i + 1];
                (
                    f32::from(prices.end[band][to]),
                    f32::from(prices.more[band][to]),
                )
            };
            if way.score + end * lambda < best.score {
                best = Way {
                    score: way.score + end * lambda,
                    error: way.error,
                    bits: way.bits + end,
                };
                best_end = Some((i, to));
            }
            way.score += more * lambda;
            way.bits += more;
        }
        ways = next;
    }
    if let Some((last, mut to)) = best_end {
        block.end = last + 1;
        for i in (first..=last).rev() {
            let (from, level) = back[i][to];
            to = usize::from(from);
            let at = ZIGZAG[i];
            let level = if coefficients[at] < 0 { -level } else { level };
            block.levels[i] = level;
            block.coefficients[at] = (i32::from(level) * steps.step[usize::from(i > 0)]) as i16;
        }
    }
    let cost = Cost {
        error: total + best.error,
        bits: best.bits,
    };
    (block, cost)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absurd_coefficients_do_not_panic() {
        for v in [i16::MIN, i16::MAX] {
            for signs in 0..1u32 << 16 {
                let c = std::array::from_fn(|i| if signs >> i & 1 == 1 { v } else { !v });
                add_inverse(&c, &mut [128; 16], 0, 4);
                inverse_averages(&c);
            }
        }
    }
}
