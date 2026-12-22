//! Decodes lossy WebP pictures a row of macroblocks at a time.

use super::bits::{BANDS, CATEGORIES};
use super::filter::{self, Strength};
use super::predict::{at, predict, predict_one, Edges, AVERAGE, DOWN, GRADIENT, RIGHT, STRIDE};
use super::tables::{
    Probabilities, AC_STEPS, BLOCK_MODES, DC_STEPS, DEFAULT_TOKENS, TOKEN_UPDATES,
};
use super::transform::{add_inverse, inverse_averages, ZIGZAG};
use super::vp8::{Filled, AS_SMALL, AVERAGES, COLOUR, REST, WHOLE};
use crate::{Error, Result};

fn damaged(what: &str) -> Error {
    Error::Decode(format!("damaged WebP: {what}"))
}

/// Reads bits that each have a known chance of being zero.
#[derive(Default)]
struct BitReader {
    data: Vec<u8>,
    pos: usize,
    value: u64,
    /// How many bits of `value` are left, less eight.
    bits: i32,
    /// One less than in the format's description.
    range: u32,
}

impl BitReader {
    fn new(data: Vec<u8>) -> Self {
        Self {
            data,
            pos: 0,
            value: 0,
            bits: -8,
            range: 254,
        }
    }

    #[cold]
    fn load_last(&mut self) {
        // Zeros follow the end. `is_past_end` tells if they were needed.
        let byte = self.data.get(self.pos).copied().unwrap_or(0);
        self.value = self.value << 8 | u64::from(byte);
        self.pos += 1;
        self.bits += 8;
    }

    #[inline(always)]
    fn bit(&mut self, prob: u8) -> bool {
        if self.bits < 0 {
            if let Some(bytes) = self.data.get(self.pos..self.pos + 8) {
                let bytes = u64::from_be_bytes(bytes.try_into().expect("eight bytes"));
                self.value = self.value << 56 | bytes >> 8;
                self.pos += 7;
                self.bits += 56;
            } else {
                self.load_last();
            }
        }
        let split = (self.range * u32::from(prob)) >> 8;
        let bit = (self.value >> self.bits) as u32 > split;
        // The real range again, not one less.
        let range = if bit {
            self.value -= u64::from(split + 1) << self.bits;
            self.range - split
        } else {
            split + 1
        };
        let shift = range.leading_zeros() - 24;
        self.range = (range << shift) - 1;
        self.bits -= shift as i32;
        bit
    }

    fn literal(&mut self, n: u32) -> i32 {
        (0..n).fold(0, |v, _| v << 1 | i32::from(self.bit(128)))
    }

    fn flag(&mut self) -> bool {
        self.bit(128)
    }

    /// A number with its sign after it, or zero if a flag says it is not there.
    fn optional(&mut self, n: u32) -> i32 {
        if !self.flag() {
            return 0;
        }
        let v = self.literal(n);
        if self.flag() {
            -v
        } else {
            v
        }
    }

    fn is_past_end(&self) -> bool {
        // Encoders may leave out a last byte that makes no difference.
        self.pos > self.data.len() + 1 + (self.bits + 8) as usize / 8
    }
}

/// Reads the coefficients of a block and returns where they end.
#[inline(always)]
fn read_block(
    reader: &mut BitReader,
    probs: &[[[u8; 11]; 3]; 8],
    context: usize,
    steps: [i32; 2],
    first: usize,
    out: &mut [i16; 16],
) -> usize {
    let mut n = first;
    let mut p = &probs[BANDS[n]][context];
    while n < 16 {
        if !reader.bit(p[0]) {
            return n;
        }
        while !reader.bit(p[1]) {
            n += 1;
            if n == 16 {
                return 16;
            }
            p = &probs[BANDS[n]][0];
        }
        let (level, context) = if reader.bit(p[2]) {
            (large_level(reader, p), 2)
        } else {
            (1, 1)
        };
        let level = if reader.bit(128) { -level } else { level };
        // Only nonsense is too large, and wraps like in other decoders.
        out[ZIGZAG[n]] = (level * steps[usize::from(n > 0)]) as i16;
        n += 1;
        p = &probs[BANDS[n]][context];
    }
    16
}

fn large_level(reader: &mut BitReader, p: &[u8; 11]) -> i32 {
    if !reader.bit(p[3]) {
        return if !reader.bit(p[4]) {
            2
        } else {
            3 + i32::from(reader.bit(p[5]))
        };
    }
    let category = if !reader.bit(p[6]) {
        usize::from(reader.bit(p[7]))
    } else {
        let high = usize::from(reader.bit(p[8]));
        2 + 2 * high + usize::from(reader.bit(p[9 + high]))
    };
    let (first, probs) = CATEGORIES[category];
    let more = probs
        .iter()
        .fold(0, |v, &p| v << 1 | i32::from(reader.bit(p)));
    first as i32 + more
}

/// How to undo the quantisation, for averages and the rest.
#[derive(Clone, Copy, Default)]
struct Steps {
    luma: [i32; 2],
    averages: [i32; 2],
    colour: [i32; 2],
}

/// Rows kept from before the current macroblocks. The next ones can still
/// change three of them, and the filter looks at one more.
const KEPT: usize = 8;

/// Decodes a VP8 key frame.
pub(super) struct LossyDecoder {
    width: usize,
    height: usize,
    columns: usize,
    head: BitReader,
    parts: Vec<BitReader>,
    /// For the parts of the picture that differ in quality.
    steps: [Steps; 4],
    /// By that part and whether the 4x4 blocks have their own modes.
    strengths: [[Strength; 2]; 4],
    filter: bool,
    simple_filter: bool,
    segment_probs: Option<[u8; 3]>,
    skip_prob: Option<u8>,
    probs: Box<Probabilities>,
    edges: Edges,
    above_modes: Vec<u8>,
    above_filled: Vec<Filled>,
    row_strengths: Vec<Strength>,
    /// The rows of macroblocks decoded so far.
    rows: usize,
    /// The last of them, after [`KEPT`] rows from before, or half for colours.
    planes: [Vec<u8>; 3],
    /// The next row to hand out.
    y: usize,
    colours: [Vec<u8>; 2],
}

impl LossyDecoder {
    /// Bytes per column that a decoder needs.
    pub(super) const MEMORY: usize = 48;

    pub(super) fn new(data: Vec<u8>) -> Result<Self> {
        let Some((start, rest)) = data.split_first_chunk::<10>() else {
            return Err(damaged("the image data is cut off"));
        };
        let tag = u32::from_le_bytes([start[0], start[1], start[2], 0]);
        // It has to be a key frame that is shown.
        if tag & 1 != 0 || tag >> 4 & 1 == 0 || start[3..6] != [0x9D, 0x01, 0x2A] {
            return Err(damaged("not a still picture"));
        }
        let side = |i: usize| usize::from(u16::from_le_bytes([start[i], start[i + 1]]) & 0x3FFF);
        let (width, height) = (side(6), side(8));
        if width == 0 || height == 0 {
            return Err(Error::Decode("image has a zero dimension".into()));
        }
        let head_len = (tag >> 5) as usize;
        if head_len > rest.len() {
            return Err(damaged("the image data is cut off"));
        }
        let (head, rest) = rest.split_at(head_len);
        let mut head = BitReader::new(head.to_vec());

        // The colour space, and that values need no clamping, which is ignored.
        head.literal(2);
        let segments = head.flag();
        let mut segment_probs = None;
        // Also for the zeros that stand for missing values.
        let mut absolute = true;
        let (mut quality, mut level) = ([0; 4], [0; 4]);
        if segments {
            let has_map = head.flag();
            if head.flag() {
                absolute = head.flag();
                quality = std::array::from_fn(|_| head.optional(7));
                level = std::array::from_fn(|_| head.optional(6));
            }
            if has_map {
                segment_probs = Some(std::array::from_fn(|_| {
                    if head.flag() {
                        head.literal(8) as u8
                    } else {
                        255
                    }
                }));
            }
        }

        let simple_filter = head.flag();
        let general_level = head.literal(6);
        let sharpness = head.literal(3);
        let (mut key_frame_change, mut small_change) = (0, 0);
        if head.flag() && head.flag() {
            let changes: [i32; 8] = std::array::from_fn(|_| head.optional(6));
            (key_frame_change, small_change) = (changes[0], changes[4]);
        }
        let strengths = std::array::from_fn(|i| {
            std::array::from_fn(|small| {
                let mut v = match (segments, absolute) {
                    (false, _) => general_level,
                    (true, true) => level[i],
                    (true, false) => level[i] + general_level,
                };
                v = (v + key_frame_change + small as i32 * small_change).clamp(0, 63);
                if v == 0 {
                    return Strength::default();
                }
                let inner = match sharpness {
                    0 => v,
                    1..=4 => (v >> 1).min(9 - sharpness),
                    _ => (v >> 2).min(9 - sharpness),
                }
                .max(1);
                Strength {
                    limit: (2 * v + inner) as i16,
                    inner_limit: inner as i16,
                    detail: i16::from(v >= 15) + i16::from(v >= 40),
                    inside: small == 1,
                }
            })
        });

        let count = 1usize << head.literal(2);
        let general_quality = head.literal(7);
        let changes: [i32; 5] = std::array::from_fn(|_| head.optional(4));
        let steps = std::array::from_fn(|i| {
            let q = match (segments, absolute) {
                (false, _) => general_quality,
                (true, true) => quality[i],
                (true, false) => quality[i] + general_quality,
            };
            let dc = |by: i32, max| i32::from(DC_STEPS[(q + by).clamp(0, max) as usize]);
            let ac = |by: i32| i32::from(AC_STEPS[(q + by).clamp(0, 127) as usize]);
            Steps {
                luma: [dc(changes[0], 127), ac(0)],
                averages: [dc(changes[1], 127) * 2, (ac(changes[2]) * 155 / 100).max(8)],
                colour: [dc(changes[3], 117), ac(changes[4])],
            }
        });
        // Whether to keep the probabilities for a next frame.
        head.flag();
        let mut probs = Box::new(DEFAULT_TOKENS);
        let updates = TOKEN_UPDATES.as_flattened().as_flattened().as_flattened();
        let all = probs
            .as_flattened_mut()
            .as_flattened_mut()
            .as_flattened_mut();
        for (prob, &update) in all.iter_mut().zip(updates) {
            if head.bit(update) {
                *prob = head.literal(8) as u8;
            }
        }
        let skip_prob = head.flag().then(|| head.literal(8) as u8);
        if head.is_past_end() {
            return Err(damaged("the header is cut off"));
        }

        let Some((sizes, mut rest)) = rest.split_at_checked(3 * (count - 1)) else {
            return Err(damaged("the image data is cut off"));
        };
        let mut parts = Vec::with_capacity(count);
        for size in sizes.chunks_exact(3) {
            let size = u32::from_le_bytes([size[0], size[1], size[2], 0]) as usize;
            let (part, others) = rest.split_at(size.min(rest.len()));
            parts.push(BitReader::new(part.to_vec()));
            rest = others;
        }
        parts.push(BitReader::new(rest.to_vec()));

        let columns = width.div_ceil(16);
        Ok(Self {
            width,
            height,
            columns,
            head,
            parts,
            steps,
            strengths,
            filter: general_level > 0,
            simple_filter,
            segment_probs,
            skip_prob,
            probs,
            edges: Edges::new(columns),
            above_modes: vec![0; columns * 4],
            above_filled: vec![[false; 9]; columns],
            row_strengths: vec![Strength::default(); columns],
            rows: 0,
            planes: [16, 8, 8].map(|n| vec![0; columns * n * (n + n / 2)]),
            y: 0,
            colours: [vec![0; width], vec![0; width]],
        })
    }

    pub(super) fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// Writes the next row to `out`, with 3 or 4 bytes per pixel. Leaves the
    /// fourth alone.
    pub(super) fn next_row(&mut self, out: &mut [u8], channels: usize) -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        {
            // The same safe code, but the compiler may vectorise it with AVX2.
            #[target_feature(enable = "avx2")]
            fn avx2(decoder: &mut LossyDecoder, out: &mut [u8], channels: usize) -> Result<()> {
                decoder.next_row_any(out, channels)
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 support was just checked.
                return unsafe { avx2(self, out, channels) };
            }
        }
        self.next_row_any(out, channels)
    }

    #[inline(always)]
    fn next_row_any(&mut self, out: &mut [u8], channels: usize) -> Result<()> {
        // The colours of a row are mixed with those below, which have to be done.
        let is_last = |rows: usize| rows * 16 >= self.height;
        if self.rows == 0 || (self.y >= self.rows * 16 - 7 && !is_last(self.rows)) {
            self.decode_row()?;
        }
        let y = self.y;
        self.y += 1;
        let first = self.rows * 16 - 16;
        let (near, far) = if y % 2 == 1 {
            (y / 2, (y / 2 + 1).min((self.height - 1) / 2))
        } else {
            (y / 2, (y / 2).saturating_sub(1))
        };
        for (plane, colours) in self.planes[1..].iter().zip(&mut self.colours) {
            let line = |c: usize| &plane[(c + KEPT / 2 - first / 2) * self.columns * 8..];
            spread(line(near), line(far), colours);
        }
        let luma = &self.planes[0][(y + KEPT - first) * self.columns * 16..][..self.width];
        let [u, v] = &self.colours;
        if channels == 4 {
            to_rgb::<4>(luma, u, v, out);
        } else {
            to_rgb::<3>(luma, u, v, out);
        }
        Ok(())
    }

    #[inline(always)]
    fn decode_row(&mut self) -> Result<()> {
        for (plane, n) in self.planes.iter_mut().zip([16, 8, 8]) {
            // Keep the last rows.
            plane.copy_within(self.columns * n * n.., 0);
        }
        let part = self.rows % self.parts.len();
        let mut reader = std::mem::take(&mut self.parts[part]);
        let mut areas = self.edges.start_row(self.rows == 0);
        let mut left_modes = [0u8; 4];
        let mut left_filled: Filled = [false; 9];
        for column in 0..self.columns {
            self.edges.enter(column, &mut areas);
            let head = &mut self.head;
            let segment = self.segment_probs.map_or(0, |p| {
                if head.bit(p[0]) {
                    2 + usize::from(head.bit(p[2]))
                } else {
                    usize::from(head.bit(p[1]))
                }
            });
            let mut empty = self.skip_prob.is_some_and(|p| head.bit(p));
            let steps = &self.steps[segment];
            let above_modes = &mut self.above_modes[column * 4..][..4];
            let filled = (&mut self.above_filled[column], &mut left_filled);
            let around = (column > 0, self.rows > 0);

            let small = !head.bit(145);
            let mut modes = [0; 16];
            let mut mode = 0;
            if small {
                for (i, out) in modes.iter_mut().enumerate() {
                    let (above, left) = (&mut above_modes[i % 4], &mut left_modes[i / 4]);
                    let mode = small_mode(head, &BLOCK_MODES[*above as usize][*left as usize]);
                    (*above, *left, *out) = (mode, mode, mode);
                }
            } else {
                mode = match (head.bit(156), head) {
                    (true, head) => [RIGHT, GRADIENT][usize::from(head.bit(128))],
                    (false, head) => [AVERAGE, DOWN][usize::from(head.bit(163))],
                };
                left_modes = [AS_SMALL[mode]; 4];
                above_modes.copy_from_slice(&left_modes);
            }
            let head = &mut self.head;
            let colour_mode = if !head.bit(142) {
                AVERAGE
            } else if !head.bit(114) {
                DOWN
            } else {
                [RIGHT, GRADIENT][usize::from(head.bit(183))]
            };

            let mut blocks = [[0i16; 16]; 24];
            // Which blocks have any coefficients at all.
            let mut used = [false; 24];
            if empty {
                filled.0[..8].fill(false);
                filled.1[..8].fill(false);
                if !small {
                    (filled.0[8], filled.1[8]) = (false, false);
                }
            } else {
                let mut read = |kind, a: usize, l: usize, steps, out: &mut [i16; 16]| {
                    let first = usize::from(kind == REST);
                    let context = usize::from(filled.0[a]) + usize::from(filled.1[l]);
                    let end =
                        read_block(&mut reader, &self.probs[kind], context, steps, first, out);
                    (filled.0[a], filled.1[l]) = (end > first, end > first);
                    end
                };
                if !small {
                    let mut averages = [0; 16];
                    read(AVERAGES, 8, 8, steps.averages, &mut averages);
                    for (block, v) in blocks.iter_mut().zip(inverse_averages(&averages)) {
                        block[0] = v;
                    }
                }
                let kind = if small { WHOLE } else { REST };
                for i in 0..16 {
                    let end = read(kind, i % 4, i / 4, steps.luma, &mut blocks[i]);
                    used[i] = end > 1 || blocks[i][0] != 0;
                }
                for i in 0..8 {
                    let c = 4 + i / 4 * 2;
                    let block = &mut blocks[16 + i];
                    let end = read(COLOUR, c + i % 2, c + i % 4 / 2, steps.colour, block);
                    used[16 + i] = end > 1 || block[0] != 0;
                }
                empty = !used.contains(&true);
            }

            let add = |area: &mut [u8], i: usize, pos| {
                if used[i] {
                    add_inverse(&blocks[i], area, pos, STRIDE);
                }
            };
            let place = |i: usize, across: usize| at(i % across * 4, i / across * 4);
            if small {
                for (i, &mode) in modes.iter().enumerate() {
                    let pos = place(i, 4);
                    let guess = predict_one(&areas[0], pos, mode);
                    for (y, row) in guess.chunks_exact(4).enumerate() {
                        areas[0][pos + y * STRIDE..][..4].copy_from_slice(row);
                    }
                    add(&mut areas[0], i, pos);
                }
            } else {
                draw::<16>(&mut areas[0], mode, around);
                (0..16).for_each(|i| add(&mut areas[0], i, place(i, 4)));
            }
            for (c, area) in areas[1..].iter_mut().enumerate() {
                draw::<8>(area, colour_mode, around);
                (0..4).for_each(|i| add(area, 16 + c * 4 + i, place(i, 2)));
            }

            for ((plane, area), n) in self.planes.iter_mut().zip(&areas).zip([16, 8, 8]) {
                let stride = self.columns * n;
                for y in 0..n {
                    plane[(n / 2 + y) * stride + column * n..][..n]
                        .copy_from_slice(&area[at(0, y)..][..n]);
                }
            }
            let mut strength = self.strengths[segment][usize::from(small)];
            strength.inside |= !empty;
            self.row_strengths[column] = strength;
            self.edges.leave(column, &mut areas);
            if reader.is_past_end() || self.head.is_past_end() {
                return Err(damaged("the image data is cut off"));
            }
        }
        self.edges.end_row();
        self.parts[part] = reader;

        if self.filter {
            for (column, s) in self.row_strengths.iter().enumerate() {
                if s.limit == 0 {
                    continue;
                }
                let around = (column > 0, self.rows > 0);
                let simple = self.simple_filter;
                let [y, u, v] = &mut self.planes;
                let stride = self.columns * 16;
                filter::block::<16>(y, KEPT * stride + column * 16, stride, simple, around, s);
                if !simple {
                    let stride = self.columns * 8;
                    let pos = KEPT / 2 * stride + column * 8;
                    filter::block::<8>(u, pos, stride, false, around, s);
                    filter::block::<8>(v, pos, stride, false, around, s);
                }
            }
        }
        self.rows += 1;
        Ok(())
    }
}

#[inline(always)]
fn draw<const N: usize>(area: &mut [u8], mode: usize, around: (bool, bool)) {
    let mut guess = [0; 256];
    predict::<N>(area, mode, around, &mut guess);
    for (y, row) in guess.chunks_exact(N).take(N).enumerate() {
        area[at(0, y)..][..N].copy_from_slice(row);
    }
}

fn small_mode(head: &mut BitReader, p: &[u8; 9]) -> u8 {
    if !head.bit(p[0]) {
        0
    } else if !head.bit(p[1]) {
        1
    } else if !head.bit(p[2]) {
        2
    } else if !head.bit(p[3]) {
        if !head.bit(p[4]) {
            3
        } else {
            4 + u8::from(head.bit(p[5]))
        }
    } else if !head.bit(p[6]) {
        6
    } else if !head.bit(p[7]) {
        7
    } else {
        8 + u8::from(head.bit(p[8]))
    }
}

/// Fills a full row from colours of half the size, by mixing the four nearest
/// ones. `near` is the closer of the two rows.
#[inline(always)]
fn spread(near: &[u8], far: &[u8], out: &mut [u8]) {
    let width = out.len();
    let half = width.div_ceil(2);
    let (near, far) = (&near[..half], &far[..half]);
    let ends = |i: usize| ((3 * u16::from(near[i]) + u16::from(far[i]) + 2) >> 2) as u8;
    out[0] = ends(0);
    if width.is_multiple_of(2) {
        out[width - 1] = ends(half - 1);
    }
    let pairs = near.windows(2).zip(far.windows(2));
    for ((n, f), out) in pairs.zip(out[1..].chunks_exact_mut(2)) {
        let [a, b, c, d] = [n[0], n[1], f[0], f[1]].map(u16::from);
        let sum = a + b + c + d + 8;
        // Rounded in two steps, which other decoders do too.
        out[0] = ((((sum + 2 * (b + c)) >> 3) + a) >> 1) as u8;
        out[1] = ((((sum + 2 * (a + d)) >> 3) + b) >> 1) as u8;
    }
}

#[inline(always)]
fn to_rgb<const N: usize>(y: &[u8], u: &[u8], v: &[u8], out: &mut [u8]) {
    for (((p, &y), &u), &v) in out.chunks_exact_mut(N).zip(y).zip(u).zip(v) {
        let mul = |v: u8, by: i32| (i32::from(v) * by) >> 8;
        let y = mul(y, 19077);
        let rgb = [
            y + mul(v, 26149) - 14234,
            y - mul(u, 6419) - mul(v, 13320) + 8708,
            y + mul(u, 33050) - 17685,
        ];
        for (p, v) in p.iter_mut().zip(rgb) {
            *p = (v >> 6).clamp(0, 255) as u8;
        }
    }
}
