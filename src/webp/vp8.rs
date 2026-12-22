//! A lossy encoder for single VP8 key frames, which is what a lossy WebP is.
//!
//! It takes the picture in strips of 16 rows and keeps only the last row of
//! what a decoder would make of it. The choices are kept until the end in a
//! compact form, as the best probabilities are known only then and come first
//! in the file.

use super::bits::{
    block_prices, count_block, large_prices, price, prices, write_block, BitWriter, BlockPrices,
    Counts,
};
use super::predict::{at, predict, predict_small, Edges, AVERAGE, DOWN, GRADIENT, RIGHT, STRIDE};
use super::tables::{
    Probabilities, AC_STEPS, BLOCK_MODES, DC_STEPS, DEFAULT_TOKENS, TOKEN_UPDATES,
};
use super::transform::{
    add_inverse, detail, forward, forward_averages, inverse_averages, quantise, Block, Cost, Steps,
};

/// Kinds of blocks, which have their own probabilities.
pub(super) const REST: usize = 0;
pub(super) const AVERAGES: usize = 1;
pub(super) const COLOUR: usize = 2;
pub(super) const WHOLE: usize = 3;

/// The largest side the format can store.
pub(super) const MAX_SIDE: usize = 16383;

/// The format limits the first part of a frame to this many bytes.
const HEAD_ROOM: usize = 1 << 19;
/// For modes, in bits. The rest is for the probabilities and safety.
const MODE_ROOM: u64 = 3_900_000;

/// Which probabilities are not the ones a decoder starts with.
type Replaced = [[[[bool; 11]; 3]; 8]; 4];

/// Marks a macroblock whose 4x4 blocks are predicted one by one.
const SMALL: usize = 4;

/// Bits that write a mode: a fixed probability and the bit for each.
type Path = &'static [(u8, bool)];
const LUMA_PATHS: [Path; 5] = [
    &[(145, true), (156, false), (163, false)],
    &[(145, true), (156, false), (163, true)],
    &[(145, true), (156, true), (128, false)],
    &[(145, true), (156, true), (128, true)],
    &[(145, false)],
];
const COLOUR_PATHS: [Path; 4] = [
    &[(142, false)],
    &[(142, true), (114, false)],
    &[(142, true), (114, true), (183, false)],
    &[(142, true), (114, true), (183, true)],
];
/// The same for small blocks, with places in [`BLOCK_MODES`].
const SMALL_PATHS: [&[(usize, bool)]; 10] = [
    &[(0, false)],
    &[(0, true), (1, false)],
    &[(0, true), (1, true), (2, false)],
    &[(0, true), (1, true), (2, true), (3, false), (4, false)],
    &[
        (0, true),
        (1, true),
        (2, true),
        (3, false),
        (4, true),
        (5, false),
    ],
    &[
        (0, true),
        (1, true),
        (2, true),
        (3, false),
        (4, true),
        (5, true),
    ],
    &[(0, true), (1, true), (2, true), (3, true), (6, false)],
    &[
        (0, true),
        (1, true),
        (2, true),
        (3, true),
        (6, true),
        (7, false),
    ],
    &[
        (0, true),
        (1, true),
        (2, true),
        (3, true),
        (6, true),
        (7, true),
        (8, false),
    ],
    &[
        (0, true),
        (1, true),
        (2, true),
        (3, true),
        (6, true),
        (7, true),
        (8, true),
    ],
];
/// What a neighbour sees of a whole macroblock with each mode.
pub(super) const AS_SMALL: [u8; 4] = [0, 2, 3, 1];

/// One strip of the picture: 16 rows of luma and 8 of each colour. The widths
/// are rounded up to whole macroblocks.
pub(super) struct Strip<'a> {
    pub y: &'a [u8],
    pub u: &'a [u8],
    pub v: &'a [u8],
}

/// Whether the blocks at an edge had anything in them: four of luma, two of
/// each colour and the averages.
pub(super) type Filled = [bool; 9];

pub(super) struct Encoder {
    width: usize,
    height: usize,
    columns: usize,
    row: usize,
    /// From smooth to busy.
    classes: [Class; 4],
    class: Class,
    class_counts: [u32; 4],
    prices: [u16; 256],
    large: Vec<u16>,
    block_prices: Vec<BlockPrices>,
    small_prices: Box<[[[u16; 10]; 10]; 10]>,
    counts: Box<Counts>,
    skipped: u32,
    /// About how much the modes take so far.
    mode_bits: u64,
    edges: Edges,
    above_modes: Vec<u8>,
    above_filled: Vec<Filled>,
    /// All choices so far.
    record: Vec<u8>,
}

/// How coarsely to store a macroblock. Errors are easy to see where there is
/// little else, so smooth ones get finer steps.
#[derive(Clone, Copy)]
struct Class {
    number: usize,
    quality_index: usize,
    luma: Steps,
    averages: Steps,
    colour: Steps,
    /// The price of a bit in squared error of pixels.
    lambda: f32,
    /// The same against [`detail`].
    detail_lambda: f32,
}

impl Class {
    fn new(number: usize, quality_index: usize) -> Self {
        let dc = i32::from(DC_STEPS[quality_index]);
        let ac = i32::from(AC_STEPS[quality_index]);
        let step = ac as f32;
        Self {
            number,
            quality_index,
            luma: Steps::new(dc, ac),
            averages: Steps::new(dc * 2, (ac * 155 / 100).max(8)),
            colour: Steps::new(dc.min(132), ac),
            lambda: 0.018 * step * step / 256.0,
            detail_lambda: 0.25 * step / 256.0,
        }
    }
}

/// The class for the 16x16 pixels at the start of `source`, by how much its
/// 4x4 blocks vary inside.
#[inline(always)]
fn classify(source: &[u8], stride: usize) -> usize {
    let mut busy = [0f32; 16];
    for (i, out) in busy.iter_mut().enumerate() {
        let from = i / 4 * 4 * stride + i % 4 * 4;
        let (mut sum, mut squares) = (0u32, 0u32);
        for y in 0..4 {
            for &p in &source[from + y * stride..][..4] {
                sum += u32::from(p);
                squares += u32::from(p) * u32::from(p);
            }
        }
        *out = (squares * 16 - sum * sum) as f32 / 256.0;
    }
    // The geometric mean, so that a single edge does not make it busy.
    let mean = busy.iter().map(|v| (v + 1.0).log2()).sum::<f32>() / 16.0;
    let limits = [1.5, 4.0, 7.0];
    limits.iter().filter(|&&limit| mean > limit).count()
}

struct Luma {
    mode: usize,
    small: [u8; 16],
    /// The price of `small`.
    small_bits: f32,
    averages: Block,
    blocks: [Block; 16],
    score: f32,
}

fn mode_price(prices: &[u16; 256], path: Path) -> f32 {
    path.iter().map(|&(p, b)| price(prices, p, b)).sum::<u32>() as f32
}

#[inline(always)]
fn difference(
    source: &[u8],
    pos: usize,
    stride: usize,
    guess: &[u8],
    from: usize,
    by: usize,
) -> [i16; 16] {
    let mut out = [0; 16];
    for y in 0..4 {
        let (s, g) = (
            &source[pos + y * stride..][..4],
            &guess[from + y * by..][..4],
        );
        for x in 0..4 {
            out[y * 4 + x] = i16::from(s[x]) - i16::from(g[x]);
        }
    }
    out
}

const NOTHING: Block = Block {
    levels: [0; 16],
    end: 0,
    coefficients: [0; 16],
};

/// The quality scale of libwebp, so that numbers mean about the same.
fn quality_index(quality: u8) -> usize {
    let q = f64::from(quality) / 100.0;
    let linear = if q < 0.75 {
        q * 2.0 / 3.0
    } else {
        2.0 * q - 1.0
    };
    (127.0 * (1.0 - linear.cbrt())).round() as usize
}

impl Encoder {
    /// Both sides have to be from 1 to [`MAX_SIDE`].
    pub(super) fn new(width: usize, height: usize, quality: u8) -> Self {
        let base = quality_index(quality) as f32 * 0.94;
        // Found by comparing size, PSNR and SSIM on photos, as are the other weights.
        let scales: [f32; 4] = [0.5, 0.75, 1.0, 1.2];
        let classes =
            std::array::from_fn(|i| Class::new(i, ((base * scales[i]).round() as usize).min(127)));
        let columns = width.div_ceil(16);
        let prices = prices();
        let mut small_prices = Box::new([[[0; 10]; 10]; 10]);
        for (prices_a, probs) in small_prices.iter_mut().zip(&BLOCK_MODES) {
            for (prices_l, probs) in prices_a.iter_mut().zip(probs) {
                for (out, path) in prices_l.iter_mut().zip(SMALL_PATHS) {
                    let bits = path.iter().map(|&(i, b)| price(&prices, probs[i], b));
                    *out = bits.sum::<u32>() as u16;
                }
            }
        }
        Self {
            width,
            height,
            columns,
            row: 0,
            classes,
            class: classes[0],
            class_counts: [0; 4],
            large: large_prices(&prices),
            block_prices: block_prices(&prices, &DEFAULT_TOKENS),
            prices,
            small_prices,
            counts: Box::new([[[[[0; 2]; 11]; 3]; 8]; 4]),
            skipped: 0,
            mode_bits: 0,
            edges: Edges::new(columns),
            above_modes: vec![0; columns * 4],
            above_filled: vec![[false; 9]; columns],
            record: Vec::new(),
        }
    }

    /// Takes the next 16 rows. Rows below the picture have to repeat the last.
    pub(super) fn push(&mut self, strip: Strip) {
        #[cfg(target_arch = "x86_64")]
        {
            // The same safe code, but the compiler may vectorise it with AVX2.
            #[target_feature(enable = "avx2")]
            fn avx2(encoder: &mut Encoder, strip: Strip) {
                encoder.push_any(strip);
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 support was just checked.
                return unsafe { avx2(self, strip) };
            }
        }
        self.push_any(strip);
    }

    #[inline(always)]
    fn push_any(&mut self, strip: Strip) {
        let mut areas = self.edges.start_row(self.row == 0);
        let mut left_modes = [0u8; 4];
        let mut left_filled = [false; 9];
        for column in 0..self.columns {
            self.edges.enter(column, &mut areas);
            let edges = (column > 0, self.row > 0);
            let mut above_modes = [0; 4];
            above_modes.copy_from_slice(&self.above_modes[column * 4..][..4]);
            let above_filled = self.above_filled[column];

            let source = &strip.y[column * 16..];
            let stride = self.columns * 16;
            self.class = self.classes[classify(source, stride)];
            let whole = self.whole(
                source,
                stride,
                &areas[0],
                edges,
                &above_filled,
                &left_filled,
            );
            let mut area = areas[0];
            let small = self.small(
                source,
                stride,
                &mut area,
                (&above_modes, &left_modes),
                (&above_filled, &left_filled),
                whole.score,
            );
            let luma = match small {
                Some(small) => {
                    areas[0] = area;
                    small
                }
                None => {
                    self.draw_whole(&whole, &mut areas[0], edges);
                    whole
                }
            };
            let [_, u, v] = &mut areas;
            let sources = [&strip.u[column * 8..], &strip.v[column * 8..]];
            let (colour_mode, colour) =
                self.colour(sources, [u, v], edges, &above_filled, &left_filled);

            self.store(column, &luma, colour_mode, &colour, &mut left_filled);
            if luma.mode == SMALL {
                for i in 0..4 {
                    left_modes[i] = luma.small[i * 4 + 3];
                    self.above_modes[column * 4 + i] = luma.small[12 + i];
                }
            } else {
                left_modes = [AS_SMALL[luma.mode]; 4];
                self.above_modes[column * 4..][..4].copy_from_slice(&left_modes);
            }
            self.edges.leave(column, &mut areas);
        }
        self.edges.end_row();
        self.row += 1;
        self.block_prices = block_prices(&self.prices, &self.best_probabilities().0);
    }

    #[inline(always)]
    fn block(
        &self,
        d: &[i16; 16],
        steps: &Steps,
        kind: usize,
        context: usize,
        weight: f32,
    ) -> (Block, Cost) {
        // The transform makes everything twice as large, so errors four times.
        let (block, mut cost) = quantise(
            d,
            steps,
            usize::from(kind == REST),
            context,
            self.class.lambda * weight,
            &self.block_prices[kind],
            &self.large,
        );
        cost.error /= weight;
        (block, cost)
    }

    /// The best way to predict all of a macroblock at once.
    #[inline(always)]
    fn whole(
        &self,
        source: &[u8],
        stride: usize,
        area: &[u8],
        edges: (bool, bool),
        above: &Filled,
        left: &Filled,
    ) -> Luma {
        let mut best = (f32::INFINITY, 0);
        let mut guess = [0; 256];
        let mut guesses = [[0u8; 256]; 4];
        for mode in [AVERAGE, DOWN, RIGHT, GRADIENT] {
            predict::<16>(area, mode, edges, &mut guess);
            let mut sum = 0;
            for i in 0..16 {
                let (x, y) = (i % 4 * 4, i / 4 * 4);
                sum += detail(&difference(
                    source,
                    y * stride + x,
                    stride,
                    &guess,
                    y * 16 + x,
                    16,
                ));
            }
            let bits = mode_price(&self.prices, LUMA_PATHS[mode]);
            let score = sum as f32 / 2.0 + bits * self.class.detail_lambda;
            if score < best.0 {
                best = (score, mode);
            }
            guesses[mode] = guess;
        }
        let mode = best.1;
        let guess = &guesses[mode];
        let mut averages = [0; 16];
        let mut luma = Luma {
            mode,
            small: [0; 16],
            small_bits: 0.0,
            averages: NOTHING,
            blocks: [NOTHING; 16],
            score: 0.0,
        };
        let mut total = Cost {
            error: 0.0,
            bits: mode_price(&self.prices, LUMA_PATHS[mode]),
        };
        let mut filled = (edge(above), edge(left));
        for i in 0..16 {
            let (x, y) = (i % 4, i / 4);
            let d = difference(
                source,
                y * 4 * stride + x * 4,
                stride,
                guess,
                y * 64 + x * 4,
                16,
            );
            let c = forward(&d);
            averages[i] = c[0];
            let context = usize::from(filled.0[x]) + usize::from(filled.1[y]);
            let (block, cost) = self.block(&c, &self.class.luma, REST, context, 4.0);
            let any = block.end > 0;
            (filled.0[x], filled.1[y]) = (any, any);
            luma.blocks[i] = block;
            total.error += cost.error;
            total.bits += cost.bits;
        }
        let context = usize::from(above[8]) + usize::from(left[8]);
        let c = forward_averages(&averages);
        let (block, cost) = self.block(&c, &self.class.averages, AVERAGES, context, 16.0);
        luma.averages = block;
        total.error += cost.error;
        total.bits += cost.bits;
        luma.score = total.error + total.bits * self.class.lambda;
        luma
    }

    #[inline(always)]
    fn draw_whole(&self, luma: &Luma, area: &mut [u8], edges: (bool, bool)) {
        let mut guess = [0; 256];
        predict::<16>(area, luma.mode, edges, &mut guess);
        for (y, row) in guess.chunks_exact(16).enumerate() {
            area[at(0, y)..][..16].copy_from_slice(row);
        }
        let averages = inverse_averages(&luma.averages.coefficients);
        for (i, block) in luma.blocks.iter().enumerate() {
            let mut c = block.coefficients;
            c[0] = averages[i];
            add_inverse(&c, area, at(i % 4 * 4, i / 4 * 4), STRIDE);
        }
    }

    /// The best way to predict each 4x4 block, or `None` if that costs more than
    /// `limit`. Draws the result into `area`.
    #[inline(always)]
    fn small(
        &self,
        source: &[u8],
        stride: usize,
        area: &mut [u8],
        (above_modes, left_modes): (&[u8; 4], &[u8; 4]),
        (above, left): (&Filled, &Filled),
        limit: f32,
    ) -> Option<Luma> {
        // Large pictures have to share the room for modes.
        let rows = self.height.div_ceil(16) as u64;
        if self.mode_bits > MODE_ROOM * self.row as u64 / rows + MODE_ROOM / 32 {
            return None;
        }
        let mut luma = Luma {
            mode: SMALL,
            small: [0; 16],
            small_bits: 0.0,
            averages: NOTHING,
            blocks: [NOTHING; 16],
            score: mode_price(&self.prices, LUMA_PATHS[SMALL]) * self.class.lambda,
        };
        let mut filled = (edge(above), edge(left));
        let (mut above_modes, mut left_modes) = (*above_modes, *left_modes);
        for i in 0..16 {
            let (x, y) = (i % 4, i / 4);
            let pos = at(x * 4, y * 4);
            let from = y * 4 * stride + x * 4;
            let guesses = predict_small(area, pos);
            let prices =
                &self.small_prices[usize::from(above_modes[x])][usize::from(left_modes[y])];
            // Look closer at the two most promising ones.
            let mut top = [(f32::INFINITY, 0); 2];
            for (mode, guess) in guesses.iter().enumerate() {
                let sum = detail(&difference(source, from, stride, guess, 0, 4));
                let score = sum as f32 / 2.0 + f32::from(prices[mode]) * self.class.detail_lambda;
                if score < top[0].0 {
                    top = [(score, mode), top[0]];
                } else if score < top[1].0 {
                    top[1] = (score, mode);
                }
            }
            let context = usize::from(filled.0[x]) + usize::from(filled.1[y]);
            let mut best = (f32::INFINITY, 0, NOTHING);
            for (sum, mode) in top {
                if sum > top[0].0 * 1.3 {
                    break;
                }
                let c = forward(&difference(source, from, stride, &guesses[mode], 0, 4));
                let (block, cost) = self.block(&c, &self.class.luma, WHOLE, context, 4.0);
                let bits = cost.bits + f32::from(prices[mode]);
                let score = cost.error + bits * self.class.lambda;
                if score < best.0 {
                    best = (score, mode, block);
                }
            }
            let (score, mode, block) = best;
            luma.score += score;
            if luma.score >= limit {
                return None;
            }
            for (y, row) in guesses[mode].chunks_exact(4).enumerate() {
                area[pos + y * STRIDE..][..4].copy_from_slice(row);
            }
            if block.end > 0 {
                add_inverse(&block.coefficients, area, pos, STRIDE);
            }
            let any = block.end > 0;
            (filled.0[x], filled.1[y]) = (any, any);
            (above_modes[x], left_modes[y]) = (mode as u8, mode as u8);
            luma.small[i] = mode as u8;
            luma.small_bits += f32::from(prices[mode]);
            luma.blocks[i] = block;
        }
        Some(luma)
    }

    /// Both colours, which share a mode. Draws the result.
    #[inline(always)]
    fn colour(
        &self,
        sources: [&[u8]; 2],
        areas: [&mut [u8; STRIDE * 17]; 2],
        edges: (bool, bool),
        above: &Filled,
        left: &Filled,
    ) -> (usize, [Block; 8]) {
        let stride = self.columns * 8;
        let mut guesses = [[[0u8; 64]; 2]; 4];
        let mut order = [(0.0, 0); 4];
        for mode in [AVERAGE, DOWN, RIGHT, GRADIENT] {
            let mut sum = 0;
            for c in 0..2 {
                let guess = &mut guesses[mode][c];
                predict::<8>(&areas[c][..], mode, edges, guess);
                for i in 0..4 {
                    let (x, y) = (i % 2 * 4, i / 2 * 4);
                    let from = y * stride + x;
                    sum += detail(&difference(sources[c], from, stride, guess, y * 8 + x, 8));
                }
            }
            let bits = mode_price(&self.prices, COLOUR_PATHS[mode]);
            order[mode] = (sum as f32 / 2.0 + bits * self.class.detail_lambda, mode);
        }
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut best = (f32::INFINITY, 0, [NOTHING; 8]);
        for (_, mode) in &order[..2] {
            let mut blocks = [NOTHING; 8];
            let mut score = mode_price(&self.prices, COLOUR_PATHS[*mode]) * self.class.lambda;
            for c in 0..2 {
                let mut filled = (
                    [above[4 + c * 2], above[5 + c * 2]],
                    [left[4 + c * 2], left[5 + c * 2]],
                );
                for i in 0..4 {
                    let (x, y) = (i % 2, i / 2);
                    let from = y * 4 * stride + x * 4;
                    let guess = &guesses[*mode][c];
                    let d = difference(sources[c], from, stride, guess, y * 32 + x * 4, 8);
                    let context = usize::from(filled.0[x]) + usize::from(filled.1[y]);
                    let (block, cost) =
                        self.block(&forward(&d), &self.class.colour, COLOUR, context, 4.0);
                    let any = block.end > 0;
                    (filled.0[x], filled.1[y]) = (any, any);
                    blocks[c * 4 + i] = block;
                    score += cost.error + cost.bits * self.class.lambda;
                }
            }
            if score < best.0 {
                best = (score, *mode, blocks);
            }
        }
        let (_, mode, blocks) = best;
        for c in 0..2 {
            for (y, row) in guesses[mode][c].chunks_exact(8).enumerate() {
                areas[c][at(0, y)..][..8].copy_from_slice(row);
            }
            for i in 0..4 {
                let block = &blocks[c * 4 + i];
                if block.end > 0 {
                    let pos = at(i % 2 * 4, i / 2 * 4);
                    add_inverse(&block.coefficients, &mut areas[c][..], pos, STRIDE);
                }
            }
        }
        (mode, blocks)
    }

    /// Notes down a finished macroblock.
    fn store(
        &mut self,
        column: usize,
        luma: &Luma,
        colour_mode: usize,
        colour: &[Block; 8],
        left: &mut Filled,
    ) {
        let small = luma.mode == SMALL;
        let blocks = || luma.blocks.iter().chain(colour);
        let empty = (small || luma.averages.end == 0) && blocks().all(|b| b.end == 0);
        self.record.push(
            (luma.mode | colour_mode << 3 | usize::from(empty) << 5 | self.class.number << 6) as u8,
        );
        self.class_counts[self.class.number] += 1;
        let paths = [LUMA_PATHS[luma.mode], COLOUR_PATHS[colour_mode]];
        let modes = paths.map(|path| mode_price(&self.prices, path) as u64);
        self.mode_bits += (modes[0] + modes[1] + luma.small_bits as u64) / 256 + 2;
        if small {
            for pair in luma.small.chunks_exact(2) {
                self.record.push(pair[0] | pair[1] << 4);
            }
        }
        if empty {
            self.skipped += 1;
        } else {
            let mut put = |block: &Block, first: usize| {
                self.record.push(block.end as u8);
                for &level in &block.levels[first.min(block.end)..block.end] {
                    match i8::try_from(level) {
                        Ok(level) if level != i8::MIN => self.record.push(level as u8),
                        _ => {
                            self.record.push(i8::MIN as u8);
                            self.record.extend(level.to_le_bytes());
                        }
                    }
                }
            };
            if !small {
                put(&luma.averages, 0);
            }
            luma.blocks.iter().for_each(|b| put(b, usize::from(!small)));
            colour.iter().for_each(|b| put(b, 0));
        }
        let above = &mut self.above_filled[column];
        let counts = &mut self.counts;
        each_block(small, empty, above, left, |kind, i, context| {
            let block = match kind {
                AVERAGES => &luma.averages,
                COLOUR => &colour[i],
                _ => &luma.blocks[i],
            };
            let first = usize::from(kind == REST);
            count_block(
                &mut counts[kind],
                &block.levels[..block.end],
                first,
                context,
            );
            block.end > 0
        });
    }

    /// Probabilities that make the file smallest, and which ones to replace.
    fn best_probabilities(&self) -> (Probabilities, Box<Replaced>) {
        let mut best = DEFAULT_TOKENS;
        let mut replaced = Box::new([[[[false; 11]; 3]; 8]; 4]);
        for kind in 0..4 {
            for band in 0..8 {
                for context in 0..3 {
                    for i in 0..11 {
                        let [zeros, ones] = self.counts[kind][band][context][i];
                        let total = u64::from(zeros) + u64::from(ones);
                        if total == 0 {
                            continue;
                        }
                        let prob = ((u64::from(zeros) * 256 + total / 2) / total).clamp(1, 255);
                        let prob = prob as u8;
                        let cost = |p: u8| {
                            u64::from(zeros) * u64::from(price(&self.prices, p, false))
                                + u64::from(ones) * u64::from(price(&self.prices, p, true))
                        };
                        let update = TOKEN_UPDATES[kind][band][context][i];
                        let old = &mut best[kind][band][context][i];
                        let keep = cost(*old) + u64::from(price(&self.prices, update, false));
                        let replace =
                            cost(prob) + u64::from(price(&self.prices, update, true)) + 8 * 256;
                        if replace < keep {
                            *old = prob;
                            replaced[kind][band][context][i] = true;
                        }
                    }
                }
            }
        }
        (best, replaced)
    }

    /// The finished frame, or `None` if it does not fit the format.
    pub(super) fn finish(self) -> Option<Vec<u8>> {
        let (probs, replaced) = self.best_probabilities();
        let mut head = BitWriter::new();
        // Colour space and clamping.
        head.literal(0, 2);
        // There are classes, with a map and complete values for each.
        head.literal(0b1111, 4);
        for class in &self.classes {
            head.literal(1, 1);
            head.literal((class.quality_index as u32) << 1, 8);
        }
        for class in &self.classes {
            let strength = f32::from(AC_STEPS[class.quality_index]) * 0.2;
            head.literal(1, 1);
            head.literal((strength.round() as u32).min(63) << 1, 7);
        }
        let n = self.class_counts;
        let share = |a: u32, b: u32| {
            let (a, b) = (u64::from(a), u64::from(b));
            ((a * 256 + (a + b) / 2) / (a + b).max(1)).clamp(1, 255) as u8
        };
        let class_probs = [
            share(n[0] + n[1], n[2] + n[3]),
            share(n[0], n[1]),
            share(n[2], n[3]),
        ];
        for p in class_probs {
            head.literal(1, 1);
            head.literal(p.into(), 8);
        }
        // The normal filter. Its general strength is not used, but zero would turn
        // it off.
        head.literal(1, 1 + 6);
        // Sharpness, no filter changes, one part for the coefficients.
        head.literal(0, 3 + 1 + 2);
        head.literal(self.classes[2].quality_index as u32, 7);
        // No changes for other kinds of steps, nothing to refresh.
        head.literal(0, 5 + 1);
        for kind in 0..4 {
            for band in 0..8 {
                for context in 0..3 {
                    for i in 0..11 {
                        let new = replaced[kind][band][context][i];
                        head.bit(TOKEN_UPDATES[kind][band][context][i], new);
                        if new {
                            head.literal(probs[kind][band][context][i].into(), 8);
                        }
                    }
                }
            }
        }
        let macroblocks = (self.columns * self.row) as u32;
        let full = u64::from(macroblocks - self.skipped);
        let full_prob = (full * 256 / u64::from(macroblocks)).clamp(1, 255) as u8;
        head.literal(1, 1);
        head.literal(full_prob.into(), 8);

        let mut body = BitWriter::new();
        let mut record = &self.record[..];
        let mut next = || {
            let (&byte, rest) = record.split_first().expect("the record is complete");
            record = rest;
            byte
        };
        let mut above_modes = vec![0u8; self.columns * 4];
        let mut above_filled = vec![[false; 9]; self.columns];
        for _ in 0..self.row {
            let mut left_modes = [0u8; 4];
            let mut left_filled = [false; 9];
            for column in 0..self.columns {
                let tag = usize::from(next());
                let (mode, colour_mode, empty) = (tag & 7, tag >> 3 & 3, tag >> 5 & 1 == 1);
                let class = tag >> 6;
                head.bit(class_probs[0], class > 1);
                head.bit(class_probs[1 + class / 2], class % 2 == 1);
                head.bit(full_prob, empty);
                for &(p, b) in LUMA_PATHS[mode] {
                    head.bit(p, b);
                }
                let above = &mut above_modes[column * 4..][..4];
                if mode == SMALL {
                    let mut pair = 0;
                    for i in 0..16 {
                        pair = if i % 2 == 0 { next() } else { pair >> 4 };
                        let small = pair & 15;
                        let (a, l) = (&mut above[i % 4], &mut left_modes[i / 4]);
                        let probs = &BLOCK_MODES[usize::from(*a)][usize::from(*l)];
                        for &(place, b) in SMALL_PATHS[usize::from(small)] {
                            head.bit(probs[place], b);
                        }
                        (*a, *l) = (small, small);
                    }
                } else {
                    left_modes = [AS_SMALL[mode]; 4];
                    above.copy_from_slice(&left_modes);
                }
                for &(p, b) in COLOUR_PATHS[colour_mode] {
                    head.bit(p, b);
                }
                let above = &mut above_filled[column];
                each_block(
                    mode == SMALL,
                    empty,
                    above,
                    &mut left_filled,
                    |kind, _, context| {
                        let first = usize::from(kind == REST);
                        let end = usize::from(next());
                        let mut levels = [0; 16];
                        for level in &mut levels[first.min(end)..end] {
                            let byte = next() as i8;
                            *level = if byte == i8::MIN {
                                i16::from_le_bytes([next(), next()])
                            } else {
                                byte.into()
                            };
                        }
                        write_block(&mut body, &probs[kind], &levels[..end], first, context);
                        end > 0
                    },
                );
            }
        }

        let (head, body) = (head.finish(), body.finish());
        if head.len() >= HEAD_ROOM {
            return None;
        }
        // A key frame, to be shown, with the length of its first part.
        let tag = 1 << 4 | (head.len() as u32) << 5;
        let mut out = Vec::with_capacity(10 + head.len() + body.len());
        out.extend(&tag.to_le_bytes()[..3]);
        out.extend([0x9D, 0x01, 0x2A]);
        out.extend((self.width as u16).to_le_bytes());
        out.extend((self.height as u16).to_le_bytes());
        out.extend(head);
        out.extend(body);
        Some(out)
    }
}

fn edge(filled: &Filled) -> [bool; 4] {
    [filled[0], filled[1], filled[2], filled[3]]
}

/// Calls `f` with the kind, number and context of each block of a macroblock in
/// the order they are stored. It says whether there is anything in the block.
fn each_block(
    small: bool,
    empty: bool,
    above: &mut Filled,
    left: &mut Filled,
    mut f: impl FnMut(usize, usize, usize) -> bool,
) {
    if empty {
        above[..8].fill(false);
        left[..8].fill(false);
        if !small {
            (above[8], left[8]) = (false, false);
        }
        return;
    }
    let mut visit = |kind, i, a: usize, l: usize| {
        let context = usize::from(above[a]) + usize::from(left[l]);
        let any = f(kind, i, context);
        (above[a], left[l]) = (any, any);
    };
    if !small {
        visit(AVERAGES, 0, 8, 8);
    }
    for i in 0..16 {
        visit(if small { WHOLE } else { REST }, i, i % 4, i / 4);
    }
    for i in 0..8 {
        let c = 4 + i / 4 * 2;
        visit(COLOUR, i, c + i % 2, c + i % 4 / 2);
    }
}
