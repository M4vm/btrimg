//! The arithmetic coder of VP8, and the tree of codes for coefficients.

use super::tables::Probabilities;

/// Writes bits that each have a known chance of being zero.
pub(super) struct BitWriter {
    out: Vec<u8>,
    low: u32,
    range: u32,
    count: i32,
}

impl BitWriter {
    pub(super) fn new() -> Self {
        Self {
            out: Vec::new(),
            low: 0,
            range: 255,
            count: -24,
        }
    }

    /// `prob` is the chance out of 256 that `bit` is false.
    #[inline]
    pub(super) fn bit(&mut self, prob: u8, bit: bool) {
        let split = 1 + (((self.range - 1) * u32::from(prob)) >> 8);
        if bit {
            self.low += split;
            self.range -= split;
        } else {
            self.range = split;
        }
        let mut shift = self.range.leading_zeros() as i32 - 24;
        self.range <<= shift;
        self.count += shift;
        if self.count >= 0 {
            let offset = shift - self.count;
            if (self.low << (offset - 1)) & 0x8000_0000 != 0 {
                // Carry into what was written.
                for byte in self.out.iter_mut().rev() {
                    *byte = byte.wrapping_add(1);
                    if *byte != 0 {
                        break;
                    }
                }
            }
            self.out.push((self.low >> (24 - offset)) as u8);
            self.low = (self.low << offset) & 0xFF_FFFF;
            shift = self.count;
            self.count -= 8;
        }
        self.low <<= shift;
    }

    /// The lowest `n` bits of `value`, all as likely as not.
    pub(super) fn literal(&mut self, value: u32, n: u32) {
        for i in (0..n).rev() {
            self.bit(128, value >> i & 1 == 1);
        }
    }

    pub(super) fn finish(mut self) -> Vec<u8> {
        self.literal(0, 32);
        self.out
    }
}

/// The price of a zero bit for each probability, in 1/256 bit.
pub(super) fn prices() -> [u16; 256] {
    std::array::from_fn(|p| (-(p.max(1) as f64 / 256.0).log2() * 256.0).round() as u16)
}

pub(super) fn price(prices: &[u16; 256], prob: u8, bit: bool) -> u32 {
    let p = usize::from(prob);
    u32::from(prices[if bit { 256 - p.max(1) } else { p }])
}

/// The band of each coefficient. The last is never used.
pub(super) const BANDS: [usize; 17] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 0];

/// Levels from here on share a code, followed by eleven more bits.
const LARGE: usize = 67;

/// First level, and the probabilities of the bits added to it.
pub(super) const CATEGORIES: [(usize, &[u8]); 6] = [
    (5, &[159]),
    (7, &[165, 145]),
    (11, &[173, 148, 140]),
    (19, &[176, 155, 140, 135]),
    (35, &[180, 157, 141, 134, 130]),
    (
        LARGE,
        &[254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129],
    ),
];

pub(super) const MAX_LEVEL: i32 = 2047;

/// Where the bits of a coefficient go.
trait Sink {
    /// The band and context for the bits that follow.
    fn place(&mut self, _band: usize, _context: usize) {}
    /// A bit with an adaptive probability.
    fn adaptive(&mut self, place: usize, bit: bool);
    fn fixed(&mut self, prob: u8, bit: bool);
}

/// A level other than zero, without its sign, after the bit that says so.
#[inline]
fn level_bits(level: usize, sink: &mut impl Sink) {
    sink.adaptive(2, level > 1);
    if level == 1 {
        return;
    }
    sink.adaptive(3, level > 4);
    if level <= 4 {
        sink.adaptive(4, level > 2);
        if level > 2 {
            sink.adaptive(5, level == 4);
        }
        return;
    }
    let category = match level {
        5..=6 => 0,
        7..=10 => 1,
        11..=18 => 2,
        19..=34 => 3,
        35..=66 => 4,
        _ => 5,
    };
    sink.adaptive(6, category > 1);
    if category > 1 {
        sink.adaptive(8, category > 3);
        sink.adaptive(9 + usize::from(category > 3), category % 2 == 1);
    } else {
        sink.adaptive(7, category == 1);
    }
    let (first, probs) = CATEGORIES[category];
    for (i, &p) in probs.iter().rev().enumerate().rev() {
        sink.fixed(p, (level - first) >> i & 1 == 1);
    }
}

/// How often each adaptive bit was zero and one.
pub(super) type Counts = [[[[[u32; 2]; 11]; 3]; 8]; 4];

struct Count<'a>(&'a mut [[[[u32; 2]; 11]; 3]; 8], usize, usize);

impl Sink for Count<'_> {
    #[inline]
    fn place(&mut self, band: usize, context: usize) {
        (self.1, self.2) = (band, context);
    }
    #[inline]
    fn adaptive(&mut self, place: usize, bit: bool) {
        self.0[self.1][self.2][place][usize::from(bit)] += 1;
    }
    #[inline]
    fn fixed(&mut self, _: u8, _: bool) {}
}

struct Write<'a>(&'a mut BitWriter, &'a [[[u8; 11]; 3]; 8], &'a [u8; 11]);

impl Sink for Write<'_> {
    #[inline]
    fn place(&mut self, band: usize, context: usize) {
        self.2 = &self.1[band][context];
    }
    #[inline]
    fn adaptive(&mut self, place: usize, bit: bool) {
        self.0.bit(self.2[place], bit);
    }
    #[inline]
    fn fixed(&mut self, prob: u8, bit: bool) {
        self.0.bit(prob, bit);
    }
}

struct Price<'a>(&'a [u16; 256], &'a [u8; 11], u32);

impl Sink for Price<'_> {
    fn adaptive(&mut self, place: usize, bit: bool) {
        self.2 += price(self.0, self.1[place], bit);
    }
    fn fixed(&mut self, prob: u8, bit: bool) {
        self.2 += price(self.0, prob, bit);
    }
}

/// Goes through the bits of a block. `levels` are in zigzag order and end with
/// the last that is not zero.
#[inline]
fn walk(levels: &[i16], first: usize, mut context: usize, sink: &mut impl Sink) {
    let mut after_zero = false;
    for (i, &level) in levels.iter().enumerate().skip(first) {
        let size = usize::from(level.unsigned_abs());
        sink.place(BANDS[i], context);
        if !after_zero {
            sink.adaptive(0, true);
        }
        sink.adaptive(1, size > 0);
        if size > 0 {
            level_bits(size, sink);
            sink.fixed(128, level < 0);
        }
        after_zero = size == 0;
        context = size.min(2);
    }
    let end = levels.len().max(first);
    if end < 16 {
        sink.place(BANDS[end], context);
        sink.adaptive(0, false);
    }
}

pub(super) fn count_block(
    counts: &mut [[[[u32; 2]; 11]; 3]; 8],
    levels: &[i16],
    first: usize,
    context: usize,
) {
    walk(levels, first, context, &mut Count(counts, 0, 0));
}

pub(super) fn write_block(
    writer: &mut BitWriter,
    probs: &[[[u8; 11]; 3]; 8],
    levels: &[i16],
    first: usize,
    context: usize,
) {
    let sink = &mut Write(writer, probs, &probs[0][0]);
    walk(levels, first, context, sink);
}

/// Prices of all levels for one kind of block, by band and context.
pub(super) struct BlockPrices {
    /// That the block ends here, and that it does not. Not needed after a zero.
    pub end: [[u16; 3]; 8],
    pub more: [[u16; 3]; 8],
    /// Large ones need `large` on top.
    level: [[[u16; LARGE + 1]; 3]; 8],
}

impl BlockPrices {
    #[inline(always)]
    pub(super) fn level(&self, band: usize, context: usize, level: usize, large: &[u16]) -> u32 {
        if level < LARGE {
            u32::from(self.level[band][context][level])
        } else {
            u32::from(self.level[band][context][LARGE]) + u32::from(large[level - LARGE])
        }
    }
}

/// The part of the price of large levels that never changes.
pub(super) fn large_prices(prices: &[u16; 256]) -> Vec<u16> {
    (LARGE..=MAX_LEVEL as usize)
        .map(|level| {
            let mut sum = 0;
            let bits = CATEGORIES[5].1.iter().rev().enumerate();
            for (i, &p) in bits {
                sum += price(prices, p, (level - LARGE) >> i & 1 == 1);
            }
            sum as u16
        })
        .collect()
}

pub(super) fn block_prices(prices: &[u16; 256], probs: &Probabilities) -> Vec<BlockPrices> {
    probs
        .iter()
        .map(|probs| {
            let mut out = BlockPrices {
                end: [[0; 3]; 8],
                more: [[0; 3]; 8],
                level: [[[0; LARGE + 1]; 3]; 8],
            };
            for (band, probs) in probs.iter().enumerate() {
                for (context, probs) in probs.iter().enumerate() {
                    out.end[band][context] = price(prices, probs[0], false) as u16;
                    out.more[band][context] = price(prices, probs[0], true) as u16;
                    let levels = &mut out.level[band][context];
                    levels[0] = price(prices, probs[1], false) as u16;
                    for (level, out) in levels.iter_mut().enumerate().skip(1) {
                        let mut sink = Price(prices, probs, 256 + price(prices, probs[1], true));
                        level_bits(level, &mut sink);
                        if level == LARGE {
                            let fixed = CATEGORIES[5].1.iter().map(|&p| price(prices, p, false));
                            sink.2 -= fixed.sum::<u32>();
                        }
                        *out = sink.2 as u16;
                    }
                }
            }
            out
        })
        .collect()
}
