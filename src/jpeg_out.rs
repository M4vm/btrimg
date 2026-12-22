//! A baseline JPEG encoder that takes rows.
//!
//! Blocks are transformed and quantised in pairs, which is what fits in the
//! registers of AVX2.

use std::io::Write;

use crate::metadata::Metadata;
use crate::row::{PixelFormat, RowSource};
use crate::{Error, Result};

/// Whether JPEG output of this quality stores colour at half size.
pub(crate) fn halves_chroma(quality: u8) -> bool {
    quality < 90
}

/// Converts to full-range JPEG YCbCr.
#[inline(always)]
pub(crate) fn rgb_to_ycbcr([r, g, b]: [u8; 3]) -> [u8; 3] {
    // The JFIF formulas, scaled by 2^16.
    let (r, g, b) = (i32::from(r), i32::from(g), i32::from(b));
    let y = 19595 * r + 38470 * g + 7471 * b;
    let cb = -11059 * r - 21709 * g + 32768 * b + (128 << 16);
    let cr = 32768 * r - 27439 * g - 5329 * b + (128 << 16);
    // The colours round down when in the middle, so that they cannot reach 256.
    [y + 1, cb, cr].map(|v| ((v + 0x7FFF) >> 16) as u8)
}

/// Position in the block of each coefficient, in the order they are written.
const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// The example tables of the JPEG standard, for brightness and colour.
#[rustfmt::skip]
const QUANT: [[u16; 64]; 2] = [
    [
        16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69,
        56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81,
        104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
    ],
    [
        17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99,
        99, 47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    ],
];

/// The Huffman tables most files use: how many codes there are of each length, and
/// what they stand for.
type Codes = ([u8; 16], &'static [u8]);

const DC_CODES: [Codes; 2] = [
    (
        [
            0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00,
        ],
        &[
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B,
        ],
    ),
    (
        [
            0x00, 0x03, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00,
            0x00, 0x00,
        ],
        &[
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B,
        ],
    ),
];

const AC_CODES: [Codes; 2] = [
    (
        [
            0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05, 0x05, 0x04, 0x04, 0x00, 0x00,
            0x01, 0x7D,
        ],
        &[
            0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51,
            0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1,
            0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18,
            0x19, 0x1A, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
            0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57,
            0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75,
            0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92,
            0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
            0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
            0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8,
            0xD9, 0xDA, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2,
            0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
        ],
    ),
    (
        [
            0x00, 0x02, 0x01, 0x02, 0x04, 0x04, 0x03, 0x04, 0x07, 0x05, 0x04, 0x04, 0x00, 0x01,
            0x02, 0x77,
        ],
        &[
            0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07,
            0x61, 0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09,
            0x23, 0x33, 0x52, 0xF0, 0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25,
            0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38,
            0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56,
            0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74,
            0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
            0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
            0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA,
            0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6,
            0xD7, 0xD8, 0xD9, 0xDA, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2,
            0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
        ],
    ),
];

/// Code and length for each symbol.
type Lookup = [(u16, u8); 256];

const fn lookup(codes: Codes) -> Lookup {
    let mut table = [(0, 0); 256];
    let (mut code, mut next, mut len) = (0, 0, 0);
    while len < 16 {
        let mut i = 0;
        while i < codes.0[len] {
            table[codes.1[next] as usize] = (code, len as u8 + 1);
            code += 1;
            next += 1;
            i += 1;
        }
        code <<= 1;
        len += 1;
    }
    table
}

static DC: [Lookup; 2] = [lookup(DC_CODES[0]), lookup(DC_CODES[1])];
static AC: [Lookup; 2] = [lookup(AC_CODES[0]), lookup(AC_CODES[1])];

/// Divides by the quantiser, rounding to nearest, with two multiplications that
/// keep the upper 16 bits.
struct Quantiser {
    /// As stored in the file.
    steps: [u8; 64],
    half: [u16; 64],
    reciprocal: [u16; 64],
    scale: [u16; 64],
}

impl Quantiser {
    fn new(table: &[u16; 64], quality: u8) -> Self {
        let quality = u32::from(quality.clamp(1, 100));
        let percent = if quality < 50 {
            5000 / quality
        } else {
            200 - quality * 2
        };
        let mut q = Self {
            steps: [0; 64],
            half: [0; 64],
            reciprocal: [0; 64],
            scale: [0; 64],
        };
        for (i, &v) in table.iter().enumerate() {
            let step = ((u32::from(v) * percent + 50) / 100).clamp(1, 255);
            q.steps[i] = step as u8;
            // The transform leaves everything 8 times too large.
            let d = step * 8;
            q.half[i] = (d / 2) as u16;
            // The largest shift with a reciprocal under 2^16. As values stay under
            // 2^14, the result is exact.
            let shift = d.next_power_of_two().ilog2() - 1;
            q.reciprocal[i] = (1u32 << (16 + shift)).div_ceil(d) as u16;
            q.scale[i] = 1 << (16 - shift);
        }
        q
    }
}

/// Two blocks of quantised coefficients in zigzag order, and for each a bit set
/// for those that are not zero.
#[derive(Clone, Copy)]
struct Pair {
    blocks: [[i16; 64]; 2],
    used: [u64; 2],
}

const EMPTY: Pair = Pair {
    blocks: [[0; 64]; 2],
    used: [0; 2],
};

// The forward transform is the one everybody uses, with 13 fractional bits. Its
// odd half is written out as a matrix.
const BITS: i32 = 13;
/// Extra precision between the two passes.
const EXTRA: i32 = 2;
const EVEN: [[i16; 2]; 2] = [[10703, 4433], [4433, -10704]];
/// For outputs 1, 3, 5 and 7.
const ODD: [[i16; 4]; 4] = [
    [2260, 6437, 9633, 11363],
    [-6436, -11362, -2259, 9633],
    [9633, 2261, -11362, 6437],
    [-11363, 9633, -6436, 2260],
];

/// Transforms and quantises the two blocks side by side at the start of
/// `samples`.
///
/// `V3` must only be set when AVX2 is available.
#[inline(always)]
fn transform<const V3: bool>(samples: &[u8], stride: usize, q: &Quantiser, out: &mut Pair) {
    #[cfg(target_arch = "x86_64")]
    if V3 {
        // SAFETY: the caller promises AVX2 with `V3`.
        return unsafe { avx2::transform(samples, stride, q, out) };
    }
    for i in 0..2 {
        let block = transform_one(&samples[i * 8..], stride);
        let mut used = 0;
        for (k, (out, &at)) in out.blocks[i].iter_mut().zip(&ZIGZAG).enumerate() {
            let at = usize::from(at);
            let v = block[at / 8][at % 8];
            let n = v.unsigned_abs() + u32::from(q.half[at]);
            let n = (n * u32::from(q.reciprocal[at])) >> 16;
            let n = ((n * u32::from(q.scale[at])) >> 16) as i16;
            *out = if v < 0 { -n } else { n };
            used |= u64::from(n != 0) << k;
        }
        out.used[i] = used;
    }
}

fn transform_one(samples: &[u8], stride: usize) -> [[i32; 8]; 8] {
    // Each pass works on columns, so the rows are turned into those first.
    let mut a = [[0; 8]; 8];
    for (y, row) in samples.chunks(stride).take(8).enumerate() {
        for (x, &v) in row[..8].iter().enumerate() {
            a[x][y] = i32::from(v) - 128;
        }
    }
    let first = columns::<true>(&a);
    for (y, row) in first.iter().enumerate() {
        for (x, &v) in row.iter().enumerate() {
            a[x][y] = v;
        }
    }
    columns::<false>(&a)
}

#[inline(always)]
fn columns<const FIRST: bool>(s: &[[i32; 8]; 8]) -> [[i32; 8]; 8] {
    let shift = if FIRST { BITS - EXTRA } else { BITS + EXTRA };
    let descale = |v: i32| (v + (1 << (shift - 1))) >> shift;
    let plain = |v: i32| {
        if FIRST {
            v << EXTRA
        } else {
            (v + (1 << (EXTRA - 1))) >> EXTRA
        }
    };
    let mut out = [[0; 8]; 8];
    for x in 0..8 {
        let sum = |i: usize| s[i][x] + s[7 - i][x];
        let (a, b) = (sum(0) + sum(3), sum(1) + sum(2));
        let (c, d) = (sum(0) - sum(3), sum(1) - sum(2));
        out[0][x] = plain(a + b);
        out[4][x] = plain(a - b);
        for (i, [p, q]) in EVEN.into_iter().enumerate() {
            out[2 + i * 4][x] = descale(c * i32::from(p) + d * i32::from(q));
        }
        let odd = [3, 2, 1, 0].map(|i| s[i][x] - s[7 - i][x]);
        for (i, factors) in ODD.iter().enumerate() {
            let sum: i32 = odd
                .iter()
                .zip(factors)
                .map(|(v, &f)| v * i32::from(f))
                .sum();
            out[1 + i * 2][x] = descale(sum);
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    //! The same for two blocks at once, one in each half of the registers.

    use std::arch::x86_64::*;

    use super::{Pair, Quantiser, BITS, EVEN, EXTRA, ODD, ZIGZAG};

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn transform(samples: &[u8], stride: usize, q: &Quantiser, out: &mut Pair) {
        let mut rows = [_mm256_setzero_si256(); 8];
        for (y, row) in rows.iter_mut().enumerate() {
            let samples: &[u8; 16] = samples[y * stride..].first_chunk().expect("two blocks");
            // SAFETY: that is 16 bytes long.
            let v = unsafe { _mm_loadu_si128(samples.as_ptr().cast()) };
            *row = _mm256_sub_epi16(_mm256_cvtepu8_epi16(v), _mm256_set1_epi16(128));
        }
        let rows = columns::<true, { BITS - EXTRA }>(transpose(rows));
        let mut rows = columns::<false, { BITS + EXTRA }>(transpose(rows));

        for (y, v) in rows.iter_mut().enumerate() {
            let both = |table: &[u16; 64]| {
                let row: &[u16; 8] = table[y * 8..].first_chunk().expect("a table has 8 rows");
                // SAFETY: that is 16 bytes long.
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(row.as_ptr().cast()) })
            };
            let n = _mm256_add_epi16(_mm256_abs_epi16(*v), both(&q.half));
            let n = _mm256_mulhi_epu16(n, both(&q.reciprocal));
            let n = _mm256_mulhi_epu16(n, both(&q.scale));
            *v = _mm256_sign_epi16(n, *v);
        }

        let rows = zigzag(rows);
        let (a, b) = out.blocks.split_at_mut(1);
        let halves = a[0].as_chunks_mut::<8>().0.iter_mut();
        for ((a, b), v) in halves.zip(b[0].as_chunks_mut::<8>().0).zip(rows) {
            // SAFETY: both are 16 bytes long.
            unsafe { _mm256_storeu2_m128i(b.as_mut_ptr().cast(), a.as_mut_ptr().cast(), v) };
        }
        out.used = [0; 2];
        for (i, v) in rows.as_chunks::<2>().0.iter().enumerate() {
            let bytes = _mm256_packs_epi16(v[0], v[1]);
            let zero = _mm256_cmpeq_epi8(bytes, _mm256_setzero_si256());
            let used = !_mm256_movemask_epi8(zero) as u32;
            out.used[0] |= u64::from(used & 0xFFFF) << (i * 16);
            out.used[1] |= u64::from(used >> 16) << (i * 16);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose(r: [__m256i; 8]) -> [__m256i; 8] {
        // Three rounds of interleaving the first half with the second.
        let round = |r: [__m256i; 8]| {
            [
                _mm256_unpacklo_epi16(r[0], r[4]),
                _mm256_unpackhi_epi16(r[0], r[4]),
                _mm256_unpacklo_epi16(r[1], r[5]),
                _mm256_unpackhi_epi16(r[1], r[5]),
                _mm256_unpacklo_epi16(r[2], r[6]),
                _mm256_unpackhi_epi16(r[2], r[6]),
                _mm256_unpacklo_epi16(r[3], r[7]),
                _mm256_unpackhi_epi16(r[3], r[7]),
            ]
        };
        round(round(round(r)))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn columns<const FIRST: bool, const SHIFT: i32>(s: [__m256i; 8]) -> [__m256i; 8] {
        type Wide = (__m256i, __m256i);
        let pairs = |a, b| (_mm256_unpacklo_epi16(a, b), _mm256_unpackhi_epi16(a, b));
        let times = |v: Wide, a: i16, b: i16| {
            let both = u32::from(a as u16) | u32::from(b as u16) << 16;
            let both = _mm256_set1_epi32(both as i32);
            (_mm256_madd_epi16(v.0, both), _mm256_madd_epi16(v.1, both))
        };
        let descale = |v: Wide| {
            let half = _mm256_set1_epi32(1 << (SHIFT - 1));
            let one = |v| _mm256_srai_epi32::<SHIFT>(_mm256_add_epi32(v, half));
            _mm256_packs_epi32(one(v.0), one(v.1))
        };
        let plain = |v| {
            if FIRST {
                _mm256_slli_epi16::<EXTRA>(v)
            } else {
                let half = _mm256_set1_epi16(1 << (EXTRA - 1));
                _mm256_srai_epi16::<EXTRA>(_mm256_add_epi16(v, half))
            }
        };
        let sum = |i: usize| _mm256_add_epi16(s[i], s[7 - i]);
        let difference = |i: usize| _mm256_sub_epi16(s[i], s[7 - i]);

        let (a, b) = (
            _mm256_add_epi16(sum(0), sum(3)),
            _mm256_add_epi16(sum(1), sum(2)),
        );
        let even = pairs(
            _mm256_sub_epi16(sum(0), sum(3)),
            _mm256_sub_epi16(sum(1), sum(2)),
        );
        let (low, high) = (
            pairs(difference(3), difference(2)),
            pairs(difference(1), difference(0)),
        );
        let odd = |[a, b, c, d]: [i16; 4]| {
            let (low, high) = (times(low, a, b), times(high, c, d));
            descale((
                _mm256_add_epi32(low.0, high.0),
                _mm256_add_epi32(low.1, high.1),
            ))
        };
        [
            plain(_mm256_add_epi16(a, b)),
            odd(ODD[0]),
            descale(times(even, EVEN[0][0], EVEN[0][1])),
            odd(ODD[1]),
            plain(_mm256_sub_epi16(a, b)),
            odd(ODD[2]),
            descale(times(even, EVEN[1][0], EVEN[1][1])),
            odd(ODD[3]),
        ]
    }

    /// Moves what row `to` in zigzag order needs from row `from` into place, and
    /// clears the rest.
    const fn moves(to: usize, from: usize) -> [u8; 16] {
        let mut bytes = [0x80; 16];
        let mut i = 0;
        while i < 8 {
            let at = ZIGZAG[to * 8 + i];
            if at as usize / 8 == from {
                bytes[i * 2] = at % 8 * 2;
                bytes[i * 2 + 1] = at % 8 * 2 + 1;
            }
            i += 1;
        }
        bytes
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn zigzag(r: [__m256i; 8]) -> [__m256i; 8] {
        macro_rules! row {
            ($to:literal: $($from:literal)*) => {{
                let mut row = _mm256_setzero_si256();
                $(
                    const { assert!($from < 8) };
                    let bytes = const { &moves($to, $from) };
                    // SAFETY: that is 16 bytes long.
                    let bytes = unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) };
                    let bytes = _mm256_broadcastsi128_si256(bytes);
                    row = _mm256_or_si256(row, _mm256_shuffle_epi8(r[$from], bytes));
                )*
                row
            }};
        }
        [
            row!(0: 0 1 2),
            row!(1: 0 1 2 3 4),
            row!(2: 1 2 3 4 5 6),
            row!(3: 0 1 2 3),
            row!(4: 4 5 6 7),
            row!(5: 1 2 3 4 5 6),
            row!(6: 3 4 5 6 7),
            row!(7: 5 6 7),
        ]
    }
}

/// Collects bits, first ones highest.
struct Bits<'a> {
    pending: u64,
    /// How many more fit in `pending`.
    free: u32,
    out: &'a mut [u8],
    len: usize,
}

impl Bits<'_> {
    /// `n` is at most 32, and higher bits of `bits` must not be set.
    #[inline(always)]
    fn put(&mut self, bits: u32, n: u32) {
        let bits = u64::from(bits);
        if n <= self.free {
            // Two steps, as all 64 may be free.
            self.pending = self.pending << n | bits;
            self.free -= n;
            return;
        }
        let rest = n - self.free;
        let full = self.pending << self.free | bits >> rest;
        // Bits that were written already get shifted out later.
        self.pending = bits;
        self.free = 64 - rest;
        let bytes = full.to_be_bytes();
        // Adding one clears the top bit of 255. A carry can make other bytes look
        // like it, but never hides one.
        if full & !full.wrapping_add(0x0101_0101_0101_0101) & 0x8080_8080_8080_8080 == 0
            || !bytes.contains(&0xFF)
        {
            self.out[self.len..][..8].copy_from_slice(&bytes);
            self.len += 8;
        } else {
            self.stuff(&bytes);
        }
    }

    /// Writes bytes with a zero after each 255, so they cannot pass for markers.
    #[inline(never)]
    fn stuff(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.out[self.len] = b;
            self.len += 1;
            if b == 0xFF {
                self.out[self.len] = 0;
                self.len += 1;
            }
        }
    }

    /// Fills up the last byte with ones.
    fn finish(&mut self) {
        let used = 64 - self.free;
        if used > 0 {
            let bits = self.pending << self.free | ((1 << self.free) - 1);
            self.stuff(&bits.to_be_bytes()[..used.div_ceil(8) as usize]);
        }
        (self.pending, self.free) = (0, 64);
    }

    /// Writes a symbol made of `run` and the size of `v`, then `v`.
    #[inline(always)]
    fn value(&mut self, table: &Lookup, run: u32, v: i32) {
        let size = 32 - v.unsigned_abs().leading_zeros();
        // Negative values are stored less one.
        let low = (v + (v >> 31)) as u32 & ((1 << size) - 1);
        let (code, len) = table[(run << 4 | size) as usize & 255];
        debug_assert!(len > 0);
        self.put(u32::from(code) << size | low, u32::from(len) + size);
    }

    /// A flat block as bright as the one before.
    fn same_block(&mut self, table: usize) {
        for (code, len) in [DC[table][0], AC[table][0]] {
            self.put(code.into(), len.into());
        }
    }

    #[inline(always)]
    fn block(&mut self, block: &[i16; 64], used: u64, last_dc: &mut i32, table: usize) {
        let dc = i32::from(block[0]);
        self.value(&DC[table], 0, dc - *last_dc);
        *last_dc = dc;
        let table = &AC[table];
        let mut left = used & !1;
        let mut last = 0;
        while left != 0 {
            let at = left.trailing_zeros();
            left &= left - 1;
            let mut run = at - last - 1;
            last = at;
            while run > 15 {
                let (code, len) = table[0xF0];
                self.put(code.into(), len.into());
                run -= 16;
            }
            self.value(table, run, block[at as usize & 63].into());
        }
        if last != 63 {
            let (code, len) = table[0];
            self.put(code.into(), len.into());
        }
    }
}

/// More than a pair of MCUs can take: twelve blocks of 64 values of up to 27 bits,
/// all of them needing a zero after every byte.
const LARGEST: usize = 12 * 64 * 27 / 8 * 2 + 16;

struct Encoder<W> {
    writer: W,
    quantisers: [Quantiser; 2],
    /// Pixels a side of an MCU: 8, or 16 if colour is halved.
    mcu: usize,
    mcu_columns: usize,
    /// How many blocks of brightness across have a part of the picture, and how
    /// many down from this row of MCUs on.
    luma_blocks: (usize, usize),
    /// One row of MCUs, with room for an even number of them.
    planes: Vec<Vec<u8>>,
    last_dc: [i32; 3],
    out: Vec<u8>,
    /// What is in `out`, and the bits after that.
    len: usize,
    pending: (u64, u32),
}

impl<W: Write> Encoder<W> {
    /// Writes the row of MCUs in `planes`.
    fn write_mcus(&mut self) -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
            fn v3<W: Write>(e: &mut Encoder<W>) -> Result<()> {
                e.write_mcus_generic::<true>()
            }
            if crate::idct::x86_64_v3() {
                // SAFETY: support for these was just checked.
                return unsafe { v3(self) };
            }
        }
        self.write_mcus_generic::<false>()
    }

    /// `V3` must only be set when AVX2 is available.
    #[inline(always)]
    fn write_mcus_generic<const V3: bool>(&mut self) -> Result<()> {
        let stride = self.mcu_columns.next_multiple_of(2) * self.mcu;
        // Blocks a side for brightness.
        let side = self.mcu / 8;
        let chroma = self.planes.get(1).zip(self.planes.get(2));
        let mut bits = Bits {
            pending: self.pending.0,
            free: self.pending.1,
            out: &mut self.out,
            len: self.len,
        };
        let mut luma = [EMPTY; 4];
        let mut colour = [EMPTY; 2];
        for first in (0..self.mcu_columns).step_by(2) {
            let x = first * self.mcu;
            for (i, pair) in luma[..side * side].iter_mut().enumerate() {
                let at = i / side * 8 * stride + x + i % side * 16;
                transform::<V3>(&self.planes[0][at..], stride, &self.quantisers[0], pair);
            }
            if let Some((cb, cr)) = chroma {
                for (pair, plane) in colour.iter_mut().zip([cb, cr]) {
                    let q = &self.quantisers[1];
                    transform::<V3>(&plane[first * 8..], stride / side, q, pair);
                }
            }
            if bits.out.len() - bits.len < LARGEST {
                self.writer.write_all(&bits.out[..bits.len])?;
                bits.len = 0;
            }
            for i in 0..(self.mcu_columns - first).min(2) {
                for y in 0..side {
                    for x in 0..side {
                        let x = i * side + x;
                        if first * side + x >= self.luma_blocks.0 || y >= self.luma_blocks.1 {
                            // Nobody sees this one, so make it the cheapest.
                            bits.same_block(0);
                            continue;
                        }
                        let pair = &luma[y * side + x / 2];
                        let (block, used) = (&pair.blocks[x % 2], pair.used[x % 2]);
                        bits.block(block, used, &mut self.last_dc[0], 0);
                    }
                }
                if chroma.is_some() {
                    for (pair, last) in colour.iter().zip(&mut self.last_dc[1..]) {
                        bits.block(&pair.blocks[i], pair.used[i], last, 1);
                    }
                }
            }
        }
        self.pending = (bits.pending, bits.free);
        self.len = bits.len;
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        let mut bits = Bits {
            pending: self.pending.0,
            free: self.pending.1,
            out: &mut self.out,
            len: self.len,
        };
        if bits.out.len() - bits.len < 32 {
            self.writer.write_all(&bits.out[..bits.len])?;
            bits.len = 0;
        }
        bits.finish();
        let len = bits.len;
        self.writer.write_all(&self.out[..len])?;
        self.writer.write_all(&[0xFF, 0xD9])?;
        Ok(())
    }
}

/// Splits a row into planes, converting to YCbCr if needed.
fn split_row(row: &[u8], planes: [&mut [u8]; 3], convert: bool) {
    #[inline(always)]
    fn split(row: &[u8], [a, b, c]: [&mut [u8]; 3], convert: bool) {
        for (((p, a), b), c) in row.chunks_exact(3).zip(&mut *a).zip(&mut *b).zip(&mut *c) {
            (*a, *b, *c) = (p[0], p[1], p[2]);
        }
        if convert {
            for ((a, b), c) in a.iter_mut().zip(b).zip(c) {
                [*a, *b, *c] = rgb_to_ycbcr([*a, *b, *c]);
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // The same safe loops, but the compiler may vectorise them with AVX2.
        #[target_feature(enable = "avx2")]
        fn avx2(row: &[u8], planes: [&mut [u8]; 3], convert: bool) {
            split(row, planes, convert);
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was just checked.
            return unsafe { avx2(row, planes, convert) };
        }
    }
    split(row, planes, convert);
}

/// Averages 2x2 samples. Halves are rounded up and down in turn.
fn halve(above: &[u8], below: &[u8], out: &mut [u8]) {
    let rows = above.chunks_exact(4).zip(below.chunks_exact(4));
    for (out, (a, b)) in out.chunks_exact_mut(2).zip(rows) {
        let sum = |i: usize| {
            u16::from(a[i]) + u16::from(a[i + 1]) + u16::from(b[i]) + u16::from(b[i + 1])
        };
        out[0] = ((sum(0) + 1) >> 2) as u8;
        out[1] = ((sum(2) + 2) >> 2) as u8;
    }
}

/// Repeats the last sample to fill up the row.
fn extend(row: &mut [u8], width: usize) {
    let last = row[width - 1];
    row[width..].fill(last);
}

fn segment(out: &mut Vec<u8>, marker: u8, parts: &[&[u8]]) {
    let len = 2 + parts.iter().map(|p| p.len()).sum::<usize>();
    let len = u16::try_from(len).expect("segments are kept short enough");
    out.extend([0xFF, marker]);
    out.extend(len.to_be_bytes());
    for part in parts {
        out.extend_from_slice(part);
    }
}

fn header(
    (width, height): (u16, u16),
    components: usize,
    halved: bool,
    quantisers: &[Quantiser; 2],
    metadata: &Metadata,
) -> Result<Vec<u8>> {
    let tables = if components == 1 { 1 } else { 2 };
    let mut out = vec![0xFF, 0xD8];
    // JFIF 1.2, square pixels.
    segment(&mut out, 0xE0, &[b"JFIF\0\x01\x02\0\0\x01\0\x01\0\0"]);
    // Those that do not fit in one segment are left out.
    for (prefix, content) in [
        (&b"Exif\0\0"[..], &metadata.exif),
        (b"http://ns.adobe.com/xap/1.0/\0", &metadata.xmp),
    ] {
        if let Some(content) = content {
            if 2 + prefix.len() + content.len() <= 65535 {
                segment(&mut out, 0xE1, &[prefix, content]);
            }
        }
    }
    if let Some(profile) = &metadata.profile {
        let parts = profile.chunks(65535 - 2 - 14);
        let count = u8::try_from(parts.len())
            .map_err(|_| Error::Encode("the colour profile is too large".into()))?;
        for (part, i) in parts.zip(1..) {
            segment(&mut out, 0xE2, &[b"ICC_PROFILE\0", &[i, count], part]);
        }
    }
    let mut frame = vec![8];
    frame.extend(height.to_be_bytes());
    frame.extend(width.to_be_bytes());
    frame.push(components as u8);
    let mut scan = vec![components as u8];
    for i in 0..components as u8 {
        let table = i.min(1);
        let sampling = if i == 0 && halved { 0x22 } else { 0x11 };
        frame.extend([i + 1, sampling, table]);
        scan.extend([i + 1, table << 4 | table]);
    }
    scan.extend([0, 63, 0]);
    segment(&mut out, 0xC0, &[&frame]);
    for (q, i) in quantisers[..tables].iter().zip(0..) {
        let steps = ZIGZAG.map(|at| q.steps[usize::from(at)]);
        segment(&mut out, 0xDB, &[&[i], &steps]);
    }
    for i in 0..tables {
        for (class, (lengths, values)) in [(0, DC_CODES[i]), (0x10, AC_CODES[i])] {
            segment(&mut out, 0xC4, &[&[class | i as u8], &lengths, values]);
        }
    }
    segment(&mut out, 0xDA, &[&scan]);
    Ok(out)
}

/// `source` must not have alpha.
pub(crate) fn encode<S: RowSource, W: Write>(
    mut source: S,
    quality: u8,
    metadata: Metadata,
    writer: W,
) -> Result<()> {
    let info = source.info();
    debug_assert!(!info.format.has_alpha() && info.format != PixelFormat::Cmyk);
    let side = |n: usize| {
        u16::try_from(n)
            .map_err(|_| Error::InvalidArgument(format!("{n} px is too large for JPEG")))
    };
    let size = (side(info.width)?, side(info.height)?);
    let components = info.format.channels();
    let halved = components == 3 && halves_chroma(quality);
    let quantisers = QUANT.each_ref().map(|table| Quantiser::new(table, quality));

    let mcu = if halved { 16 } else { 8 };
    let mcu_columns = info.width.div_ceil(mcu);
    let stride = mcu_columns.next_multiple_of(2) * mcu;
    let mut planes = vec![vec![0; stride * mcu]];
    if components == 3 {
        planes.resize(3, vec![0; if halved { stride / 2 * 8 } else { stride * 8 }]);
    }
    let mut out = header(size, components, halved, &quantisers, &metadata)?;
    let len = out.len();
    out.resize(len.max(1 << 16) + LARGEST, 0);
    let mut encoder = Encoder {
        writer,
        quantisers,
        mcu,
        mcu_columns,
        luma_blocks: (info.width.div_ceil(8), info.height.div_ceil(8)),
        planes,
        last_dc: [0; 3],
        out,
        len,
        pending: (0, 64),
    };

    // Colour at full size for two rows, when it is to be halved.
    let mut full = [(); 2].map(|()| vec![0; if halved { stride * 2 } else { 0 }]);
    let convert = info.format == PixelFormat::Rgb;
    for top in (0..info.height).step_by(mcu) {
        let rows = (info.height - top).min(mcu);
        for y in 0..rows {
            let row = source.next_row()?;
            match &mut encoder.planes[..] {
                [luma, cb, cr] => {
                    let luma = &mut luma[y * stride..][..stride];
                    // When halving, one of the two rows.
                    let at = if halved { y % 2 } else { y } * stride;
                    let [cb, cr] = if halved { full.each_mut() } else { [cb, cr] }
                        .map(|p| &mut p[at..][..stride]);
                    split_row(row, [&mut *luma, &mut *cb, &mut *cr], convert);
                    for plane in [luma, cb, cr] {
                        extend(plane, info.width);
                    }
                }
                planes => {
                    let luma = &mut planes[0][y * stride..][..stride];
                    luma[..info.width].copy_from_slice(row);
                    extend(luma, info.width);
                }
            }
            if halved && (y % 2 == 1 || y + 1 == rows) {
                for (plane, full) in encoder.planes[1..].iter_mut().zip(&mut full) {
                    if y % 2 == 0 {
                        full.copy_within(..stride, stride);
                    }
                    let (above, below) = full.split_at(stride);
                    halve(
                        above,
                        below,
                        &mut plane[y / 2 * (stride / 2)..][..stride / 2],
                    );
                }
            }
        }
        // Repeat the last row to fill up the blocks.
        for (i, plane) in encoder.planes.iter_mut().enumerate() {
            let halved = halved && i > 0;
            let (stride, rows) = if halved {
                (stride / 2, rows.div_ceil(2))
            } else {
                (stride, rows)
            };
            for at in (rows * stride..plane.len()).step_by(stride) {
                plane.copy_within(at - stride..at, at);
            }
        }
        encoder.write_mcus()?;
        encoder.luma_blocks.1 -= (mcu / 8).min(encoder.luma_blocks.1);
    }
    encoder.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row::{ImageInfo, Pixels};

    fn noise(seed: u32) -> impl FnMut() -> u32 {
        let mut x = seed | 1;
        move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        }
    }

    /// Smooth, noisy or black and white, depending on `kind`.
    fn picture(w: usize, h: usize, channels: usize, kind: u32) -> Vec<u8> {
        let mut next = noise(kind * 77 + 5);
        (0..w * h * channels)
            .map(|i| {
                let (x, y, c) = (i / channels % w, i / channels / w, i % channels);
                let smooth = (x * 3 + y * 2 + c * 60) as u32;
                match kind {
                    0 => smooth as u8,
                    1 => (next() >> 24) as u8,
                    2 => (next() >> 31) as u8 * 255,
                    3 => (smooth / 2 + next() % 24) as u8,
                    _ => 255,
                }
            })
            .collect()
    }

    /// The list has the CRC of everything from the scan header on, as written by
    /// libjpeg-turbo for the same pictures.
    #[test]
    fn image_data_is_the_same_as_from_libjpeg_turbo() {
        let list = include_str!("../tests/data/jpeg/libjpeg-turbo.txt");
        for line in list.lines() {
            let mut fields = line.split(' ');
            let mut number = || fields.next().unwrap().parse::<usize>().unwrap();
            let (width, height, channels, kind) = (number(), number(), number(), number());
            let quality = number() as u8;
            let format = if channels == 3 {
                PixelFormat::Rgb
            } else {
                PixelFormat::Luma
            };
            let info = ImageInfo {
                width,
                height,
                format,
            };
            let data = picture(width, height, channels, kind as u32);
            let mut out = Vec::new();
            encode(
                Pixels { info, data, y: 0 },
                quality,
                Metadata::default(),
                &mut out,
            )
            .unwrap();
            let scan = out.windows(2).position(|m| m == [0xFF, 0xDA]).unwrap();
            let mut crc = flate2::Crc::new();
            crc.update(&out[scan..]);
            assert_eq!(
                format!("{:08x}", crc.sum()),
                fields.next().unwrap(),
                "{line}"
            );
        }
    }

    #[test]
    fn a_zero_follows_every_255() {
        let mut next = noise(9);
        for _ in 0..100_000 {
            // Many bytes of 255, 254, 127, 128 and 0.
            let values = [0xFF, 0xFF, 0xFE, 0x7F, 0x80, 0];
            let data = [(); 13].map(|()| values[next() as usize % 6]);
            let mut out = [0; 64];
            let mut bits = Bits {
                pending: 0,
                free: 64,
                out: &mut out,
                len: 0,
            };
            for &b in &data {
                bits.put(b, 8);
            }
            bits.finish();
            let len = bits.len;
            let expected: Vec<u8> = data
                .iter()
                .flat_map(|&b| [b as u8, 0].into_iter().take(1 + usize::from(b == 0xFF)))
                .collect();
            assert_eq!(out[..len], expected);
        }
    }

    #[test]
    fn division_is_exact() {
        for step in 1..=255 {
            let q = Quantiser::new(&[step; 64], 50);
            let d = u32::from(step) * 8;
            assert_eq!(u16::from(q.steps[0]), step);
            for n in 0..1 << 14 {
                let quotient = (n * u32::from(q.reciprocal[0])) >> 16;
                assert_eq!((quotient * u32::from(q.scale[0])) >> 16, n / d);
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn both_transforms_agree() {
        if !crate::idct::x86_64_v3() {
            return;
        }
        for kind in 0..5 {
            let data = picture(16, 8 * 200, 1, kind);
            for quality in [1, 40, 75, 100] {
                let q = Quantiser::new(&QUANT[0], quality);
                for samples in data.chunks_exact(128) {
                    let (mut a, mut b) = (EMPTY, EMPTY);
                    transform::<false>(samples, 16, &q, &mut a);
                    transform::<true>(samples, 16, &q, &mut b);
                    assert_eq!((a.blocks, a.used), (b.blocks, b.used));
                }
            }
        }
    }
}
