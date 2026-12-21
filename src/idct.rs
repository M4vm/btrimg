//! Inverse DCT, at full or reduced size.
//!
//! The reduced versions evaluate the low frequencies at the centres of the
//! larger samples, which is a good low-pass filter and much less work.

/// 1/sqrt(2)-normalised constants with 13 fractional bits, as in the reference
/// "islow" transform.
const BITS: u32 = 13;

/// Whether the wide version of the decoder can run here.
#[cfg(target_arch = "x86_64")]
pub(crate) fn x86_64_v3() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("lzcnt")
        && std::arch::is_x86_feature_detected!("popcnt")
}

/// Transforms a block to `size` by `size` samples at the start of `out`. `last`
/// is the zigzag position of the last non-zero coefficient, or later.
///
/// `V3` must only be set when AVX2 is available.
#[inline(always)]
pub(crate) fn idct<const V3: bool>(
    block: &[i16; 64],
    quant: &[u16; 64],
    last: usize,
    size: usize,
    out: &mut [u8],
    stride: usize,
) {
    let at = |i: usize| i32::from(block[i]).wrapping_mul(i32::from(quant[i]));
    if last == 0 || size == 1 {
        // A flat block.
        let value = sample(at(0).wrapping_add(4) >> 3);
        for row in out.chunks_mut(stride).take(size) {
            row[..size].fill(value);
        }
        return;
    }
    match size {
        2 => {
            let (dc, x, y, xy) = (at(0).wrapping_add(4), at(1), at(8), at(9));
            // Both weights are 1/8, so nothing needs scaling.
            let (a, b) = (dc.wrapping_add(x), dc.wrapping_sub(x));
            let (c, d) = (y.wrapping_add(xy), y.wrapping_sub(xy));
            out[0] = sample(a.wrapping_add(c) >> 3);
            out[1] = sample(b.wrapping_add(d) >> 3);
            out[stride] = sample(a.wrapping_sub(c) >> 3);
            out[stride + 1] = sample(b.wrapping_sub(d) >> 3);
        }
        4 => idct4(block, quant, out, stride),
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the caller promises AVX2 with `V3`.
        _ if V3 => unsafe { idct8_avx2(block, quant, out, stride) },
        _ => idct8(block, quant, out, stride),
    }
}

#[inline(always)]
fn sample(v: i32) -> u8 {
    v.wrapping_add(128).clamp(0, 255) as u8
}

#[inline(always)]
fn idct4(block: &[i16; 64], quant: &[u16; 64], out: &mut [u8], stride: usize) {
    // sqrt(2) * cos(pi / 8) and sqrt(2) * sin(pi / 8), with 12 bits.
    const C1: i32 = 5352;
    const C3: i32 = 2217;
    let pass = |[a, b, c, d]: [i32; 4]| {
        let even = (
            a.wrapping_add(c).wrapping_shl(12),
            a.wrapping_sub(c).wrapping_shl(12),
        );
        let odd = (
            b.wrapping_mul(C1).wrapping_add(d.wrapping_mul(C3)),
            b.wrapping_mul(C3).wrapping_sub(d.wrapping_mul(C1)),
        );
        [
            even.0.wrapping_add(odd.0),
            even.1.wrapping_add(odd.1),
            even.1.wrapping_sub(odd.1),
            even.0.wrapping_sub(odd.0),
        ]
    };
    let mut rows = [[0; 4]; 4];
    for x in 0..4 {
        let column =
            [0, 8, 16, 24].map(|y| i32::from(block[y + x]).wrapping_mul(i32::from(quant[y + x])));
        for (row, v) in rows.iter_mut().zip(pass(column)) {
            row[x] = v.wrapping_add(1 << 8) >> 9;
        }
    }
    for (row, out) in rows.into_iter().zip(out.chunks_mut(stride)) {
        for (o, v) in out[..4].iter_mut().zip(pass(row)) {
            *o = sample(v.wrapping_add(1 << 17) >> 18);
        }
    }
}

type Block = [[i32; 8]; 8];

#[inline(always)]
fn idct8(block: &[i16; 64], quant: &[u16; 64], out: &mut [u8], stride: usize) {
    let mut a: Block = [[0; 8]; 8];
    for (y, row) in a.iter_mut().enumerate() {
        for (x, v) in row.iter_mut().enumerate() {
            *v = i32::from(block[y * 8 + x]).wrapping_mul(i32::from(quant[y * 8 + x]));
        }
    }
    columns::<{ BITS - 2 }>(&mut a);
    transpose(&mut a);
    columns::<{ BITS + 5 }>(&mut a);
    transpose(&mut a);
    for (row, out) in a.iter().zip(out.chunks_mut(stride)) {
        let out = out
            .first_chunk_mut::<8>()
            .expect("a block is eight samples wide");
        for (o, v) in out.iter_mut().zip(row) {
            *o = sample(*v);
        }
    }
}

/// Transforms all eight columns, dividing by `2^SHIFT`. The arithmetic only
/// wraps for damaged files. Compiles to one vector operation per line.
#[inline(always)]
fn columns<const SHIFT: u32>(a: &mut Block) {
    for x in 0..8 {
        let [s0, s1, s2, s3, s4, s5, s6, s7] = std::array::from_fn(|y| a[y][x]);
        let mul = |v: i32, c: i32| v.wrapping_mul(c);
        let sum = i32::wrapping_add;
        let sub = i32::wrapping_sub;

        let z = mul(sum(s2, s6), 4433);
        let e2 = sub(z, mul(s6, 15137));
        let e3 = sum(z, mul(s2, 6270));
        let e0 = sum(s0, s4).wrapping_shl(BITS);
        let e1 = sub(s0, s4).wrapping_shl(BITS);
        let round = 1 << (SHIFT - 1);
        let (t0, t3) = (sum(sum(e0, e3), round), sum(sub(e0, e3), round));
        let (t1, t2) = (sum(sum(e1, e2), round), sum(sub(e1, e2), round));

        let z5 = mul(sum(sum(s7, s3), sum(s5, s1)), 9633);
        let z1 = mul(sum(s7, s1), -7373);
        let z2 = mul(sum(s5, s3), -20995);
        let z3 = sum(mul(sum(s7, s3), -16069), z5);
        let z4 = sum(mul(sum(s5, s1), -3196), z5);
        let o0 = sum(mul(s7, 2446), sum(z1, z3));
        let o1 = sum(mul(s5, 16819), sum(z2, z4));
        let o2 = sum(mul(s3, 25172), sum(z2, z3));
        let o3 = sum(mul(s1, 12299), sum(z1, z4));

        a[0][x] = sum(t0, o3) >> SHIFT;
        a[7][x] = sub(t0, o3) >> SHIFT;
        a[1][x] = sum(t1, o2) >> SHIFT;
        a[6][x] = sub(t1, o2) >> SHIFT;
        a[2][x] = sum(t2, o1) >> SHIFT;
        a[5][x] = sub(t2, o1) >> SHIFT;
        a[3][x] = sum(t3, o0) >> SHIFT;
        a[4][x] = sub(t3, o0) >> SHIFT;
    }
}

#[inline(always)]
fn transpose(a: &mut Block) {
    for y in 0..8 {
        for x in 0..y {
            let v = a[y][x];
            a[y][x] = a[x][y];
            a[x][y] = v;
        }
    }
}

/// The same transform as [`idct8`], with 16-bit inputs to each pass. Only damaged
/// files have values that do not fit; those come out different, but harmless.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn idct8_avx2(block: &[i16; 64], quant: &[u16; 64], out: &mut [u8], stride: usize) {
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn columns<const SHIFT: i32>(s: [__m128i; 8]) -> [__m128i; 8] {
        // Pairs of values, in column order.
        let pair = |a, b| _mm256_set_m128i(_mm_unpackhi_epi16(a, b), _mm_unpacklo_epi16(a, b));
        let times = |v, a: i16, b: i16| {
            let both = u32::from(a as u16) | u32::from(b as u16) << 16;
            _mm256_madd_epi16(v, _mm256_set1_epi32(both as i32))
        };
        let (s04, s26) = (pair(s[0], s[4]), pair(s[2], s[6]));
        let (s75, s31) = (pair(s[7], s[5]), pair(s[3], s[1]));
        let round = _mm256_set1_epi32(1 << (SHIFT - 1));
        let e0 = _mm256_add_epi32(times(s04, 8192, 8192), round);
        let e1 = _mm256_add_epi32(times(s04, 8192, -8192), round);
        let e2 = times(s26, 4433, -10704);
        let e3 = times(s26, 10703, 4433);
        // The odd part of `super::columns`, multiplied out.
        let odd = |a, b, c, d| _mm256_add_epi32(times(s75, a, b), times(s31, c, d));
        let pairs = [
            (_mm256_add_epi32(e0, e3), odd(2260, 6437, 9633, 11363)),
            (_mm256_add_epi32(e1, e2), odd(-6436, -11362, -2259, 9633)),
            (_mm256_sub_epi32(e1, e2), odd(9633, 2261, -11362, 6437)),
            (_mm256_sub_epi32(e0, e3), odd(-11363, 9633, -6436, 2260)),
        ];
        let mut out = s;
        for (i, (even, odd)) in pairs.into_iter().enumerate() {
            let sum = _mm256_srai_epi32::<SHIFT>(_mm256_add_epi32(even, odd));
            let difference = _mm256_srai_epi32::<SHIFT>(_mm256_sub_epi32(even, odd));
            let both =
                _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(sum, difference));
            out[i] = _mm256_castsi256_si128(both);
            out[7 - i] = _mm256_extracti128_si256::<1>(both);
        }
        out
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose(r: [__m128i; 8]) -> [__m128i; 8] {
        // Three rounds of interleaving the first half with the second.
        let round = |r: [__m128i; 8]| {
            let (a, b, c, d) = ((r[0], r[4]), (r[1], r[5]), (r[2], r[6]), (r[3], r[7]));
            [
                _mm_unpacklo_epi16(a.0, a.1),
                _mm_unpackhi_epi16(a.0, a.1),
                _mm_unpacklo_epi16(b.0, b.1),
                _mm_unpackhi_epi16(b.0, b.1),
                _mm_unpacklo_epi16(c.0, c.1),
                _mm_unpackhi_epi16(c.0, c.1),
                _mm_unpacklo_epi16(d.0, d.1),
                _mm_unpackhi_epi16(d.0, d.1),
            ]
        };
        round(round(round(r)))
    }

    let mut rows = [_mm_setzero_si128(); 8];
    for ((row, b), q) in rows
        .iter_mut()
        .zip(block.as_chunks::<8>().0)
        .zip(quant.as_chunks::<8>().0)
    {
        // SAFETY: both are 16 bytes long.
        let (b, q) = unsafe {
            (
                _mm_loadu_si128(b.as_ptr().cast()),
                _mm_loadu_si128(q.as_ptr().cast()),
            )
        };
        *row = _mm_mullo_epi16(b, q);
    }
    let rows = transpose(columns::<11>(rows));
    let rows = transpose(columns::<18>(rows));
    let middle = _mm_set1_epi8(-128);
    for (i, pair) in rows.as_chunks::<2>().0.iter().enumerate() {
        let samples = _mm_xor_si128(_mm_packs_epi16(pair[0], pair[1]), middle);
        let (first, second) = out[2 * i * stride..].split_at_mut(stride);
        let (first, second) = (&mut first[..8], &mut second[..8]);
        // SAFETY: both are eight bytes long.
        unsafe {
            _mm_storel_epi64(first.as_mut_ptr().cast(), samples);
            _mm_storeh_pd(second.as_mut_ptr().cast(), _mm_castsi128_pd(samples));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition, in floating point, at any output size.
    fn reference(block: &[i16; 64], quant: &[u16; 64], size: usize) -> Vec<f64> {
        let weight = |u: usize, x: usize| {
            let angle = (2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / (2 * size) as f64;
            if u == 0 {
                0.125f64.sqrt()
            } else {
                0.5 * angle.cos()
            }
        };
        let mut out = Vec::new();
        for y in 0..size {
            for x in 0..size {
                let mut sum = 128.0;
                for v in 0..size {
                    for u in 0..size {
                        let i = v * 8 + u;
                        sum +=
                            f64::from(block[i]) * f64::from(quant[i]) * weight(u, x) * weight(v, y);
                    }
                }
                out.push(sum.clamp(0.0, 255.0));
            }
        }
        out
    }

    #[test]
    fn matches_the_definition() {
        let mut state = 1u64;
        let mut random = |n: i64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as i64 % n
        };
        for round in 0..2000 {
            let mut block = [0i16; 64];
            let quant: [u16; 64] = std::array::from_fn(|_| random(20) as u16 + 1);
            block[0] = (random(1600) - 800) as i16 / quant[0] as i16;
            for _ in 0..round % 20 {
                let i = random(64) as usize;
                block[i] = (random(500) - 250) as i16 / quant[i] as i16;
            }
            for size in [1, 2, 4, 8] {
                let want = reference(&block, &quant, size);
                let check = |v3: bool| {
                    let mut out = vec![0; 64];
                    if v3 {
                        idct::<true>(&block, &quant, 63, size, &mut out, size);
                    } else {
                        idct::<false>(&block, &quant, 63, size, &mut out, size);
                    }
                    for (g, w) in out.iter().zip(&want) {
                        assert!((f64::from(*g) - w).abs() < 1.1, "size {size}: {g} vs {w}");
                    }
                };
                check(false);
                #[cfg(target_arch = "x86_64")]
                if x86_64_v3() {
                    check(true);
                }
            }
        }
    }

    #[test]
    fn extreme_input_does_not_panic() {
        for value in [i16::MIN, i16::MAX] {
            for size in [1, 2, 4, 8] {
                idct::<false>(&[value; 64], &[u16::MAX; 64], 63, size, &mut [0; 64], 8);
            }
        }
    }
}
