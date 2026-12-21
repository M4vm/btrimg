//! Streaming Lanczos3 resize.
//!
//! Each source row is resized horizontally as it arrives and kept in a ring
//! that holds only the rows the vertical filter can still reach.

use std::ops::Range;

use crate::row::{ImageInfo, RowSource};
use crate::Result;

const LOBES: f64 = 3.0;
/// Horizontal taps are zero-padded to this multiple so the kernel has no tail.
const TAP_ALIGN: usize = 4;
/// The RGB kernel loads 16 bytes for every 12 it uses.
const LOAD_SLACK: usize = 4;
/// Samples per block in the vertical pass.
const LANES: usize = 16;
/// Fractional bits kept between the two passes.
const MID_BITS: u32 = 6;

fn lanczos3(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    if x.abs() >= LOBES {
        return 0.0;
    }
    let p = std::f64::consts::PI * x;
    LOBES * p.sin() * (p / LOBES).sin() / (p * p)
}

/// Fixed-point filter weights for every output position along one axis.
struct Weights {
    starts: Vec<usize>,
    /// `stride` weights per output position.
    coeffs: Vec<i16>,
    stride: usize,
    bits: u32,
}

impl Weights {
    fn new(src: usize, dst: usize, align: usize, max_bits: u32) -> Self {
        let scale = src as f64 / dst as f64;
        let filter_scale = scale.max(1.0);
        let support = LOBES * filter_scale;

        let windows: Vec<(usize, Vec<f64>)> = (0..dst)
            .map(|i| {
                let centre = (i as f64 + 0.5) * scale;
                let start = (centre - support).floor().max(0.0) as usize;
                let end = ((centre + support).ceil() as usize).min(src);
                let mut w: Vec<f64> = (start..end)
                    .map(|j| lanczos3((j as f64 + 0.5 - centre) / filter_scale))
                    .collect();
                let sum: f64 = w.iter().sum();
                w.iter_mut().for_each(|v| *v /= sum);
                (start, w)
            })
            .collect();

        let peak = windows
            .iter()
            .flat_map(|(_, w)| w)
            .fold(0.0f64, |m, v| m.max(v.abs()));
        let mut bits = max_bits;
        while peak * f64::from(1u32 << bits) > f64::from(i16::MAX - 1) {
            bits -= 1;
        }

        let taps = windows.iter().map(|(_, w)| w.len()).max().unwrap_or(1);
        let stride = taps.next_multiple_of(align);
        let mut coeffs = vec![0i16; stride * dst];
        for ((_, w), out) in windows.iter().zip(coeffs.chunks_exact_mut(stride)) {
            // Carry the rounding error along so the weights sum to exactly 1
            // and flat areas keep their exact value.
            let mut exact = 0.0;
            let mut used = 0i32;
            for (v, c) in w.iter().zip(out) {
                exact += v * f64::from(1u32 << bits);
                let q = exact.round() as i32 - used;
                used += q;
                *c = q as i16;
            }
        }
        Self {
            starts: windows.iter().map(|(s, _)| *s).collect(),
            coeffs,
            stride,
            bits,
        }
    }

    fn row(&self, i: usize) -> &[i16] {
        &self.coeffs[i * self.stride..][..self.stride]
    }
}

pub(crate) struct Resize<S> {
    source: S,
    info: ImageInfo,
    src_height: usize,
    channels: usize,
    horizontal: Weights,
    vertical: Weights,
    /// Copy of the source row followed by zeros, so the kernels can always
    /// read `horizontal.stride` pixels.
    padded: Vec<u8>,
    /// `vertical.stride` rows; source row `y` lives at `y % stride`.
    ring: Vec<i16>,
    rows_read: usize,
    rows_written: usize,
    out: Vec<u8>,
}

impl<S: RowSource> Resize<S> {
    /// `width` and `height` must not be zero.
    pub(crate) fn new(source: S, width: usize, height: usize) -> Self {
        let src = source.info();
        let channels = src.format.channels();
        // The caps keep both passes inside i32 for any overshoot Lanczos makes.
        let horizontal = Weights::new(src.width, width, TAP_ALIGN, 21);
        let vertical = Weights::new(src.height, height, 1, 15);
        let info = ImageInfo {
            width,
            height,
            format: src.format,
        };
        Self {
            source,
            info,
            src_height: src.height,
            channels,
            padded: vec![0; (src.width + horizontal.stride) * channels + LOAD_SLACK],
            ring: vec![0; info.row_len() * vertical.stride],
            horizontal,
            vertical,
            rows_read: 0,
            rows_written: 0,
            out: vec![0; info.row_len()],
        }
    }

    fn read_row(&mut self) -> Result<()> {
        let row = self.source.next_row()?;
        self.padded[..row.len()].copy_from_slice(row);
        let len = self.info.row_len();
        let slot = self.rows_read % self.vertical.stride;
        let out = &mut self.ring[slot * len..][..len];
        horizontal_pass(&self.padded, self.channels, &self.horizontal, out);
        self.rows_read += 1;
        Ok(())
    }
}

impl<S: RowSource> RowSource for Resize<S> {
    fn info(&self) -> ImageInfo {
        self.info
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        let y = self.rows_written;
        let start = self.vertical.starts[y];
        let end = (start + self.vertical.stride).min(self.src_height);
        while self.rows_read < end {
            self.read_row()?;
        }
        vertical_pass(
            &self.ring,
            start..end,
            self.vertical.row(y),
            self.vertical.bits,
            &mut self.out,
        );
        self.rows_written += 1;
        Ok(&self.out)
    }
}

fn horizontal_pass(padded: &[u8], channels: usize, weights: &Weights, out: &mut [i16]) {
    #[cfg(target_arch = "x86_64")]
    if channels == 3 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was just checked.
        return unsafe { avx2::horizontal_rgb(padded, weights, out) };
    }
    match channels {
        3 => horizontal_scalar::<3>(padded, weights, out),
        _ => horizontal_scalar::<1>(padded, weights, out),
    }
}

fn vertical_pass(ring: &[i16], rows: Range<usize>, coeffs: &[i16], bits: u32, out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was just checked.
        return unsafe { avx2::vertical(ring, rows, coeffs, bits, out) };
    }
    vertical_generic(ring, rows, coeffs, bits, out, 0);
}

fn horizontal_scalar<const CH: usize>(padded: &[u8], weights: &Weights, out: &mut [i16]) {
    let shift = weights.bits - MID_BITS;
    let rows = weights.coeffs.chunks_exact(weights.stride);
    for ((&start, coeffs), out) in weights
        .starts
        .iter()
        .zip(rows)
        .zip(out.chunks_exact_mut(CH))
    {
        let mut sum = [1i32 << (shift - 1); CH];
        for (p, &c) in padded[start * CH..].chunks_exact(CH).zip(coeffs) {
            for (s, &v) in sum.iter_mut().zip(p) {
                *s += i32::from(v) * i32::from(c);
            }
        }
        for (o, s) in out.iter_mut().zip(sum) {
            *o = (s >> shift).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        }
    }
}

/// Fills `out[from..]`.
fn vertical_generic(
    ring: &[i16],
    rows: Range<usize>,
    coeffs: &[i16],
    bits: u32,
    out: &mut [u8],
    from: usize,
) {
    let len = out.len();
    let slots = coeffs.len();
    let shift = bits + MID_BITS;
    let round = 1i32 << (shift - 1);
    for (block, out) in out[from..].chunks_mut(LANES).enumerate() {
        let x = from + block * LANES;
        let mut acc = [round; LANES];
        for (y, &c) in rows.clone().zip(coeffs) {
            let row = &ring[(y % slots) * len + x..][..out.len()];
            for (a, &v) in acc.iter_mut().zip(row) {
                *a += i32::from(v) * i32::from(c);
            }
        }
        for (o, a) in out.iter_mut().zip(acc) {
            *o = (a >> shift).clamp(0, 255) as u8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;
    use std::ops::Range;

    use super::{vertical_generic, Weights, LOAD_SLACK, MID_BITS};

    /// Filters 16 samples per step, taking source rows two at a time.
    #[target_feature(enable = "avx2")]
    pub(super) fn vertical(
        ring: &[i16],
        rows: Range<usize>,
        coeffs: &[i16],
        bits: u32,
        out: &mut [u8],
    ) {
        let len = out.len();
        let slots = coeffs.len();
        let row = |y: usize| &ring[(y % slots) * len..][..len];
        // An odd row out is paired with itself at weight zero.
        let pairs: Vec<(&[i16], &[i16], __m256i)> = rows
            .clone()
            .step_by(2)
            .zip(coeffs.chunks(2))
            .map(|(y, c)| {
                let (second, weight) = if y + 1 < rows.end {
                    (y + 1, c[1])
                } else {
                    (y, 0)
                };
                let both = (i32::from(weight) << 16) | i32::from(c[0] as u16);
                (row(y), row(second), _mm256_set1_epi32(both))
            })
            .collect();
        let shift = bits + MID_BITS;
        let round = _mm256_set1_epi32(1 << (shift - 1));
        let shift = _mm_cvtsi32_si128(shift as i32);

        let whole = len / 16 * 16;
        for (block, out) in out[..whole].chunks_exact_mut(16).enumerate() {
            let x = block * 16;
            let (mut low, mut high) = (round, round);
            for &(a, b, c) in &pairs {
                // SAFETY: both slices hold `len` samples and x + 16 <= len.
                let (a, b) = unsafe {
                    (
                        _mm256_loadu_si256(a.as_ptr().add(x).cast()),
                        _mm256_loadu_si256(b.as_ptr().add(x).cast()),
                    )
                };
                low = _mm256_add_epi32(low, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), c));
                high = _mm256_add_epi32(high, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), c));
            }
            // The unpacks and this pack both work within lanes, so the order
            // comes out right.
            let v = _mm256_packs_epi32(_mm256_sra_epi32(low, shift), _mm256_sra_epi32(high, shift));
            let v = _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            // SAFETY: `out` is exactly 16 bytes.
            unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), v) };
        }
        vertical_generic(ring, rows, coeffs, bits, out, whole);
    }

    /// Filters four RGB pixels per step, all three channels at once.
    #[target_feature(enable = "avx2")]
    pub(super) fn horizontal_rgb(padded: &[u8], weights: &Weights, out: &mut [i16]) {
        // Pixels 0,1 go to the low lane and 2,3 to the high lane, widened to
        // i16 and paired per channel: r0 r1 g0 g1 b0 b1 - -.
        let pixel_order = _mm256_setr_epi8(
            0, -1, 3, -1, 1, -1, 4, -1, 2, -1, 5, -1, -1, -1, -1, -1, //
            6, -1, 9, -1, 7, -1, 10, -1, 8, -1, 11, -1, -1, -1, -1, -1,
        );
        // Weights 0,1 fill the low lane and 2,3 the high lane.
        let weight_order = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
        let shift = weights.bits - MID_BITS;
        let round = _mm_set1_epi32(1 << (shift - 1));
        let shift = _mm_cvtsi32_si128(shift as i32);

        let rows = weights.coeffs.chunks_exact(weights.stride);
        for ((&start, coeffs), out) in weights.starts.iter().zip(rows).zip(out.chunks_exact_mut(3))
        {
            let pixels = &padded[start * 3..][..weights.stride * 3 + LOAD_SLACK];
            let mut sum = _mm256_setzero_si256();
            for (i, c) in coeffs.chunks_exact(4).enumerate() {
                // SAFETY: the load covers bytes 12i..12i+16. `i` is below
                // stride / 4, so it ends within stride * 3 + LOAD_SLACK, the
                // length of `pixels`. `c` holds exactly 8 bytes.
                let (p, c) = unsafe {
                    (
                        _mm_loadu_si128(pixels.as_ptr().add(i * 12).cast()),
                        _mm_loadl_epi64(c.as_ptr().cast()),
                    )
                };
                let p = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(p), pixel_order);
                let c = _mm256_permutevar8x32_epi32(_mm256_castsi128_si256(c), weight_order);
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(p, c));
            }
            let sum = _mm_add_epi32(
                _mm256_castsi256_si128(sum),
                _mm256_extracti128_si256::<1>(sum),
            );
            let sum = _mm_sra_epi32(_mm_add_epi32(sum, round), shift);
            let sum = _mm_packs_epi32(sum, sum);
            out[0] = _mm_extract_epi16::<0>(sum) as i16;
            out[1] = _mm_extract_epi16::<1>(sum) as i16;
            out[2] = _mm_extract_epi16::<2>(sum) as i16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row::PixelFormat;

    struct Pixels {
        info: ImageInfo,
        data: Vec<u8>,
        y: usize,
    }

    impl RowSource for Pixels {
        fn info(&self) -> ImageInfo {
            self.info
        }
        fn next_row(&mut self) -> Result<&[u8]> {
            let len = self.info.row_len();
            self.y += 1;
            Ok(&self.data[(self.y - 1) * len..][..len])
        }
    }

    fn pixels(width: usize, height: usize, format: PixelFormat, f: impl Fn(usize) -> u8) -> Pixels {
        let info = ImageInfo {
            width,
            height,
            format,
        };
        let data = (0..info.row_len() * height).map(f).collect();
        Pixels { info, data, y: 0 }
    }

    fn run(src: Pixels, w: usize, h: usize) -> Vec<u8> {
        let mut r = Resize::new(src, w, h);
        (0..h)
            .flat_map(|_| r.next_row().unwrap().to_vec())
            .collect()
    }

    /// Deterministic noise: the hardest input for overshoot and rounding.
    fn noise(i: usize) -> u8 {
        ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8
    }

    /// Whole-image, floating-point version of the same filter.
    fn reference(src: &Pixels, w: usize, h: usize) -> Vec<f64> {
        let axis = |n: usize, m: usize| -> Vec<Vec<f64>> {
            let scale = n as f64 / m as f64;
            let fs = scale.max(1.0);
            (0..m)
                .map(|i| {
                    let c = (i as f64 + 0.5) * scale;
                    let w: Vec<f64> = (0..n)
                        .map(|j| lanczos3((j as f64 + 0.5 - c) / fs))
                        .collect();
                    let s: f64 = w.iter().sum();
                    w.iter().map(|v| v / s).collect()
                })
                .collect()
        };
        let (sw, sh, ch) = (src.info.width, src.info.height, src.info.format.channels());
        let (wx, wy) = (axis(sw, w), axis(sh, h));
        let mut out = Vec::new();
        for wy in &wy {
            for wx in &wx {
                for c in 0..ch {
                    let mut v = 0.0;
                    for y in 0..sh {
                        for x in 0..sw {
                            v += wy[y] * wx[x] * f64::from(src.data[(y * sw + x) * ch + c]);
                        }
                    }
                    out.push(v.clamp(0.0, 255.0));
                }
            }
        }
        out
    }

    #[test]
    fn matches_float_reference() {
        for format in [PixelFormat::Rgb, PixelFormat::Luma] {
            for (sw, sh, w, h) in [
                (64, 48, 9, 7),
                (37, 53, 37, 20),
                (20, 11, 45, 30),
                (61, 5, 10, 17),
                (1, 1, 5, 4),
                (70, 90, 1, 1),
                (2, 3, 3, 2),
            ] {
                let src = pixels(sw, sh, format, noise);
                let expected = reference(&src, w, h);
                let got = run(src, w, h);
                assert_eq!(got.len(), expected.len());
                for (g, e) in got.iter().zip(expected) {
                    assert!(
                        (f64::from(*g) - e).abs() <= 0.75,
                        "{sw}x{sh}->{w}x{h}: {g} vs {e}"
                    );
                }
            }
        }
    }

    #[test]
    fn flat_colour_is_exact() {
        for value in [0, 1, 127, 254, 255] {
            for (w, h) in [(7, 5), (900, 3), (1, 1), (333, 222)] {
                let out = run(pixels(500, 300, PixelFormat::Rgb, |_| value), w, h);
                assert!(out.iter().all(|&v| v == value));
            }
        }
    }

    #[test]
    fn extreme_contrast_does_not_overflow() {
        // Checks the i16/i32 headroom; debug builds panic on overflow.
        for (w, h) in [(3, 3), (50, 50), (99, 101), (400, 300)] {
            run(
                pixels(100, 100, PixelFormat::Luma, |i| {
                    if noise(i) > 127 {
                        255
                    } else {
                        0
                    }
                }),
                w,
                h,
            );
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx2_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        for (sw, w) in [
            (1, 1),
            (1, 9),
            (5, 3),
            (64, 9),
            (301, 40),
            (301, 300),
            (50, 333),
            (4000, 7),
        ] {
            let weights = Weights::new(sw, w, TAP_ALIGN, 21);
            let mut padded: Vec<u8> = (0..sw * 3).map(noise).collect();
            padded.resize((sw + weights.stride) * 3 + LOAD_SLACK, 0);
            let (mut a, mut b) = (vec![0; w * 3], vec![0; w * 3]);
            horizontal_scalar::<3>(&padded, &weights, &mut a);
            // SAFETY: AVX2 support was checked above.
            unsafe { avx2::horizontal_rgb(&padded, &weights, &mut b) };
            assert_eq!(a, b, "{sw} -> {w}");
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx2_vertical_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        for (sh, h, len) in [
            (1, 4, 5),
            (40, 7, 16),
            (300, 41, 100),
            (30, 47, 33),
            (2, 3, 48),
        ] {
            let weights = Weights::new(sh, h, 1, 15);
            // More than the 255 << MID_BITS that a real row reaches.
            let ring: Vec<i16> = (0..len * weights.stride)
                .map(|i| i16::from(noise(i)) * 80 - 2000)
                .collect();
            for y in 0..h {
                let rows = weights.starts[y]..(weights.starts[y] + weights.stride).min(sh);
                let (mut a, mut b) = (vec![0; len], vec![0; len]);
                vertical_generic(&ring, rows.clone(), weights.row(y), weights.bits, &mut a, 0);
                // SAFETY: AVX2 support was checked above.
                unsafe { avx2::vertical(&ring, rows, weights.row(y), weights.bits, &mut b) };
                assert_eq!(a, b, "{sh} -> {h}, row {y}");
            }
        }
    }

    #[test]
    fn ring_only_holds_the_filter_window() {
        let r = Resize::new(pixels(60, 4000, PixelFormat::Luma, |_| 0), 8, 533);
        assert!(
            r.vertical.stride <= 47,
            "{} rows buffered",
            r.vertical.stride
        );
    }
}
