//! Streaming Lanczos3 resize.
//!
//! Each source row is resized horizontally as it arrives and kept in a ring
//! that holds only the rows the vertical filter can still reach.

use std::ops::Range;

use crate::deep::AnyScaler;
use crate::limits::Budget;
use crate::row::{ImageInfo, RowSource};
use crate::Result;

const LOBES: f64 = 3.0;
/// Horizontal taps are zero-padded to this multiple so the kernel has no tail.
const TAP_ALIGN: usize = 4;
/// The same for single planes, which are filtered 16 samples at a time.
const PLANE_TAP_ALIGN: usize = 16;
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

/// A stretch of source samples, which need not start on a whole one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Window {
    pub start: f64,
    pub len: f64,
    /// Samples the filter may read. These can reach past the window, which
    /// gives a smoother edge than stopping there.
    pub from: usize,
    pub to: usize,
}

impl Window {
    pub(crate) fn whole(len: usize) -> Self {
        Self {
            start: 0.0,
            len: len as f64,
            from: 0,
            to: len,
        }
    }

    /// Upper bound on the weights needed per output sample.
    pub(crate) fn max_taps(self, dst: usize, align: usize) -> usize {
        let support = LOBES * (self.len / dst as f64).max(1.0);
        ((2.0 * support).ceil() as usize + 2)
            .min(self.to - self.from)
            .next_multiple_of(align)
    }
}

/// Maps `window` onto `dst` samples. For each there is the first source sample it
/// uses, and the weights from there on.
pub(crate) fn float_weights(window: Window, dst: usize) -> Vec<(usize, Vec<f64>)> {
    let scale = window.len / dst as f64;
    let filter_scale = scale.max(1.0);
    let support = LOBES * filter_scale;
    (0..dst)
        .map(|i| {
            let centre = window.start + (i as f64 + 0.5) * scale;
            let start = ((centre - support).floor().max(0.0) as usize).max(window.from);
            let end = ((centre + support).ceil() as usize).min(window.to);
            let mut w: Vec<f64> = (start..end)
                .map(|j| lanczos3((j as f64 + 0.5 - centre) / filter_scale))
                .collect();
            let sum: f64 = w.iter().sum();
            w.iter_mut().for_each(|v| *v /= sum);
            (start, w)
        })
        .collect()
}

/// Fixed-point filter weights for every output position along one axis.
struct Weights {
    starts: Vec<usize>,
    last_start: usize,
    /// `stride` weights per output position.
    coeffs: Vec<i16>,
    stride: usize,
    bits: u32,
}

impl Weights {
    /// Maps `window` onto `dst` samples.
    fn new(window: Window, dst: usize, align: usize, max_bits: u32) -> Self {
        let windows = float_weights(window, dst);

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
            last_start: windows.iter().map(|(s, _)| *s).max().unwrap_or(0),
            starts: windows.iter().map(|(s, _)| *s).collect(),
            coeffs,
            stride,
            bits,
        }
    }

    /// Panics unless every sample the plane kernels load is there.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn assert_plane_fits(&self, padded: &[u8]) {
        assert!(self.stride.is_multiple_of(PLANE_TAP_ALIGN));
        assert!(self.coeffs.len() == self.starts.len() * self.stride);
        assert!(self.last_start + self.stride <= padded.len());
    }

    fn row(&self, i: usize) -> &[i16] {
        &self.coeffs[i * self.stride..][..self.stride]
    }
}

/// Resizes rows that are pushed in, one image or colour plane at a time.
pub(crate) struct Scaler {
    channels: usize,
    row_len: usize,
    /// Rows below this one are out of reach.
    src_end: usize,
    horizontal: Weights,
    vertical: Weights,
    /// Copy of the source row followed by zeros, so the kernels can always
    /// read `horizontal.stride` pixels.
    padded: Vec<u8>,
    /// `vertical.stride` rows; source row `y` lives at `y % stride`.
    ring: Vec<i16>,
    rows_read: usize,
    rows_written: usize,
}

impl Scaler {
    /// Scales the given part of a `src_width` wide source to `width` by
    /// `height`, neither of which may be zero.
    pub(crate) fn new(
        src_width: usize,
        channels: usize,
        (columns, lines): (Window, Window),
        width: usize,
        height: usize,
        budget: &mut Budget,
    ) -> Result<Self> {
        let align = if channels == 1 {
            PLANE_TAP_ALIGN
        } else {
            TAP_ALIGN
        };
        let (x_taps, y_taps) = (columns.max_taps(width, align), lines.max_taps(height, 1));
        // Two bytes per ring sample, and ten per weight while building them.
        budget.claim(&[width, channels, y_taps, 2])?;
        budget.claim(&[width, x_taps, 10])?;
        budget.claim(&[height, y_taps, 10])?;
        // The caps keep both passes inside i32 for any overshoot Lanczos makes.
        let horizontal = Weights::new(columns, width, align, 21);
        let vertical = Weights::new(lines, height, 1, 15);
        let row_len = width * channels;
        Ok(Self {
            channels,
            row_len,
            src_end: lines.to,
            padded: vec![0; (src_width + horizontal.stride) * channels + LOAD_SLACK],
            ring: vec![0; row_len * vertical.stride],
            horizontal,
            vertical,
            rows_read: 0,
            rows_written: 0,
        })
    }

    fn reach(&self) -> std::ops::Range<usize> {
        let start = self.vertical.starts[self.rows_written];
        start..(start + self.vertical.stride).min(self.src_end)
    }

    /// Takes the next source row, whether or not it is needed, and adds the
    /// output rows it completes to `out`.
    pub(crate) fn feed(&mut self, row: &[u8], out: &mut Queue) {
        let height = self.vertical.starts.len();
        if self.rows_written == height {
            return;
        }
        self.push(row);
        while self.rows_written < height && !self.needs_row() {
            self.pull(out.add());
        }
    }

    /// Whether the next output row needs another source row first.
    pub(crate) fn needs_row(&self) -> bool {
        self.rows_read < self.reach().end
    }

    /// Takes the next source row. Only call this when `needs_row` says so.
    pub(crate) fn push(&mut self, row: &[u8]) {
        // Rows above the window are only counted.
        if self.rows_read >= self.reach().start {
            self.padded[..row.len()].copy_from_slice(row);
            let slot = self.rows_read % self.vertical.stride;
            let out = &mut self.ring[slot * self.row_len..][..self.row_len];
            horizontal_pass(&self.padded, self.channels, &self.horizontal, out);
        }
        self.rows_read += 1;
    }

    /// Writes the next output row, once `needs_row` is false.
    pub(crate) fn pull(&mut self, out: &mut [u8]) {
        let y = self.rows_written;
        vertical_pass(
            &self.ring,
            self.reach(),
            self.vertical.row(y),
            self.vertical.bits,
            out,
        );
        self.rows_written += 1;
    }
}

/// Finished rows that wait to be collected.
pub(crate) struct Queue {
    data: Vec<u8>,
    row_len: usize,
    /// Where the next row to collect starts.
    next: usize,
}

impl Queue {
    pub(crate) fn new(row_len: usize) -> Self {
        Self {
            data: Vec::new(),
            row_len,
            next: 0,
        }
    }

    /// Gets ready to hold this many rows at once.
    pub(crate) fn reserve(&mut self, rows: usize, budget: &mut Budget) -> Result<()> {
        budget.claim(&[rows, self.row_len])?;
        self.data.reserve_exact(rows * self.row_len);
        Ok(())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.next == self.data.len()
    }

    /// Adds a row for the caller to fill.
    pub(crate) fn add(&mut self) -> &mut [u8] {
        // Some rows can always be waiting, so do not rely on it running empty.
        // Moving no more than was collected keeps this cheap.
        if self.next > 0 && self.next * 2 >= self.data.len() {
            self.data.drain(..self.next);
            self.next = 0;
        }
        let start = self.data.len();
        self.data.resize(start + self.row_len, 0);
        &mut self.data[start..]
    }

    /// The oldest row. There has to be one.
    pub(crate) fn take(&mut self) -> &[u8] {
        let start = self.next;
        self.next += self.row_len;
        &self.data[start..self.next]
    }
}

pub(crate) struct Resize<S> {
    source: S,
    info: ImageInfo,
    scaler: AnyScaler,
    out: Vec<u8>,
}

impl<S: RowSource> Resize<S> {
    /// The windows must lie inside the source.
    pub(crate) fn new(
        source: S,
        windows: (Window, Window),
        width: usize,
        height: usize,
        budget: &mut Budget,
    ) -> Result<Self> {
        let src = source.info();
        let info = ImageInfo {
            width,
            height,
            format: src.format,
        };
        let scaler = AnyScaler::new(src, windows, width, height, budget)?;
        Ok(Self {
            source,
            info,
            scaler,
            out: vec![0; info.row_len()],
        })
    }
}

impl<S: RowSource> RowSource for Resize<S> {
    fn info(&self) -> ImageInfo {
        self.info
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        while self.scaler.needs_row() {
            self.scaler.push(self.source.next_row()?);
        }
        self.scaler.pull(&mut self.out);
        Ok(&self.out)
    }
}

fn horizontal_pass(padded: &[u8], channels: usize, weights: &Weights, out: &mut [i16]) {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if simd::available() {
        // SAFETY: the CPU features were just checked.
        unsafe {
            match channels {
                1 => return simd::horizontal_plane(padded, weights, out),
                3 => return simd::horizontal::<3>(padded, weights, out),
                4 => return simd::horizontal::<4>(padded, weights, out),
                _ => {}
            }
        }
    }
    match channels {
        4 => horizontal_scalar::<4>(padded, weights, out),
        3 => horizontal_scalar::<3>(padded, weights, out),
        2 => horizontal_scalar::<2>(padded, weights, out),
        _ => horizontal_scalar::<1>(padded, weights, out),
    }
}

fn vertical_pass(ring: &[i16], rows: Range<usize>, coeffs: &[i16], bits: u32, out: &mut [u8]) {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if simd::available() {
        // SAFETY: the CPU features were just checked.
        return unsafe { simd::vertical(ring, rows, coeffs, bits, out) };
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

/// AVX2 kernels. They give exactly the same results as the portable ones.
#[cfg(target_arch = "x86_64")]
mod simd {
    use std::arch::x86_64::*;
    use std::ops::Range;

    use super::{vertical_generic, Weights, LOAD_SLACK, MID_BITS, PLANE_TAP_ALIGN};

    pub(super) fn available() -> bool {
        std::arch::is_x86_feature_detected!("avx2")
    }

    /// Filters one plane, making four output samples per step.
    #[target_feature(enable = "avx2")]
    pub(super) fn horizontal_plane(padded: &[u8], weights: &Weights, out: &mut [i16]) {
        let stride = weights.stride;
        weights.assert_plane_fits(padded);
        let shift = weights.bits - MID_BITS;
        let round = _mm_set1_epi32(1 << (shift - 1));
        let shift = _mm_cvtsi32_si128(shift as i32);
        let finish = |[a, b, c, d]: [__m256i; 4]| {
            let v = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
            let v = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            let v = _mm_sra_epi32(_mm_add_epi32(v, round), shift);
            _mm_packs_epi32(v, v)
        };
        let sum = |start: usize, coeffs: *const i16| {
            let mut sum = _mm256_setzero_si256();
            for k in (0..stride).step_by(PLANE_TAP_ALIGN) {
                // SAFETY: `start` is one of `weights.starts`, so by the check above,
                // `start + stride` is within `padded`. `coeffs` points at the
                // `stride` weights that go with it.
                let (p, c) = unsafe {
                    (
                        _mm_loadu_si128(padded.as_ptr().add(start + k).cast()),
                        _mm256_loadu_si256(coeffs.add(k).cast()),
                    )
                };
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_cvtepu8_epi16(p), c));
            }
            sum
        };

        let mut starts = weights.starts.chunks_exact(4);
        let mut coeffs = weights.coeffs.chunks_exact(4 * stride);
        let mut blocks = out.chunks_exact_mut(4);
        for ((s, c), out) in (&mut starts).zip(&mut coeffs).zip(&mut blocks) {
            let c = c.as_ptr();
            // SAFETY: the chunk holds the weights of four samples.
            let sums = unsafe {
                [
                    sum(s[0], c),
                    sum(s[1], c.add(stride)),
                    sum(s[2], c.add(2 * stride)),
                    sum(s[3], c.add(3 * stride)),
                ]
            };
            // SAFETY: `out` is exactly 8 bytes.
            unsafe { _mm_storel_epi64(out.as_mut_ptr().cast(), finish(sums)) };
        }
        let coeffs = coeffs.remainder().chunks_exact(stride);
        for ((&s, c), out) in starts
            .remainder()
            .iter()
            .zip(coeffs)
            .zip(blocks.into_remainder())
        {
            let zero = _mm256_setzero_si256();
            *out = _mm_extract_epi16::<0>(finish([sum(s, c.as_ptr()), zero, zero, zero])) as i16;
        }
    }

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

    /// Filters four RGB or RGBA pixels per step, all channels at once.
    #[target_feature(enable = "avx2")]
    pub(super) fn horizontal<const CH: usize>(padded: &[u8], weights: &Weights, out: &mut [i16]) {
        const { assert!(CH == 3 || CH == 4) };
        // Pixels 0,1 go to the low lane and 2,3 to the high lane, widened to
        // i16 and paired per channel: r0 r1 g0 g1 b0 b1 a0 a1.
        let pixel_order = if CH == 3 {
            _mm256_setr_epi8(
                0, -1, 3, -1, 1, -1, 4, -1, 2, -1, 5, -1, -1, -1, -1, -1, //
                6, -1, 9, -1, 7, -1, 10, -1, 8, -1, 11, -1, -1, -1, -1, -1,
            )
        } else {
            _mm256_setr_epi8(
                0, -1, 4, -1, 1, -1, 5, -1, 2, -1, 6, -1, 3, -1, 7, -1, //
                8, -1, 12, -1, 9, -1, 13, -1, 10, -1, 14, -1, 11, -1, 15, -1,
            )
        };
        // Weights 0,1 fill the low lane and 2,3 the high lane.
        let weight_order = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
        let shift = weights.bits - MID_BITS;
        let round = _mm_set1_epi32(1 << (shift - 1));
        let shift = _mm_cvtsi32_si128(shift as i32);

        let rows = weights.coeffs.chunks_exact(weights.stride);
        for ((&start, coeffs), out) in weights
            .starts
            .iter()
            .zip(rows)
            .zip(out.chunks_exact_mut(CH))
        {
            let pixels = &padded[start * CH..][..weights.stride * CH + LOAD_SLACK];
            let mut sum = _mm256_setzero_si256();
            for (i, c) in coeffs.chunks_exact(4).enumerate() {
                // SAFETY: the load covers 16 bytes from 4 * CH * i. `i` is below
                // stride / 4, so it ends within stride * CH + LOAD_SLACK, the
                // length of `pixels`. `c` holds exactly 8 bytes.
                let (p, c) = unsafe {
                    (
                        _mm_loadu_si128(pixels.as_ptr().add(i * 4 * CH).cast()),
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
            if CH == 4 {
                out[3] = _mm_extract_epi16::<3>(sum) as i16;
            }
        }
    }
}

/// NEON kernels. They give exactly the same results as the portable ones.
#[cfg(target_arch = "aarch64")]
mod simd {
    use std::arch::aarch64::*;
    use std::ops::Range;

    use super::{vertical_generic, Weights, LOAD_SLACK, MID_BITS, PLANE_TAP_ALIGN};

    pub(super) fn available() -> bool {
        std::arch::is_aarch64_feature_detected!("neon")
    }

    #[target_feature(enable = "neon")]
    pub(super) fn vertical(
        ring: &[i16],
        rows: Range<usize>,
        coeffs: &[i16],
        bits: u32,
        out: &mut [u8],
    ) {
        let len = out.len();
        let slots = coeffs.len();
        let taps: Vec<(&[i16], i16)> = rows
            .clone()
            .zip(coeffs)
            .map(|(y, &c)| (&ring[(y % slots) * len..][..len], c))
            .collect();
        let shift = bits + MID_BITS;
        let round = vdupq_n_s32(1 << (shift - 1));
        let shift = vdupq_n_s32(-(shift as i32));

        let whole = len / 8 * 8;
        for (block, out) in out[..whole].chunks_exact_mut(8).enumerate() {
            let x = block * 8;
            let (mut low, mut high) = (round, round);
            for &(row, c) in &taps {
                // SAFETY: `row` holds `len` samples and x + 8 <= len.
                let v = unsafe { vld1q_s16(row.as_ptr().add(x)) };
                low = vmlal_n_s16(low, vget_low_s16(v), c);
                high = vmlal_high_n_s16(high, v, c);
            }
            let v = vcombine_s16(
                vqmovn_s32(vshlq_s32(low, shift)),
                vqmovn_s32(vshlq_s32(high, shift)),
            );
            // SAFETY: `out` is exactly 8 bytes.
            unsafe { vst1_u8(out.as_mut_ptr(), vqmovun_s16(v)) };
        }
        vertical_generic(ring, rows, coeffs, bits, out, whole);
    }

    /// Filters one plane.
    #[target_feature(enable = "neon")]
    pub(super) fn horizontal_plane(padded: &[u8], weights: &Weights, out: &mut [i16]) {
        let stride = weights.stride;
        weights.assert_plane_fits(padded);
        let shift = weights.bits - MID_BITS;
        let rows = weights.coeffs.chunks_exact(stride);
        for ((&start, coeffs), out) in weights.starts.iter().zip(rows).zip(out) {
            let pixels = &padded[start..][..stride];
            let (mut a, mut b) = (vdupq_n_s32(0), vdupq_n_s32(0));
            for k in (0..stride).step_by(PLANE_TAP_ALIGN) {
                // SAFETY: both slices hold `stride` items, a multiple of 16.
                let (p, c, d) = unsafe {
                    (
                        vld1q_u8(pixels.as_ptr().add(k)),
                        vld1q_s16(coeffs.as_ptr().add(k)),
                        vld1q_s16(coeffs.as_ptr().add(k + 8)),
                    )
                };
                let low = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p)));
                let high = vreinterpretq_s16_u16(vmovl_high_u8(p));
                a = vmlal_s16(a, vget_low_s16(low), vget_low_s16(c));
                b = vmlal_high_s16(b, low, c);
                a = vmlal_s16(a, vget_low_s16(high), vget_low_s16(d));
                b = vmlal_high_s16(b, high, d);
            }
            let sum = vaddvq_s32(vaddq_s32(a, b)) + (1 << (shift - 1));
            *out = (sum >> shift).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        }
    }

    /// Filters four RGB or RGBA pixels per step, all channels at once.
    #[target_feature(enable = "neon")]
    pub(super) fn horizontal<const CH: usize>(padded: &[u8], weights: &Weights, out: &mut [i16]) {
        const { assert!(CH == 3 || CH == 4) };
        // Groups four samples of each channel: r r r r g g g g ...
        let order: [u8; 16] = if CH == 3 {
            [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11, 255, 255, 255, 255]
        } else {
            [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
        };
        // SAFETY: `order` is exactly 16 bytes.
        let order = unsafe { vld1q_u8(order.as_ptr()) };
        let shift = weights.bits - MID_BITS;
        let round = vdupq_n_s32(1 << (shift - 1));
        let shift = vdupq_n_s32(-(shift as i32));
        let rows = weights.coeffs.chunks_exact(weights.stride);
        for ((&start, coeffs), out) in weights
            .starts
            .iter()
            .zip(rows)
            .zip(out.chunks_exact_mut(CH))
        {
            let pixels = &padded[start * CH..][..weights.stride * CH + LOAD_SLACK];
            let mut sums = [vdupq_n_s32(0); 4];
            for (i, c) in coeffs.chunks_exact(4).enumerate() {
                // SAFETY: the load covers 16 bytes from 4 * CH * i. `i` is below
                // stride / 4, so it ends within stride * CH + LOAD_SLACK, the
                // length of `pixels`. `c` holds exactly four weights.
                let (p, c) = unsafe {
                    (
                        vld1q_u8(pixels.as_ptr().add(i * 4 * CH)),
                        vld1_s16(c.as_ptr()),
                    )
                };
                let p = vqtbl1q_u8(p, order);
                let low = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p)));
                let high = vreinterpretq_s16_u16(vmovl_high_u8(p));
                sums[0] = vmlal_s16(sums[0], vget_low_s16(low), c);
                sums[1] = vmlal_s16(sums[1], vget_high_s16(low), c);
                sums[2] = vmlal_s16(sums[2], vget_low_s16(high), c);
                sums[3] = vmlal_s16(sums[3], vget_high_s16(high), c);
            }
            let sum = vpaddq_s32(vpaddq_s32(sums[0], sums[1]), vpaddq_s32(sums[2], sums[3]));
            let four = vqmovn_s32(vshlq_s32(vaddq_s32(sum, round), shift));
            let mut all = [0i16; 4];
            // SAFETY: `all` is exactly 8 bytes.
            unsafe { vst1_s16(all.as_mut_ptr(), four) };
            out.copy_from_slice(&all[..CH]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::limits::Limits;
    use crate::row::{PixelFormat, Pixels};

    fn resize(src: Pixels, w: usize, h: usize) -> Resize<Pixels> {
        let whole = (
            Window::whole(src.info.width),
            Window::whole(src.info.height),
        );
        Resize::new(src, whole, w, h, &mut Budget::new(Limits::default())).unwrap()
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
        let mut r = resize(src, w, h);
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
        for format in [
            PixelFormat::Rgb,
            PixelFormat::Luma,
            PixelFormat::LumaA,
            PixelFormat::Rgba,
        ] {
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
    fn a_queue_that_never_runs_empty_stays_small() {
        let mut queue = Queue::new(3);
        queue.add().fill(0);
        queue.add().fill(1);
        for i in 0..200 {
            assert_eq!(queue.take(), [i; 3]);
            queue.add().fill(i + 2);
            assert!(!queue.is_empty());
            assert!(queue.data.len() <= 6 * 3);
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
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn simd_matches_scalar() {
        if !simd::available() {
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
            let weights = Weights::new(Window::whole(sw), w, PLANE_TAP_ALIGN, 21);
            for ch in [1, 3, 4] {
                let mut padded: Vec<u8> = (0..sw * ch).map(noise).collect();
                padded.resize((sw + weights.stride) * ch + LOAD_SLACK, 0);
                let (mut a, mut b) = (vec![0; w * ch], vec![0; w * ch]);
                // SAFETY: the CPU features were checked above.
                unsafe {
                    match ch {
                        1 => {
                            horizontal_scalar::<1>(&padded, &weights, &mut a);
                            simd::horizontal_plane(&padded, &weights, &mut b);
                        }
                        3 => {
                            horizontal_scalar::<3>(&padded, &weights, &mut a);
                            simd::horizontal::<3>(&padded, &weights, &mut b);
                        }
                        _ => {
                            horizontal_scalar::<4>(&padded, &weights, &mut a);
                            simd::horizontal::<4>(&padded, &weights, &mut b);
                        }
                    }
                }
                assert_eq!(a, b, "{sw} -> {w}, {ch} channels");
            }
        }
    }

    #[test]
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn simd_vertical_matches_scalar() {
        if !simd::available() {
            return;
        }
        for (sh, h, len) in [
            (1, 4, 5),
            (40, 7, 16),
            (300, 41, 100),
            (30, 47, 33),
            (2, 3, 48),
        ] {
            let weights = Weights::new(Window::whole(sh), h, 1, 15);
            // More than the 255 << MID_BITS that a real row reaches.
            let ring: Vec<i16> = (0..len * weights.stride)
                .map(|i| i16::from(noise(i)) * 80 - 2000)
                .collect();
            for y in 0..h {
                let rows = weights.starts[y]..(weights.starts[y] + weights.stride).min(sh);
                let (mut a, mut b) = (vec![0; len], vec![0; len]);
                vertical_generic(&ring, rows.clone(), weights.row(y), weights.bits, &mut a, 0);
                // SAFETY: the CPU features were checked above.
                unsafe { simd::vertical(&ring, rows, weights.row(y), weights.bits, &mut b) };
                assert_eq!(a, b, "{sh} -> {h}, row {y}");
            }
        }
    }

    #[test]
    fn a_whole_pixel_window_picks_those_pixels() {
        // Same size, offset by whole pixels: the filter is then exact.
        let src = pixels(40, 30, PixelFormat::Rgb, noise);
        let expected: Vec<u8> = (12..17)
            .flat_map(|y| src.data[(y * 40 + 7) * 3..(y * 40 + 18) * 3].to_vec())
            .collect();
        let window = (
            Window {
                start: 7.0,
                len: 11.0,
                ..Window::whole(40)
            },
            Window {
                start: 12.0,
                len: 5.0,
                ..Window::whole(30)
            },
        );
        let mut r = Resize::new(src, window, 11, 5, &mut Budget::new(Limits::default())).unwrap();
        let got: Vec<u8> = (0..5)
            .flat_map(|_| r.next_row().unwrap().to_vec())
            .collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn ring_only_holds_the_filter_window() {
        let r = resize(pixels(60, 4000, PixelFormat::Luma, |_| 0), 8, 533);
        let AnyScaler::Usual(scaler) = &r.scaler else {
            unreachable!("these are 8 bits");
        };
        assert!(
            scaler.vertical.stride <= 47,
            "{} rows buffered",
            scaler.vertical.stride
        );
    }
}
