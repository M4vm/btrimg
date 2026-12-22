//! What rows with 16 bits per sample need instead of the usual stages.
//!
//! They exist only on the way from a 16-bit PNG to another one, so this code is
//! kept simple rather than fast.

use std::ops::Range;

use crate::limits::Budget;
use crate::resize::{float_weights, Queue, Scaler, Window};
use crate::row::{ImageInfo, RowSource};
use crate::Result;

pub(crate) fn load(row: &[u8]) -> impl DoubleEndedIterator<Item = u16> + '_ {
    row.as_chunks().0.iter().map(|&b| u16::from_ne_bytes(b))
}

pub(crate) fn store(values: impl IntoIterator<Item = u16>, out: &mut [u8]) {
    for (out, v) in out.as_chunks_mut().0.iter_mut().zip(values) {
        *out = v.to_ne_bytes();
    }
}

pub(crate) fn premultiply(row: &mut [u8], channels: usize) {
    for pixel in row.chunks_exact_mut(channels * 2) {
        let (colour, alpha) = pixel.split_at_mut((channels - 1) * 2);
        let a = u32::from(u16::from_ne_bytes([alpha[0], alpha[1]]));
        for c in colour.as_chunks_mut().0 {
            let v = u32::from(u16::from_ne_bytes(*c));
            *c = (((v * a + 32767) / 65535) as u16).to_ne_bytes();
        }
    }
}

pub(crate) fn unpremultiply(row: &mut [u8], channels: usize) {
    for pixel in row.chunks_exact_mut(channels * 2) {
        let (colour, alpha) = pixel.split_at_mut((channels - 1) * 2);
        let a = u64::from(u16::from_ne_bytes([alpha[0], alpha[1]]));
        for c in colour.as_chunks_mut().0 {
            let v = u64::from(u16::from_ne_bytes(*c));
            let v = (v * 65535 + a / 2).checked_div(a).unwrap_or(0);
            *c = (v.min(65535) as u16).to_ne_bytes();
        }
    }
}

/// Reduces the rows to 8 bits per sample.
pub(crate) struct Narrow<S> {
    source: S,
    row: Vec<u8>,
}

impl<S: RowSource> Narrow<S> {
    pub(crate) fn new(source: S) -> Self {
        Self {
            source,
            row: Vec::new(),
        }
    }
}

impl<S: RowSource> RowSource for Narrow<S> {
    fn info(&self) -> ImageInfo {
        let info = self.source.info();
        ImageInfo {
            format: info.format.narrow(),
            ..info
        }
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        self.row.clear();
        let row = load(self.source.next_row()?);
        self.row
            .extend(row.map(|v| ((u32::from(v) * 255 + 32767) / 65535) as u8));
        Ok(&self.row)
    }
}

/// The filter weights for each output position, all with the same number.
struct Weights {
    starts: Vec<usize>,
    values: Vec<f32>,
    stride: usize,
}

impl Weights {
    fn new(window: Window, dst: usize) -> Self {
        let weights = float_weights(window, dst);
        let stride = weights.iter().map(|(_, w)| w.len()).max().unwrap_or(1);
        let mut values = vec![0.0; stride * dst];
        for ((_, w), out) in weights.iter().zip(values.chunks_exact_mut(stride)) {
            for (out, &w) in out.iter_mut().zip(w) {
                *out = w as f32;
            }
        }
        Self {
            starts: weights.into_iter().map(|(start, _)| start).collect(),
            values,
            stride,
        }
    }

    fn row(&self, i: usize) -> &[f32] {
        &self.values[i * self.stride..][..self.stride]
    }
}

/// [`Scaler`] for 16-bit samples.
pub(crate) struct DeepScaler {
    channels: usize,
    row_len: usize,
    src_end: usize,
    horizontal: Weights,
    vertical: Weights,
    /// The source row, followed by zeros.
    padded: Vec<f32>,
    ring: Vec<f32>,
    sums: Vec<f32>,
    rows_read: usize,
    rows_written: usize,
}

impl DeepScaler {
    fn new(
        src_width: usize,
        channels: usize,
        (columns, lines): (Window, Window),
        width: usize,
        height: usize,
        budget: &mut Budget,
    ) -> Result<Self> {
        let (x_taps, y_taps) = (columns.max_taps(width, 1), lines.max_taps(height, 1));
        budget.claim(&[src_width + x_taps, channels, 4])?;
        budget.claim(&[width, channels, y_taps + 1, 4])?;
        // While building them there are two copies.
        budget.claim(&[width, x_taps, 12])?;
        budget.claim(&[height, y_taps, 12])?;
        let horizontal = Weights::new(columns, width);
        let vertical = Weights::new(lines, height);
        let row_len = width * channels;
        Ok(Self {
            channels,
            row_len,
            src_end: lines.to,
            padded: vec![0.0; (src_width + horizontal.stride) * channels],
            ring: vec![0.0; row_len * vertical.stride],
            sums: vec![0.0; row_len],
            horizontal,
            vertical,
            rows_read: 0,
            rows_written: 0,
        })
    }

    fn reach(&self) -> Range<usize> {
        let start = self.vertical.starts[self.rows_written];
        start..(start + self.vertical.stride).min(self.src_end)
    }

    fn push(&mut self, row: &[u8]) {
        if self.rows_read >= self.reach().start {
            for (out, v) in self.padded.iter_mut().zip(load(row)) {
                *out = f32::from(v);
            }
            let slot = self.rows_read % self.vertical.stride;
            let out = &mut self.ring[slot * self.row_len..][..self.row_len];
            match self.channels {
                1 => horizontal::<1>(&self.padded, &self.horizontal, out),
                2 => horizontal::<2>(&self.padded, &self.horizontal, out),
                3 => horizontal::<3>(&self.padded, &self.horizontal, out),
                _ => horizontal::<4>(&self.padded, &self.horizontal, out),
            }
        }
        self.rows_read += 1;
    }

    fn pull(&mut self, out: &mut [u8]) {
        self.sums.fill(0.0);
        for (y, &weight) in self.reach().zip(self.vertical.row(self.rows_written)) {
            let slot = y % self.vertical.stride;
            let row = &self.ring[slot * self.row_len..][..self.row_len];
            for (sum, v) in self.sums.iter_mut().zip(row) {
                *sum += v * weight;
            }
        }
        // `as` keeps it within the range.
        store(self.sums.iter().map(|v| (v + 0.5) as u16), out);
        self.rows_written += 1;
    }
}

fn horizontal<const CH: usize>(padded: &[f32], weights: &Weights, out: &mut [f32]) {
    let positions = weights.starts.iter().enumerate();
    for (out, (i, &start)) in out.as_chunks_mut::<CH>().0.iter_mut().zip(positions) {
        let mut sums = [0.0; CH];
        let pixels = padded[start * CH..].as_chunks::<CH>().0;
        for (pixel, weight) in pixels.iter().zip(weights.row(i)) {
            for (sum, v) in sums.iter_mut().zip(pixel) {
                *sum += v * weight;
            }
        }
        *out = sums;
    }
}

/// A scaler for rows of either depth.
pub(crate) enum AnyScaler {
    Usual(Scaler),
    Deep(DeepScaler),
}

impl AnyScaler {
    /// See [`Scaler::new`].
    pub(crate) fn new(
        from: ImageInfo,
        windows: (Window, Window),
        width: usize,
        height: usize,
        budget: &mut Budget,
    ) -> Result<Self> {
        let channels = from.format.channels();
        Ok(if from.format.is_deep() {
            let scaler = DeepScaler::new(from.width, channels, windows, width, height, budget)?;
            Self::Deep(scaler)
        } else {
            let scaler = Scaler::new(from.width, channels, windows, width, height, budget)?;
            Self::Usual(scaler)
        })
    }

    /// See [`Scaler::feed`].
    pub(crate) fn feed(&mut self, row: &[u8], out: &mut Queue) {
        match self {
            Self::Usual(scaler) => scaler.feed(row, out),
            Self::Deep(scaler) => {
                let height = scaler.vertical.starts.len();
                if scaler.rows_written == height {
                    return;
                }
                scaler.push(row);
                while scaler.rows_written < height && scaler.rows_read >= scaler.reach().end {
                    scaler.pull(out.add());
                }
            }
        }
    }

    pub(crate) fn needs_row(&self) -> bool {
        match self {
            Self::Usual(scaler) => scaler.needs_row(),
            Self::Deep(scaler) => scaler.rows_read < scaler.reach().end,
        }
    }

    pub(crate) fn push(&mut self, row: &[u8]) {
        match self {
            Self::Usual(scaler) => scaler.push(row),
            Self::Deep(scaler) => scaler.push(row),
        }
    }

    pub(crate) fn pull(&mut self, out: &mut [u8]) {
        match self {
            Self::Usual(scaler) => scaler.pull(out),
            Self::Deep(scaler) => scaler.pull(out),
        }
    }
}
