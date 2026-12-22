//! Blur, sharpen and grayscale.

use crate::deep::{load, store};
use crate::limits::Budget;
use crate::row::{ImageInfo, PixelFormat, RowSource};
use crate::Result;

/// The widest blur that can be asked for.
pub(crate) const MAX_SIGMA: f32 = 100.0;

fn to_floats(row: &[u8], deep: bool, out: &mut Vec<f32>) {
    out.clear();
    if deep {
        out.extend(load(row).map(f32::from));
    } else {
        out.extend(row.iter().map(|&v| f32::from(v)));
    }
}

/// `as` keeps the values within the range.
fn from_floats(row: &[f32], deep: bool, out: &mut [u8]) {
    if deep {
        store(row.iter().map(|v| (v + 0.5) as u16), out);
    } else {
        for (out, v) in out.iter_mut().zip(row) {
            *out = (v + 0.5) as u8;
        }
    }
}

/// A streaming Gaussian blur of rows of numbers. Past the sides, the outermost
/// pixels repeat.
struct Gaussian {
    /// The weights from the middle outwards.
    weights: Vec<f32>,
    height: usize,
    row_len: usize,
    channels: usize,
    padded: Vec<f32>,
    /// Rows blurred sideways; row `y` is at `y % (2 * radius + 1)`.
    ring: Vec<f32>,
    rows_read: usize,
    rows_written: usize,
}

impl Gaussian {
    fn new(
        sigma: f32,
        (width, height): (usize, usize),
        channels: usize,
        budget: &mut Budget,
    ) -> Result<Self> {
        let radius = (sigma * 3.0).ceil() as usize;
        let mut weights: Vec<f32> = (0..=radius)
            .map(|i| (-0.5 * (i as f32 / sigma).powi(2)).exp())
            .collect();
        let sum = weights[0] + 2.0 * weights[1..].iter().sum::<f32>();
        weights.iter_mut().for_each(|w| *w /= sum);
        let row_len = width * channels;
        budget.claim(&[width + 2 * radius, channels, 4])?;
        budget.claim(&[row_len, 2 * radius + 1, 4])?;
        Ok(Self {
            weights,
            height,
            row_len,
            channels,
            padded: vec![0.0; row_len + 2 * radius * channels],
            ring: vec![0.0; row_len * (2 * radius + 1)],
            rows_read: 0,
            rows_written: 0,
        })
    }

    fn radius(&self) -> usize {
        self.weights.len() - 1
    }

    fn needs_row(&self) -> bool {
        self.rows_read < (self.rows_written + self.radius() + 1).min(self.height)
    }

    fn row(&self, y: usize) -> &[f32] {
        let slot = y % (2 * self.radius() + 1);
        &self.ring[slot * self.row_len..][..self.row_len]
    }

    fn push(&mut self, row: &[f32]) {
        let (n, radius) = (self.channels, self.radius());
        let (before, rest) = self.padded.split_at_mut(radius * n);
        let (middle, after) = rest.split_at_mut(self.row_len);
        middle.copy_from_slice(row);
        for p in before.chunks_exact_mut(n) {
            p.copy_from_slice(&row[..n]);
        }
        for p in after.chunks_exact_mut(n) {
            p.copy_from_slice(&row[self.row_len - n..]);
        }
        let slot = self.rows_read % (2 * radius + 1);
        let out = &mut self.ring[slot * self.row_len..][..self.row_len];
        // One weight at a time for the whole row, which vectorises well.
        for (out, v) in out.iter_mut().zip(&*middle) {
            *out = v * self.weights[0];
        }
        for (i, weight) in self.weights.iter().enumerate().skip(1) {
            let left = &self.padded[(radius - i) * n..];
            let right = &self.padded[(radius + i) * n..];
            for ((out, a), b) in out.iter_mut().zip(left).zip(right) {
                *out += (a + b) * weight;
            }
        }
        self.rows_read += 1;
    }

    /// Once `needs_row` is false.
    fn pull(&mut self, out: &mut [f32]) {
        let y = self.rows_written;
        for (out, v) in out.iter_mut().zip(self.row(y)) {
            *out = v * self.weights[0];
        }
        for (i, weight) in self.weights.iter().enumerate().skip(1) {
            let above = self.row(y.saturating_sub(i));
            let below = self.row((y + i).min(self.height - 1));
            for ((out, a), b) in out.iter_mut().zip(above).zip(below) {
                *out += (a + b) * weight;
            }
        }
        self.rows_written += 1;
    }
}

/// Blurs every channel. Colours have to be premultiplied.
pub(crate) struct Blur<S> {
    source: S,
    info: ImageInfo,
    gaussian: Gaussian,
    floats: Vec<f32>,
    out: Vec<u8>,
}

impl<S: RowSource> Blur<S> {
    pub(crate) fn new(source: S, sigma: f32, budget: &mut Budget) -> Result<Self> {
        let mut info = source.info();
        let size = (info.width, info.height);
        let gaussian = Gaussian::new(sigma, size, info.format.channels(), budget)?;
        if info.format == PixelFormat::YCbCrRepeated {
            // The repeated samples are different now.
            info.format = PixelFormat::YCbCr;
        }
        Ok(Self {
            source,
            info,
            gaussian,
            floats: Vec::new(),
            out: vec![0; info.row_len()],
        })
    }
}

impl<S: RowSource> RowSource for Blur<S> {
    fn info(&self) -> ImageInfo {
        self.info
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        let deep = self.info.format.is_deep();
        while self.gaussian.needs_row() {
            to_floats(self.source.next_row()?, deep, &mut self.floats);
            self.gaussian.push(&self.floats);
        }
        self.floats.resize(self.gaussian.row_len, 0.0);
        self.gaussian.pull(&mut self.floats);
        from_floats(&self.floats, deep, &mut self.out);
        Ok(&self.out)
    }
}

/// Weights of red, green and blue in brightness, the same as in JPEG.
const LUMA: [f32; 3] = [0.299, 0.587, 0.114];

fn luma(pixel: &[f32]) -> f32 {
    pixel[0] * LUMA[0] + pixel[1] * LUMA[1] + pixel[2] * LUMA[2]
}

/// Adds the difference to a blurred copy. Only brightness changes, as coloured
/// edges would get a rim otherwise.
pub(crate) struct Sharpen<S> {
    source: S,
    info: ImageInfo,
    amount: f32,
    gaussian: Gaussian,
    /// The source rows that the blur has seen but were not handed out. Row `y` is at
    /// `y % (radius + 1)`.
    waiting: Vec<f32>,
    floats: Vec<f32>,
    /// Brightness, and alpha if there is any.
    luma: Vec<f32>,
    out: Vec<u8>,
}

impl<S: RowSource> Sharpen<S> {
    pub(crate) fn new(source: S, sigma: f32, amount: f32, budget: &mut Budget) -> Result<Self> {
        let info = source.info();
        let planes = if info.format.has_alpha() { 2 } else { 1 };
        let gaussian = Gaussian::new(sigma, (info.width, info.height), planes, budget)?;
        let samples = info.width * info.format.channels();
        budget.claim(&[samples, gaussian.radius() + 1, 4])?;
        Ok(Self {
            source,
            info,
            amount,
            waiting: vec![0.0; samples * (gaussian.radius() + 1)],
            gaussian,
            floats: Vec::new(),
            luma: Vec::new(),
            out: vec![0; info.row_len()],
        })
    }

    /// Brightness times alpha, and alpha, or just brightness.
    fn read_luma(row: &[f32], format: PixelFormat, out: &mut Vec<f32>) {
        out.clear();
        let pixels = row.chunks_exact(format.channels());
        match format.narrow() {
            PixelFormat::Luma => out.extend_from_slice(row),
            PixelFormat::LumaA => out.extend(pixels.flat_map(|p| [p[0] * p[1], p[1]])),
            PixelFormat::Rgb => out.extend(pixels.map(luma)),
            PixelFormat::Rgba => out.extend(pixels.flat_map(|p| [luma(p) * p[3], p[3]])),
            _ => out.extend(pixels.map(|p| p[0])),
        }
    }
}

impl<S: RowSource> RowSource for Sharpen<S> {
    fn info(&self) -> ImageInfo {
        self.info
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        let format = self.info.format;
        let (deep, channels) = (format.is_deep(), format.channels());
        let samples = self.info.width * channels;
        let slots = self.gaussian.radius() + 1;
        while self.gaussian.needs_row() {
            to_floats(self.source.next_row()?, deep, &mut self.floats);
            let slot = self.gaussian.rows_read % slots;
            self.waiting[slot * samples..][..samples].copy_from_slice(&self.floats);
            Self::read_luma(&self.floats, format, &mut self.luma);
            self.gaussian.push(&self.luma);
        }
        let slot = self.gaussian.rows_written % slots;
        let row = &mut self.waiting[slot * samples..][..samples];
        self.luma.resize(self.gaussian.row_len, 0.0);
        self.gaussian.pull(&mut self.luma);
        let planes = self.gaussian.channels;
        // Brightness and tint are apart in YCbCr. In RGB it is in all three.
        let colours = match format.narrow() {
            PixelFormat::Rgb | PixelFormat::Rgba => 3,
            _ => 1,
        };
        for (p, blurred) in row
            .chunks_exact_mut(channels)
            .zip(self.luma.chunks_exact(planes))
        {
            let blurred = match blurred {
                [v, a] if *a > 0.0 => v / a,
                [_, _] => continue,
                v => v[0],
            };
            let own = if colours == 3 { luma(p) } else { p[0] };
            let change = (own - blurred) * self.amount;
            p[..colours].iter_mut().for_each(|c| *c += change);
        }
        from_floats(row, deep, &mut self.out);
        Ok(&self.out)
    }
}

/// Drops the colours.
pub(crate) struct Gray<S> {
    source: S,
    row: Vec<u8>,
}

impl<S: RowSource> Gray<S> {
    /// `source` must not be ink.
    pub(crate) fn new(source: S) -> Self {
        let mut gray = Self {
            source,
            row: Vec::new(),
        };
        gray.row = vec![0; gray.info().row_len()];
        gray
    }
}

impl<S: RowSource> RowSource for Gray<S> {
    fn info(&self) -> ImageInfo {
        let info = self.source.info();
        ImageInfo {
            format: match info.format {
                PixelFormat::Rgba => PixelFormat::LumaA,
                PixelFormat::Rgb16 => PixelFormat::Luma16,
                PixelFormat::Rgba16 => PixelFormat::LumaA16,
                gray if gray.is_gray() => gray,
                _ => PixelFormat::Luma,
            },
            ..info
        }
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        fn mix(r: impl Into<u64>, g: impl Into<u64>, b: impl Into<u64>) -> u64 {
            // The same numbers as for JPEG.
            (19595 * r.into() + 38470 * g.into() + 7471 * b.into() + (1 << 15)) >> 16
        }
        let from = self.source.info().format;
        let to = self.info().format;
        let row = self.source.next_row()?;
        let pixels = row.chunks_exact(from.bytes());
        let out = self.row.chunks_exact_mut(to.bytes());
        match from {
            PixelFormat::Rgb | PixelFormat::Rgba => {
                for (out, p) in out.zip(pixels) {
                    out[0] = mix(p[0], p[1], p[2]) as u8;
                    out[1..].copy_from_slice(&p[3..]);
                }
            }
            PixelFormat::Rgb16 | PixelFormat::Rgba16 => {
                for (out, p) in out.zip(pixels) {
                    let at = |i| u16::from_ne_bytes([p[i], p[i + 1]]);
                    let gray = mix(at(0), at(2), at(4)) as u16;
                    out[..2].copy_from_slice(&gray.to_ne_bytes());
                    out[2..].copy_from_slice(&p[6..]);
                }
            }
            PixelFormat::YCbCr | PixelFormat::YCbCrRepeated => {
                for (out, p) in out.zip(pixels) {
                    out[0] = p[0];
                }
            }
            _ => self.row.copy_from_slice(row),
        }
        Ok(&self.row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::limits::Limits;
    use crate::row::Pixels;

    const FORMATS: [PixelFormat; 9] = [
        PixelFormat::Luma,
        PixelFormat::LumaA,
        PixelFormat::Rgb,
        PixelFormat::Rgba,
        PixelFormat::YCbCr,
        PixelFormat::Luma16,
        PixelFormat::LumaA16,
        PixelFormat::Rgb16,
        PixelFormat::Rgba16,
    ];

    fn image(width: usize, height: usize, format: PixelFormat, f: impl Fn(usize) -> u8) -> Pixels {
        let info = ImageInfo {
            width,
            height,
            format,
        };
        let data = (0..info.row_len() * height).map(f).collect();
        Pixels { info, data, y: 0 }
    }

    fn all(mut source: impl RowSource) -> Vec<u8> {
        (0..source.info().height)
            .flat_map(|_| source.next_row().unwrap().to_vec())
            .collect()
    }

    fn budget() -> Budget {
        Budget::new(Limits::default())
    }

    #[test]
    fn flat_pictures_do_not_change() {
        for format in FORMATS {
            for (w, h) in [(1, 1), (1, 40), (40, 1), (9, 7)] {
                for sigma in [0.3, 1.0, 6.0] {
                    let flat = || image(w, h, format, |_| 77);
                    let same = flat().data;
                    assert_eq!(all(Blur::new(flat(), sigma, &mut budget()).unwrap()), same);
                    let sharp = Sharpen::new(flat(), sigma, 2.0, &mut budget()).unwrap();
                    assert_eq!(all(sharp), same);
                }
            }
        }
    }

    #[test]
    fn blur_matches_the_definition() {
        let noise = |i: usize| (i * 7919 % 251) as u8;
        let (w, h, sigma) = (23, 17, 1.7f64);
        let out = all(Blur::new(
            image(w, h, PixelFormat::Rgb, noise),
            sigma as f32,
            &mut budget(),
        )
        .unwrap());
        let radius = (sigma * 3.0).ceil() as i64;
        let weight = |d: i64| (-0.5 * (d as f64 / sigma).powi(2)).exp();
        for y in 0..h as i64 {
            for x in 0..w as i64 {
                for c in 0..3 {
                    let (mut sum, mut total) = (0.0, 0.0);
                    for dy in -radius..=radius {
                        for dx in -radius..=radius {
                            let y = (y + dy).clamp(0, h as i64 - 1) as usize;
                            let x = (x + dx).clamp(0, w as i64 - 1) as usize;
                            let k = weight(dx) * weight(dy);
                            sum += k * f64::from(noise((y * w + x) * 3 + c));
                            total += k;
                        }
                    }
                    let got = f64::from(out[(y as usize * w + x as usize) * 3 + c]);
                    assert!((got - sum / total).abs() < 0.51);
                }
            }
        }
    }

    #[test]
    fn sharpening_makes_edges_steeper_without_new_colours() {
        // Dark on the left, light on the right.
        let step = |i: usize| if i / 3 % 20 < 10 { 100 } else { 150 };
        let source = image(20, 5, PixelFormat::Rgb, step);
        let out = all(Sharpen::new(source, 1.0, 1.0, &mut budget()).unwrap());
        let row = &out[2 * 60..][..60];
        assert!(row[9 * 3] < 90 && row[10 * 3] > 160);
        assert_eq!((row[0], row[57]), (100, 150));
        assert!(row.chunks(3).all(|p| p[0] == p[1] && p[1] == p[2]));
        // What is hidden does not shine through.
        let hidden = |i: usize| match (i / 4 % 20 < 10, i % 4 == 3) {
            (true, true) => 0,
            (true, false) => 255,
            (false, true) => 255,
            (false, false) => 50,
        };
        let source = image(20, 5, PixelFormat::Rgba, hidden);
        let out = all(Sharpen::new(source, 1.0, 1.0, &mut budget()).unwrap());
        assert_eq!(out[10 * 4..][..4], [50, 50, 50, 255]);
    }

    #[test]
    fn gray_is_the_brightness() {
        let mut source = image(2, 1, PixelFormat::Rgba, |_| 0);
        source.data = vec![255, 0, 0, 9, 255, 255, 255, 200];
        assert_eq!(all(Gray::new(source)), [76, 9, 255, 200]);
        let mut source = image(1, 1, PixelFormat::Rgb16, |_| 0);
        source.data = [65535u16, 0, 0].map(u16::to_ne_bytes).concat();
        let out = all(Gray::new(source));
        assert_eq!(u16::from_ne_bytes([out[0], out[1]]), 19595);
        let ycbcr = image(3, 1, PixelFormat::YCbCr, |i| i as u8);
        assert_eq!(all(Gray::new(ycbcr)), [0, 3, 6]);
    }
}
