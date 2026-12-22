//! Puts one picture on top of another, such as a logo or a watermark.

use crate::jpeg_out::rgb_to_ycbcr;
use crate::row::{ImageInfo, PixelFormat, RowSource};
use crate::{Pipeline, Result};

/// Where an [`Overlay`] goes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(missing_docs)]
pub enum Position {
    TopLeft,
    Top,
    TopRight,
    Left,
    #[default]
    Center,
    Right,
    BottomLeft,
    Bottom,
    BottomRight,
}

impl Position {
    /// Which side on each axis: 0 for the start, 1 the middle and 2 the end.
    fn sides(self) -> (u8, u8) {
        match self {
            Position::TopLeft => (0, 0),
            Position::Top => (1, 0),
            Position::TopRight => (2, 0),
            Position::Left => (0, 1),
            Position::Center => (1, 1),
            Position::Right => (2, 1),
            Position::BottomLeft => (0, 2),
            Position::Bottom => (1, 2),
            Position::BottomRight => (2, 2),
        }
    }
}

/// A picture to put on top of another with [`Pipeline::overlay`].
///
/// ```no_run
/// use btrimg::{Fit, Overlay, Position};
///
/// let logo = Overlay::new(btrimg::open("logo.png").resize(200, 200, Fit::Inside))
///     .position(Position::BottomRight)
///     .margin(20, 20)
///     .opacity(0.6);
/// btrimg::open("in.jpg")
///     .resize(1600, 1600, Fit::Inside)
///     .overlay(logo)
///     .save("out.jpg")?;
/// # Ok::<(), btrimg::Error>(())
/// ```
#[derive(Debug)]
#[must_use = "an overlay does nothing until it is added to a pipeline"]
pub struct Overlay {
    pub(crate) image: Pipeline,
    position: Position,
    margin: (i32, i32),
    pub(crate) opacity: f32,
    pub(crate) share: Option<f32>,
    tile: bool,
}

impl Overlay {
    /// Use the result of a pipeline, so the picture can be cropped, resized or
    /// turned first. Its output format is ignored. It starts in the middle and as
    /// opaque as it is.
    pub fn new(image: Pipeline) -> Self {
        Self {
            image,
            position: Position::default(),
            margin: (0, 0),
            opacity: 1.0,
            share: None,
            tile: false,
        }
    }

    /// Which corner, side or middle of the picture below it goes to.
    pub fn position(mut self, position: Position) -> Self {
        self.position = position;
        self
    }

    /// How far to move it in from the left or right and the top or bottom side, in
    /// pixels. From the middle it goes right and down. Negative numbers go the
    /// other way. What sticks out of the picture below is cut off.
    pub fn margin(mut self, x: i32, y: i32) -> Self {
        self.margin = (x, y);
        self
    }

    /// Make it more transparent, from 0 for invisible to 1 for no change.
    pub fn opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity;
        self
    }

    /// Resize it to fit within this share of the width and height of the picture
    /// below, above 0 and up to 1. This keeps a watermark in proportion when making
    /// several sizes. It replaces a resize of its own.
    pub fn share(mut self, share: f32) -> Self {
        self.share = Some(share);
        self
    }

    /// Repeat it in both directions until the whole picture is covered.
    pub fn tile(mut self, on: bool) -> Self {
        self.tile = on;
        self
    }

    /// The top left corner on a picture of the given size.
    fn corner(&self, below: (usize, usize), size: (usize, usize)) -> (i64, i64) {
        let along = |side: u8, margin: i32, below: usize, size: usize| {
            let (free, margin) = (below as i64 - size as i64, i64::from(margin));
            match side {
                0 => margin,
                1 => free.div_euclid(2) + margin,
                _ => free - margin,
            }
        };
        let (x, y) = self.position.sides();
        (
            along(x, self.margin.0, below.0, size.0),
            along(y, self.margin.1, below.1, size.1),
        )
    }
}

/// A picture in memory, as RGBA.
pub(crate) struct Picture {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

/// The stage that blends the pictures.
pub(crate) struct Compose<S> {
    source: S,
    info: ImageInfo,
    /// Colours of the kind the result has, and one alpha per pixel.
    colours: Vec<u8>,
    alpha: Vec<u8>,
    size: (usize, usize),
    corner: (i64, i64),
    tile: bool,
    row: Vec<u8>,
    y: usize,
}

/// Bytes that [`Compose`] needs per pixel of the picture on top, beside that
/// picture.
pub(crate) const MEMORY: usize = 4;

/// `a * b / 255`, rounded.
fn scale(a: u8, b: u8) -> u8 {
    ((u32::from(a) * u32::from(b) + 127) / 255) as u8
}

/// A number in a row.
trait Sample {
    const BYTES: usize;
    const MAX: u64;
    /// The same share of the maximum.
    fn from_byte(v: u8) -> u64;
    fn get(row: &[u8]) -> u64;
    fn put(row: &mut [u8], v: u64);
}

impl Sample for u8 {
    const BYTES: usize = 1;
    const MAX: u64 = 255;
    fn from_byte(v: u8) -> u64 {
        v.into()
    }
    fn get(row: &[u8]) -> u64 {
        row[0].into()
    }
    fn put(row: &mut [u8], v: u64) {
        row[0] = v as u8;
    }
}

impl Sample for u16 {
    const BYTES: usize = 2;
    const MAX: u64 = 65535;
    fn from_byte(v: u8) -> u64 {
        u64::from(v) * 257
    }
    fn get(row: &[u8]) -> u64 {
        u16::from_ne_bytes([row[0], row[1]]).into()
    }
    fn put(row: &mut [u8], v: u64) {
        row.copy_from_slice(&(v as u16).to_ne_bytes());
    }
}

impl<S: RowSource> Compose<S> {
    /// `source` must not have repeated colour samples or ink. The colours of
    /// `picture` have to mean the same as those of `source`.
    pub(crate) fn new(source: S, overlay: &Overlay, picture: Picture) -> Self {
        let from = source.info();
        debug_assert!(!matches!(
            from.format,
            PixelFormat::YCbCrRepeated | PixelFormat::Cmyk
        ));
        let pixels = || picture.pixels.chunks_exact(4);
        let is_gray = pixels().all(|p| p[3] == 0 || p[0] == p[1] && p[1] == p[2]);
        let format = match from.format {
            PixelFormat::Luma if !is_gray => PixelFormat::Rgb,
            PixelFormat::LumaA if !is_gray => PixelFormat::Rgba,
            PixelFormat::Luma16 if !is_gray => PixelFormat::Rgb16,
            PixelFormat::LumaA16 if !is_gray => PixelFormat::Rgba16,
            format => format,
        };
        let colours = match format {
            f if f.is_gray() => pixels().map(|p| p[0]).collect(),
            PixelFormat::YCbCr => pixels()
                .flat_map(|p| rgb_to_ycbcr([p[0], p[1], p[2]]))
                .collect(),
            _ => pixels().flat_map(|p| [p[0], p[1], p[2]]).collect(),
        };
        let opacity = (overlay.opacity * 255.0).round() as u8;
        let alpha = pixels().map(|p| scale(p[3], opacity)).collect();
        let size = (picture.width, picture.height);
        let info = ImageInfo { format, ..from };
        Self {
            info,
            colours,
            alpha,
            size,
            corner: overlay.corner((from.width, from.height), size),
            tile: overlay.tile,
            row: vec![0; info.row_len()],
            source,
            y: 0,
        }
    }

    fn blend_any(&mut self, x: i64, y: usize) {
        if self.info.format.is_deep() {
            self.blend::<u16>(x, y);
        } else {
            self.blend::<u8>(x, y);
        }
    }

    /// Blends row `y` of the picture with its left side at `x`.
    fn blend<T: Sample>(&mut self, x: i64, y: usize) {
        let has_alpha = self.info.format.has_alpha();
        let channels = self.info.format.channels();
        let colours = channels - usize::from(has_alpha);
        let from = (-x).max(0) as usize;
        let to = (self.info.width as i64 - x).min(self.size.0 as i64);
        let to = to.max(from as i64) as usize;
        let start = y * self.size.0;
        let top = self.colours[(start + from) * colours..(start + to) * colours]
            .chunks_exact(colours)
            .zip(&self.alpha[start + from..start + to]);
        let bytes = channels * T::BYTES;
        let at = (x + from as i64) as usize * bytes;
        for (below, (top, &alpha)) in self.row[at..].chunks_exact_mut(bytes).zip(top) {
            if alpha == 0 {
                continue;
            }
            let max = T::MAX;
            let a = T::from_byte(alpha);
            let (below, below_alpha) = below.split_at_mut(colours * T::BYTES);
            // The share of the picture below, and the sum, times the maximum.
            let (rest, sum) = if has_alpha {
                let rest = T::get(below_alpha) * (max - a);
                (rest, a * max + rest)
            } else {
                ((max - a) * max, max * max)
            };
            for (b, &t) in below.chunks_exact_mut(T::BYTES).zip(top) {
                let mixed = T::from_byte(t) * a * max + T::get(b) * rest;
                T::put(b, (mixed + sum / 2) / sum);
            }
            if has_alpha {
                T::put(below_alpha, (sum + max / 2) / max);
            }
        }
    }
}

impl<S: RowSource> RowSource for Compose<S> {
    fn info(&self) -> ImageInfo {
        self.info
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        let from = self.source.info().format;
        let row = self.source.next_row()?;
        match (from, self.info.format) {
            (from, to) if from != to => {
                // Gray becomes three equal colours. Alpha stays at the end.
                let (gray, colour) = (from.bytes(), to.bytes());
                let pixels = self.row.chunks_exact_mut(colour);
                for (out, p) in pixels.zip(row.chunks_exact(gray)) {
                    let one = gray / from.channels();
                    for i in 0..3 {
                        out[i * one..][..one].copy_from_slice(&p[..one]);
                    }
                    out[3 * one..].copy_from_slice(&p[one..]);
                }
            }
            _ => self.row.copy_from_slice(row),
        }
        let (width, height) = (self.size.0 as i64, self.size.1 as i64);
        let y = self.y as i64 - self.corner.1;
        self.y += 1;
        if self.tile {
            let y = y.rem_euclid(height) as usize;
            let mut x = self.corner.0.rem_euclid(width) - width;
            while x < self.info.width as i64 {
                self.blend_any(x, y);
                x += width;
            }
        } else if (0..height).contains(&y) {
            self.blend_any(self.corner.0, y as usize);
        }
        Ok(&self.row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row::Pixels;

    fn run(
        format: PixelFormat,
        pixel: &[u8],
        top: &[[u8; 4]],
        change: impl Fn(Overlay) -> Overlay,
    ) -> (PixelFormat, Vec<Vec<u8>>) {
        let info = ImageInfo {
            width: 4,
            height: 2,
            format,
        };
        let source = Pixels {
            info,
            data: pixel.repeat(8),
            y: 0,
        };
        let picture = Picture {
            width: top.len(),
            height: 1,
            pixels: top.as_flattened().to_vec(),
        };
        let overlay = change(Overlay::new(crate::from_bytes(Vec::new())));
        let mut out = Compose::new(source, &overlay, picture);
        let rows = (0..2).map(|_| out.next_row().unwrap().to_vec()).collect();
        (out.info().format, rows)
    }

    #[test]
    fn goes_to_its_place() {
        use PixelFormat::Luma;
        let top = [[9, 9, 9, 255], [8, 8, 8, 255]];
        let rows = |f: fn(Overlay) -> Overlay| run(Luma, &[0], &top, f).1;
        assert_eq!(rows(|o| o), [[0, 9, 8, 0], [0; 4]]);
        assert_eq!(
            rows(|o| o.position(Position::BottomRight)),
            [[0; 4], [0, 0, 9, 8]]
        );
        assert_eq!(
            rows(|o| o.position(Position::BottomRight).margin(1, 1)),
            [[0, 9, 8, 0], [0; 4]]
        );
        // Partly and fully outside.
        assert_eq!(
            rows(|o| o.position(Position::TopLeft).margin(-1, 0)),
            [[8, 0, 0, 0], [0; 4]]
        );
        assert_eq!(rows(|o| o.margin(3, 0)), [[0; 4]; 2]);
        assert_eq!(rows(|o| o.margin(i32::MIN, i32::MAX)), [[0; 4]; 2]);
        assert_eq!(rows(|o| o.tile(true)), [[8, 9, 8, 9]; 2]);
    }

    #[test]
    fn blends_with_transparency_on_both_sides() {
        let half = [[200, 0, 0, 128]];
        let (format, rows) = run(PixelFormat::Rgb, &[0, 100, 0], &half, |o| o);
        assert_eq!(format, PixelFormat::Rgb);
        assert_eq!(rows[0][3..6], [100, 50, 0]);
        // On nothing, the colour stays pure.
        let (_, rows) = run(PixelFormat::Rgba, &[7, 7, 7, 0], &half, |o| o);
        assert_eq!(rows[0][4..8], [200, 0, 0, 128]);
        let (_, rows) = run(PixelFormat::Rgba, &[0, 0, 200, 128], &half, |o| o);
        assert_eq!(rows[0][4..8], [134, 0, 66, 192]);
        let (_, rows) = run(PixelFormat::Rgb, &[0, 100, 0], &half, |o| o.opacity(0.0));
        assert_eq!(rows[0][3..6], [0, 100, 0]);
        // Gray gets colour only when needed.
        let (format, rows) = run(PixelFormat::Luma, &[10], &half, |o| o);
        assert_eq!(
            (format, &rows[0][3..6]),
            (PixelFormat::Rgb, &[105, 5, 5][..])
        );
    }
}
