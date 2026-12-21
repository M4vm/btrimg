//! Alpha handling. Filtering needs premultiplied colour, or the hidden colour
//! of transparent pixels bleeds into visible edges.

use crate::row::{ImageInfo, PixelFormat, RowSource};
use crate::Result;

/// `a * b / 255`, rounded.
fn scale(a: u8, b: u8) -> u8 {
    ((u32::from(a) * u32::from(b) + 127) / 255) as u8
}

fn for_each_pixel(row: &mut [u8], channels: usize, f: impl Fn(&mut [u8], u8)) {
    for pixel in row.chunks_exact_mut(channels) {
        let (alpha, colour) = pixel.split_last_mut().expect("alpha formats have channels");
        f(colour, *alpha);
    }
}

pub(crate) struct Premultiply<S> {
    source: S,
    row: Vec<u8>,
}

impl<S: RowSource> Premultiply<S> {
    pub(crate) fn new(source: S) -> Self {
        Self {
            source,
            row: Vec::new(),
        }
    }
}

impl<S: RowSource> RowSource for Premultiply<S> {
    fn info(&self) -> ImageInfo {
        self.source.info()
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        let channels = self.source.info().format.channels();
        self.row.clear();
        self.row.extend_from_slice(self.source.next_row()?);
        for_each_pixel(&mut self.row, channels, |colour, alpha| {
            if alpha != 255 {
                colour.iter_mut().for_each(|c| *c = scale(*c, alpha));
            }
        });
        Ok(&self.row)
    }
}

pub(crate) struct Unpremultiply<S> {
    source: S,
    row: Vec<u8>,
}

impl<S: RowSource> Unpremultiply<S> {
    pub(crate) fn new(source: S) -> Self {
        Self {
            source,
            row: Vec::new(),
        }
    }
}

impl<S: RowSource> RowSource for Unpremultiply<S> {
    fn info(&self) -> ImageInfo {
        self.source.info()
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        let channels = self.source.info().format.channels();
        self.row.clear();
        self.row.extend_from_slice(self.source.next_row()?);
        for_each_pixel(&mut self.row, channels, |colour, alpha| {
            match u32::from(alpha) {
                0 => colour.fill(0),
                255 => {}
                a => colour
                    .iter_mut()
                    .for_each(|c| *c = ((u32::from(*c) * 255 + a / 2) / a).min(255) as u8),
            }
        });
        Ok(&self.row)
    }
}

/// Places the image on a solid background and drops the alpha channel.
pub(crate) struct Flatten<S> {
    source: S,
    background: [u8; 3],
    row: Vec<u8>,
}

impl<S: RowSource> Flatten<S> {
    pub(crate) fn new(source: S, background: [u8; 3]) -> Self {
        Self {
            source,
            background,
            row: Vec::new(),
        }
    }
}

impl<S: RowSource> RowSource for Flatten<S> {
    fn info(&self) -> ImageInfo {
        let [r, g, b] = self.background;
        let info = self.source.info();
        let gray = info.format == PixelFormat::LumaA && r == g && g == b;
        ImageInfo {
            format: if gray {
                PixelFormat::Luma
            } else {
                PixelFormat::Rgb
            },
            ..info
        }
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        let from = self.source.info().format;
        let to = self.info().format;
        let background = self.background;
        let mix = |c: u8, bg: u8, a: u8| {
            ((u32::from(c) * u32::from(a) + u32::from(bg) * u32::from(255 - a) + 127) / 255) as u8
        };
        let row = self.source.next_row()?;
        self.row.clear();
        match (from, to) {
            (PixelFormat::Rgba, _) => self.row.extend(
                row.chunks_exact(4)
                    .flat_map(|p| [0, 1, 2].map(|i| mix(p[i], background[i], p[3]))),
            ),
            (_, PixelFormat::Luma) => {
                self.row
                    .extend(row.chunks_exact(2).map(|p| mix(p[0], background[0], p[1])));
            }
            _ => self.row.extend(
                row.chunks_exact(2)
                    .flat_map(|p| background.map(|bg| mix(p[0], bg, p[1]))),
            ),
        }
        Ok(&self.row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row::Pixels;

    fn row(format: PixelFormat, data: &[u8]) -> Pixels {
        let info = ImageInfo {
            width: data.len() / format.channels(),
            height: 1,
            format,
        };
        Pixels {
            info,
            data: data.to_vec(),
            y: 0,
        }
    }

    #[test]
    fn premultiply_round_trips() {
        let data = [10, 200, 255, 255, 100, 50, 0, 128, 9, 9, 9, 0];
        let mut p = Unpremultiply::new(Premultiply::new(row(PixelFormat::Rgba, &data)));
        let out = p.next_row().unwrap();
        assert_eq!(out[..4], data[..4]);
        assert!(out[4..8]
            .iter()
            .zip(&data[4..8])
            .all(|(a, b)| a.abs_diff(*b) <= 1));
        assert_eq!(out[8..], [0, 0, 0, 0]);
    }

    #[test]
    fn flatten_mixes_with_the_background() {
        let mut f = Flatten::new(
            row(
                PixelFormat::Rgba,
                &[0, 0, 0, 0, 9, 8, 7, 255, 0, 100, 0, 51],
            ),
            [255, 0, 10],
        );
        assert_eq!(f.next_row().unwrap(), [255, 0, 10, 9, 8, 7, 204, 20, 8]);
        let mut f = Flatten::new(row(PixelFormat::LumaA, &[7, 0, 7, 255]), [40; 3]);
        assert_eq!(f.info().format, PixelFormat::Luma);
        assert_eq!(f.next_row().unwrap(), [40, 7]);
        let mut f = Flatten::new(row(PixelFormat::LumaA, &[7, 0, 7, 255]), [1, 2, 3]);
        assert_eq!(f.next_row().unwrap(), [1, 2, 3, 7, 7, 7]);
    }
}
