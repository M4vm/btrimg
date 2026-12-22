//! What moving pictures have in common.

use crate::row::{ImageInfo, PixelFormat, RowSource};
use crate::Result;

pub(crate) use crate::crop::Rect;

impl Rect {
    /// The part inside a picture of this size. It can be empty.
    pub(crate) fn within(self, width: usize, height: usize) -> Self {
        let (x, y) = (self.x.min(width), self.y.min(height));
        Self {
            x,
            y,
            width: self.width.min(width - x),
            height: self.height.min(height - y),
        }
    }

    /// The smallest one that holds both.
    pub(crate) fn union(self, other: Self) -> Self {
        let (x, y) = (self.x.min(other.x), self.y.min(other.y));
        let right = (self.x + self.width).max(other.x + other.width);
        let bottom = (self.y + self.height).max(other.y + other.height);
        Self {
            x,
            y,
            width: right - x,
            height: bottom - y,
        }
    }

    /// The smallest one that holds every pixel for which `f` is true, by number.
    pub(crate) fn around(width: usize, height: usize, f: impl Fn(usize) -> bool) -> Option<Self> {
        let mut rows = (0..height).filter(|y| (0..width).any(|x| f(y * width + x)));
        let top = rows.next()?;
        let bottom = rows.next_back().unwrap_or(top) + 1;
        let (mut left, mut right) = (width, 0);
        for y in top..bottom {
            if let Some(x) = (0..left).find(|x| f(y * width + x)) {
                left = x;
            }
            if let Some(x) = (right..width).rev().find(|x| f(y * width + x)) {
                right = x + 1;
            }
        }
        Some(Self {
            x: left,
            y: top,
            width: right - left,
            height: bottom - top,
        })
    }
}

/// A picture in RGBA that frames are drawn on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Canvas {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

impl Canvas {
    /// Fully transparent.
    pub(crate) fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            pixels: vec![0; width * height * 4],
        }
    }

    pub(crate) fn row_mut(&mut self, y: usize) -> &mut [u8] {
        &mut self.pixels[y * self.width * 4..][..self.width * 4]
    }

    /// The pixels of a part, which must be inside.
    pub(crate) fn copy(&self, rect: Rect) -> Vec<u8> {
        let mut out = Vec::with_capacity(rect.width * rect.height * 4);
        for y in rect.y..rect.y + rect.height {
            let start = (y * self.width + rect.x) * 4;
            out.extend_from_slice(&self.pixels[start..][..rect.width * 4]);
        }
        out
    }

    /// Puts back what [`copy`](Self::copy) returned.
    pub(crate) fn put(&mut self, rect: Rect, pixels: &[u8]) {
        for (y, row) in (rect.y..rect.y + rect.height).zip(pixels.chunks((rect.width * 4).max(1))) {
            self.row_mut(y)[rect.x * 4..][..rect.width * 4].copy_from_slice(row);
        }
    }

    pub(crate) fn is_opaque(&self) -> bool {
        self.pixels.iter().skip(3).step_by(4).all(|&a| a == 255)
    }

    pub(crate) fn clear(&mut self, rect: Rect) {
        for y in rect.y..rect.y + rect.height {
            self.row_mut(y)[rect.x * 4..][..rect.width * 4].fill(0);
        }
    }

    /// Reads a finished picture, which must not be YCbCr or have 16 bits.
    pub(crate) fn from_rows(source: &mut dyn RowSource) -> Result<Self> {
        let info = source.info();
        let mut pixels = Vec::with_capacity(info.width * info.height * 4);
        for _ in 0..info.height {
            let row = source.next_row()?;
            match info.format {
                PixelFormat::Luma => pixels.extend(row.iter().flat_map(|&v| [v, v, v, 255])),
                PixelFormat::LumaA => {
                    pixels.extend(row.chunks_exact(2).flat_map(|p| [p[0], p[0], p[0], p[1]]));
                }
                PixelFormat::Rgba => pixels.extend_from_slice(row),
                _ => pixels.extend(row.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255])),
            }
        }
        Ok(Self {
            width: info.width,
            height: info.height,
            pixels,
        })
    }
}

/// A moving picture as input.
pub(crate) trait Frames {
    /// Draws the next frame. Returns how long to show it in milliseconds, or `None` if
    /// there are no more.
    fn next_frame(&mut self) -> Result<Option<u32>>;

    /// What can be seen now.
    fn canvas(&self) -> &Canvas;
}

/// Hands out a canvas as rows, without alpha if it is not needed.
pub(crate) struct CanvasSource {
    canvas: Canvas,
    info: ImageInfo,
    y: usize,
}

impl CanvasSource {
    /// `transparent` is whether alpha has to be there, even if all is opaque.
    pub(crate) fn new(mut canvas: Canvas, transparent: bool) -> Self {
        if !transparent {
            // In place, as the image may be large.
            let count = canvas.width * canvas.height;
            for i in 0..count {
                canvas.pixels.copy_within(i * 4..i * 4 + 3, i * 3);
            }
            canvas.pixels.truncate(count * 3);
        }
        let info = ImageInfo {
            width: canvas.width,
            height: canvas.height,
            format: if transparent {
                PixelFormat::Rgba
            } else {
                PixelFormat::Rgb
            },
        };
        Self { canvas, info, y: 0 }
    }
}

impl RowSource for CanvasSource {
    fn info(&self) -> ImageInfo {
        self.info
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        let len = self.info.row_len();
        self.y += 1;
        Ok(&self.canvas.pixels[(self.y - 1) * len..][..len])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_smallest_rectangle() {
        let around = |points: &[usize]| Rect::around(5, 4, |i| points.contains(&i));
        assert_eq!(around(&[]), None);
        let rect = |x, y, width, height| Rect {
            x,
            y,
            width,
            height,
        };
        assert_eq!(around(&[7]), Some(rect(2, 1, 1, 1)));
        assert_eq!(around(&[3, 15]), Some(rect(0, 0, 4, 4)));
        assert_eq!(around(&[6, 13]), Some(rect(1, 1, 3, 2)));
        assert_eq!(rect(1, 1, 2, 2).union(rect(4, 0, 1, 1)), rect(1, 0, 4, 3));
        assert_eq!(rect(3, 9, 9, 9).within(5, 4), rect(3, 4, 2, 0));
    }
}
