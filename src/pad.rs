use crate::row::{ImageInfo, PixelFormat, RowSource};
use crate::Result;

/// How much to add on each side, in pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Sides {
    pub top: usize,
    pub right: usize,
    pub bottom: usize,
    pub left: usize,
}

/// Puts a border around the image. It is transparent if the image can be, and
/// has the background colour otherwise.
pub(crate) struct Pad<S> {
    source: S,
    sides: Sides,
    info: ImageInfo,
    /// A row of just the border.
    empty: Vec<u8>,
    row: Vec<u8>,
    y: usize,
}

impl<S: RowSource> Pad<S> {
    /// `source` must not have repeated colour samples, as the border could split
    /// them.
    pub(crate) fn new(source: S, sides: Sides, background: [u8; 3]) -> Self {
        let from = source.info();
        debug_assert!(from.format != PixelFormat::YCbCrRepeated);
        let [r, g, b] = background;
        let (format, colour): (PixelFormat, Vec<u8>) = match from.format {
            PixelFormat::Luma16 if r == g && g == b => (from.format, vec![r; 2]),
            // The same byte twice is the same share of the maximum.
            PixelFormat::Luma16 | PixelFormat::Rgb16 => {
                (PixelFormat::Rgb16, [r, r, g, g, b, b].into())
            }
            PixelFormat::Luma if r == g && g == b => (from.format, vec![r]),
            PixelFormat::Luma => (PixelFormat::Rgb, background.into()),
            PixelFormat::YCbCr => (
                from.format,
                crate::jpeg_out::rgb_to_ycbcr(background).into(),
            ),
            format if format.has_alpha() => (format, vec![0; format.bytes()]),
            format => (format, background.into()),
        };
        let info = ImageInfo {
            width: sides.left + from.width + sides.right,
            height: sides.top + from.height + sides.bottom,
            format,
        };
        let empty = colour.repeat(info.width);
        Self {
            source,
            sides,
            info,
            row: empty.clone(),
            empty,
            y: 0,
        }
    }
}

impl<S: RowSource> RowSource for Pad<S> {
    fn info(&self) -> ImageInfo {
        self.info
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        let y = self.y;
        self.y += 1;
        if y < self.sides.top || y >= self.info.height - self.sides.bottom {
            return Ok(&self.empty);
        }
        let from = self.source.info();
        let bytes = self.info.format.bytes();
        let out = &mut self.row[self.sides.left * bytes..][..from.width * bytes];
        let row = self.source.next_row()?;
        if from.format == self.info.format {
            out.copy_from_slice(row);
        } else {
            // Gray that became RGB.
            let gray = from.format.bytes();
            for (out, v) in out.chunks_exact_mut(bytes).zip(row.chunks_exact(gray)) {
                out.chunks_exact_mut(gray)
                    .for_each(|c| c.copy_from_slice(v));
            }
        }
        Ok(&self.row)
    }
}
