use crate::Result;

/// Layout of one interleaved 8-bit row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PixelFormat {
    Luma,
    Rgb,
    /// Full-range JPEG YCbCr. Resizing is linear, so JPEG to JPEG can stay in
    /// this space and skip two colour conversions.
    YCbCr,
}

impl PixelFormat {
    pub(crate) fn channels(self) -> usize {
        match self {
            PixelFormat::Luma => 1,
            PixelFormat::Rgb | PixelFormat::YCbCr => 3,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ImageInfo {
    pub width: usize,
    pub height: usize,
    pub format: PixelFormat,
}

impl ImageInfo {
    pub(crate) fn row_len(&self) -> usize {
        self.width * self.format.channels()
    }
}

/// A pipeline stage that hands out rows from top to bottom.
pub(crate) trait RowSource {
    fn info(&self) -> ImageInfo;

    /// The next row, borrowed until the following call. Must be called at most
    /// `info().height` times.
    fn next_row(&mut self) -> Result<&[u8]>;
}

impl<S: RowSource + ?Sized> RowSource for Box<S> {
    fn info(&self) -> ImageInfo {
        (**self).info()
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        (**self).next_row()
    }
}
