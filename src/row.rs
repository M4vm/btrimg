use crate::Result;

/// Layout of one interleaved 8-bit row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PixelFormat {
    Luma,
    LumaA,
    Rgb,
    Rgba,
    /// Stored the way JPEG files do it, where 255 means no ink. Only used on the
    /// way to RGB.
    Cmyk,
    /// Full-range JPEG YCbCr. Resizing is linear, so JPEG to JPEG can stay in
    /// this space and skip two colour conversions.
    YCbCr,
    /// The same, with every colour sample repeated over 2x2 pixels.
    YCbCrRepeated,
}

impl PixelFormat {
    pub(crate) fn channels(self) -> usize {
        match self {
            PixelFormat::Luma => 1,
            PixelFormat::LumaA => 2,
            PixelFormat::Rgb | PixelFormat::YCbCr | PixelFormat::YCbCrRepeated => 3,
            PixelFormat::Rgba | PixelFormat::Cmyk => 4,
        }
    }

    pub(crate) fn has_alpha(self) -> bool {
        matches!(self, PixelFormat::LumaA | PixelFormat::Rgba)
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

/// An image held in memory, for tests.
#[cfg(test)]
pub(crate) struct Pixels {
    pub info: ImageInfo,
    pub data: Vec<u8>,
    pub y: usize,
}

#[cfg(test)]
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
