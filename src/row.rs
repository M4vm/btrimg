use crate::Result;

/// Layout of one interleaved row, with 8 bits per sample unless it says 16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PixelFormat {
    Luma,
    LumaA,
    Rgb,
    Rgba,
    /// 16 bits in the byte order of the machine. See [`crate::deep`].
    Luma16,
    LumaA16,
    Rgb16,
    Rgba16,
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
            PixelFormat::Luma | PixelFormat::Luma16 => 1,
            PixelFormat::LumaA | PixelFormat::LumaA16 => 2,
            PixelFormat::Rgb
            | PixelFormat::Rgb16
            | PixelFormat::YCbCr
            | PixelFormat::YCbCrRepeated => 3,
            PixelFormat::Rgba | PixelFormat::Rgba16 | PixelFormat::Cmyk => 4,
        }
    }

    pub(crate) fn has_alpha(self) -> bool {
        matches!(self.narrow(), PixelFormat::LumaA | PixelFormat::Rgba)
    }

    pub(crate) fn is_gray(self) -> bool {
        matches!(self.narrow(), PixelFormat::Luma | PixelFormat::LumaA)
    }

    pub(crate) fn is_deep(self) -> bool {
        self.narrow() != self
    }

    /// The same with 8 bits per sample.
    pub(crate) fn narrow(self) -> Self {
        match self {
            PixelFormat::Luma16 => PixelFormat::Luma,
            PixelFormat::LumaA16 => PixelFormat::LumaA,
            PixelFormat::Rgb16 => PixelFormat::Rgb,
            PixelFormat::Rgba16 => PixelFormat::Rgba,
            other => other,
        }
    }

    /// Bytes per pixel.
    pub(crate) fn bytes(self) -> usize {
        self.channels() * if self.is_deep() { 2 } else { 1 }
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
        self.width * self.format.bytes()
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
