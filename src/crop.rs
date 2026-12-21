use crate::row::{ImageInfo, RowSource};
use crate::Result;

/// A rectangle in whole pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rect {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

pub(crate) struct Crop<S> {
    source: S,
    rect: Rect,
    skipped: bool,
}

impl<S: RowSource> Crop<S> {
    /// `rect` must lie inside the source.
    pub(crate) fn new(source: S, rect: Rect) -> Self {
        Self {
            source,
            rect,
            skipped: false,
        }
    }
}

impl<S: RowSource> RowSource for Crop<S> {
    fn info(&self) -> ImageInfo {
        ImageInfo {
            width: self.rect.width,
            height: self.rect.height,
            format: self.source.info().format,
        }
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        if !self.skipped {
            for _ in 0..self.rect.y {
                self.source.next_row()?;
            }
            self.skipped = true;
        }
        let channels = self.source.info().format.channels();
        let row = self.source.next_row()?;
        Ok(&row[self.rect.x * channels..][..self.rect.width * channels])
    }
}
