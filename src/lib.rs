//! Row-by-row image processing with low, predictable memory use.
//!
//! Instead of decoding a whole picture, each stage pulls a few rows at a time
//! from the one before it:
//!
//! ```no_run
//! use btrimg::Fit;
//!
//! btrimg::open("in.jpg")
//!     .resize(800, 800, Fit::Inside)
//!     .jpeg(80)
//!     .save("out.jpg")?;
//! # Ok::<(), btrimg::Error>(())
//! ```
//!
//! This is an early proof of concept: JPEG in, JPEG out, Lanczos3 resize.
//! EXIF orientation is not applied, and metadata and colour profiles are
//! dropped. Progressive JPEGs work, but the decoder must hold the coefficients
//! for the whole image, so they use much more memory.

mod error;
mod jpeg;
mod reader;
mod resize;
mod row;

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use zune_core::bytestream::ZCursor;

pub use error::{Error, Result};
use jpeg::JpegSource;
use reader::SeekBuffer;
use resize::Resize;
use row::RowSource;

/// How [`Pipeline::resize`] treats the requested box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Fit {
    /// Keep the aspect ratio and fit within the box, enlarging if needed.
    Inside,
    /// Stretch to exactly the requested size.
    Fill,
}

enum Input {
    Path(PathBuf),
    Bytes(Vec<u8>),
}

/// Start from a JPEG file. It is opened when the output is written.
pub fn open(path: impl AsRef<Path>) -> Pipeline {
    Pipeline::new(Input::Path(path.as_ref().to_owned()))
}

/// Start from an encoded JPEG in memory.
pub fn from_bytes(bytes: impl Into<Vec<u8>>) -> Pipeline {
    Pipeline::new(Input::Bytes(bytes.into()))
}

/// Steps to run once an output method is called.
#[must_use = "nothing happens until the pipeline is written out"]
pub struct Pipeline {
    input: Input,
    resize: Option<(u32, u32, Fit)>,
    quality: u8,
}

impl Pipeline {
    fn new(input: Input) -> Self {
        Self {
            input,
            resize: None,
            quality: 80,
        }
    }

    /// Resize with a Lanczos3 filter. A second call replaces the first.
    pub fn resize(mut self, width: u32, height: u32, fit: Fit) -> Self {
        self.resize = Some((width, height, fit));
        self
    }

    /// Set the output JPEG quality, from 1 to 100. The default is 80.
    pub fn jpeg(mut self, quality: u8) -> Self {
        self.quality = quality;
        self
    }

    /// Run the pipeline and write the result to `path`.
    ///
    /// The file is written under a temporary name and renamed at the end, so a
    /// failure never leaves a broken file or damages an existing one.
    pub fn save(self, path: impl AsRef<Path>) -> Result<()> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let path = path.as_ref();
        let mut name = path
            .file_name()
            .ok_or_else(|| Error::InvalidArgument("output path has no file name".into()))?
            .to_owned();
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        name.push(format!(".{}-{id}.tmp", std::process::id()));
        let temp = path.with_file_name(name);

        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;
        let result = self
            .write_to(BufWriter::new(file))
            .and_then(|()| Ok(fs::rename(&temp, path)?));
        if result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        result
    }

    /// Run the pipeline and return the encoded JPEG.
    pub fn to_bytes(self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.write_to(&mut out)?;
        Ok(out)
    }

    /// Run the pipeline and write the encoded JPEG to `writer`.
    ///
    /// Rows are written as they are finished, so `writer` may already have
    /// received part of the image when an error is returned.
    pub fn write_to(self, mut writer: impl Write) -> Result<()> {
        if !(1..=100).contains(&self.quality) {
            return Err(Error::InvalidArgument(
                "JPEG quality must be 1 to 100".into(),
            ));
        }
        let source: Box<dyn RowSource> = match self.input {
            Input::Path(p) => Box::new(JpegSource::new(SeekBuffer::new(File::open(p)?))?),
            Input::Bytes(b) => Box::new(JpegSource::new(ZCursor::new(b))?),
        };
        let info = source.info();
        let size = match self.resize {
            Some(target) => output_size((info.width, info.height), target)?,
            None => (info.width, info.height),
        };
        if size == (info.width, info.height) {
            jpeg::encode(source, self.quality, &mut writer)?;
        } else {
            jpeg::encode(
                Resize::new(source, size.0, size.1),
                self.quality,
                &mut writer,
            )?;
        }
        Ok(writer.flush()?)
    }
}

fn output_size((sw, sh): (usize, usize), (w, h, fit): (u32, u32, Fit)) -> Result<(usize, usize)> {
    // Checked before any buffer is allocated.
    if w == 0 || h == 0 || w > 65535 || h > 65535 {
        return Err(Error::InvalidArgument(
            "output size must be 1 to 65535 px per side".into(),
        ));
    }
    let (w, h) = (w as usize, h as usize);
    Ok(match fit {
        Fit::Fill => (w, h),
        Fit::Inside => {
            let scale = (w as f64 / sw as f64).min(h as f64 / sh as f64);
            let side = |n: usize, max: usize| ((n as f64 * scale).round() as usize).clamp(1, max);
            (side(sw, w), side(sh, h))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inside_keeps_the_aspect_ratio() {
        let inside = |w, h| output_size((6000, 4000), (w, h, Fit::Inside)).unwrap();
        assert_eq!(inside(800, 800), (800, 533));
        assert_eq!(inside(800, 100), (150, 100));
        assert_eq!(inside(1, 1), (1, 1));
        assert!(output_size((10, 10), (0, 5, Fit::Fill)).is_err());
        assert!(output_size((10, 10), (5, 70000, Fit::Fill)).is_err());
    }
}
