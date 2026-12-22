//! Converts colours to sRGB, going by the colour profile of the image.

use std::sync::Arc;

use moxcms::{
    ColorProfile, DataColorSpace, Layout, ParsingOptions, Transform16BitExecutor,
    Transform8BitExecutor, TransformOptions,
};

use crate::deep::{load, store};
use crate::limits::Budget;
use crate::row::{ImageInfo, PixelFormat, RowSource};
use crate::{Error, Result};

/// What reading a profile and preparing a conversion can take, besides copies of
/// the profile itself.
const MEMORY: usize = 8 << 20;

pub(crate) fn read(profile: &[u8]) -> Option<ColorProfile> {
    let options = ParsingOptions {
        max_profile_size: crate::profile::MAX_LEN,
        max_allowed_clut_size: crate::profile::MAX_LEN,
        ..Default::default()
    };
    ColorProfile::new_from_slice_with_options(profile, options).ok()
}

#[derive(Clone)]
pub(crate) enum Conversion {
    /// The colours are sRGB already.
    None,
    /// The result for each level.
    Gray(Box<[u8; 256]>),
    Rgb {
        opaque: Arc<Transform8BitExecutor>,
        alpha: Arc<Transform8BitExecutor>,
    },
    /// For 16 bits per sample. The result for each level of gray.
    DeepGray(Arc<[u16]>),
    DeepRgb {
        opaque: Arc<Transform16BitExecutor>,
        alpha: Arc<Transform16BitExecutor>,
    },
    /// The levels are looked up in the table afterwards. See [`deepen`].
    Cmyk(Arc<Transform8BitExecutor>, Box<[u8; 256]>),
}

/// Black ink on paper is really a dark gray, and would look washed out on a
/// screen. This makes `black`, the darkest colour there is, truly black and
/// spreads the rest, in terms of light. White stays.
fn deepen(black: [u8; 3]) -> [u8; 256] {
    let light = |v: u8| {
        let v = f64::from(v) / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let [r, g, b] = black.map(light);
    // A press without any dark colour is left alone past some point.
    let black = (0.2126 * r + 0.7152 * g + 0.0722 * b).min(0.1);
    std::array::from_fn(|v| {
        let v = ((light(v as u8) - black) / (1.0 - black)).max(0.0);
        let v = if v <= 0.0031308 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (v * 255.0).round() as u8
    })
}

impl Conversion {
    /// `None` if the profile is broken, or is for other colours than those of
    /// the image.
    pub(crate) fn new(
        profile: &[u8],
        format: PixelFormat,
        budget: &mut Budget,
    ) -> Result<Option<Self>> {
        budget.claim(&[MEMORY])?;
        budget.claim(&[profile.len(), 4])?;
        Ok(Self::read(profile, format))
    }

    fn read_deep(profile: &[u8], format: PixelFormat) -> Option<Self> {
        let usual = Self::read(profile, format.narrow())?;
        let (from, to) = (read(profile)?, ColorProfile::new_srgb());
        let transform = |a, b| {
            from.create_transform_16bit(a, &to, b, TransformOptions::default())
                .ok()
        };
        Some(match usual {
            Self::Gray(_) => {
                let levels: Vec<u16> = (0..=u16::MAX).collect();
                let mut rgb = vec![0; levels.len() * 3];
                transform(Layout::Gray, Layout::Rgb)?
                    .transform(&levels, &mut rgb)
                    .ok()?;
                Self::DeepGray(rgb.as_chunks::<3>().0.iter().map(|p| p[1]).collect())
            }
            Self::Rgb { .. } => Self::DeepRgb {
                opaque: transform(Layout::Rgb, Layout::Rgb)?,
                alpha: transform(Layout::Rgba, Layout::Rgba)?,
            },
            _ => Self::None,
        })
    }

    fn read(profile: &[u8], format: PixelFormat) -> Option<Self> {
        if format.is_deep() {
            return Self::read_deep(profile, format);
        }
        let from = read(profile)?;
        let to = ColorProfile::new_srgb();
        let transform = |a, b| {
            from.create_transform_8bit(a, &to, b, TransformOptions::default())
                .ok()
        };
        let levels: Vec<u8> = (0..=255).collect();
        match (from.color_space, format) {
            (DataColorSpace::Gray, PixelFormat::Luma | PixelFormat::LumaA) => {
                let mut rgb = [0; 256 * 3];
                transform(Layout::Gray, Layout::Rgb)?
                    .transform(&levels, &mut rgb)
                    .ok()?;
                let table: [u8; 256] = std::array::from_fn(|i| rgb[i * 3 + 1]);
                let same = table.iter().zip(&levels).all(|(a, b)| a.abs_diff(*b) <= 1);
                Some(if same {
                    Self::None
                } else {
                    Self::Gray(Box::new(table))
                })
            }
            (DataColorSpace::Rgb, PixelFormat::Rgb | PixelFormat::Rgba | PixelFormat::YCbCr) => {
                let opaque = transform(Layout::Rgb, Layout::Rgb)?;
                // Many files carry an sRGB profile. Rounding alone would change
                // them a little, and doing nothing is faster.
                let steps = || (0..=255u8).step_by(15);
                let colours: Vec<u8> = steps()
                    .flat_map(|r| steps().flat_map(move |g| steps().flat_map(move |b| [r, g, b])))
                    .collect();
                let mut converted = vec![0; colours.len()];
                opaque.transform(&colours, &mut converted).ok()?;
                let mut pairs = colours.iter().zip(&converted);
                if pairs.all(|(a, b)| a.abs_diff(*b) <= 1) {
                    return Some(Self::None);
                }
                let alpha = transform(Layout::Rgba, Layout::Rgba)?;
                Some(Self::Rgb { opaque, alpha })
            }
            (DataColorSpace::Cmyk, PixelFormat::Cmyk) => {
                let transform = transform(Layout::Rgba, Layout::Rgb)?;
                // Black alone, and all inks together.
                let mut darkest = [0; 6];
                let inks = [0, 0, 0, 255, 255, 255, 255, 255];
                transform.transform(&inks, &mut darkest).ok()?;
                let black = darkest.as_chunks::<3>().0.iter();
                let black = black.min_by_key(|c| c.iter().map(|&v| u32::from(v)).sum::<u32>())?;
                Some(Self::Cmyk(transform, Box::new(deepen(*black))))
            }
            _ => None,
        }
    }
}

/// Converts RGBA pixels from sRGB to the colours of `profile`, which is for RGB. If
/// it cannot be used that way round, nothing changes.
pub(crate) fn from_srgb(profile: &[u8], pixels: &mut [u8], budget: &mut Budget) -> Result<()> {
    budget.claim(&[MEMORY])?;
    budget.claim(&[profile.len(), 4])?;
    let Some(transform) = read(profile).and_then(|to| {
        let options = TransformOptions::default();
        ColorProfile::new_srgb()
            .create_transform_8bit(Layout::Rgba, &to, Layout::Rgba, options)
            .ok()
    }) else {
        return Ok(());
    };
    let mut before = Vec::new();
    for part in pixels.chunks_mut(4096) {
        before.clear();
        before.extend_from_slice(part);
        if transform.transform(&before, part).is_err() {
            part.copy_from_slice(&before);
        }
    }
    Ok(())
}

/// A stage that applies a [`Conversion`].
pub(crate) struct ToSrgb<S> {
    source: S,
    conversion: Conversion,
    input: Vec<u8>,
    row: Vec<u8>,
}

impl<S: RowSource> ToSrgb<S> {
    /// The source has to have the kind of colours that `conversion` is for, and
    /// not be YCbCr.
    pub(crate) fn new(source: S, conversion: Conversion) -> Self {
        let len = {
            let info = source.info();
            ImageInfo {
                format: converted(info.format),
                ..info
            }
            .row_len()
        };
        Self {
            source,
            conversion,
            input: Vec::new(),
            row: vec![0; len],
        }
    }
}

fn converted(format: PixelFormat) -> PixelFormat {
    match format {
        PixelFormat::Cmyk => PixelFormat::Rgb,
        other => other,
    }
}

impl<S: RowSource> RowSource for ToSrgb<S> {
    fn info(&self) -> ImageInfo {
        let info = self.source.info();
        ImageInfo {
            format: converted(info.format),
            ..info
        }
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        let format = self.source.info().format;
        let row = self.source.next_row()?;
        let failed = |e| Error::Decode(format!("could not convert colours: {e}"));
        match &self.conversion {
            Conversion::None => self.row.copy_from_slice(row),
            Conversion::Gray(table) => {
                self.row.copy_from_slice(row);
                for pixel in self.row.chunks_exact_mut(format.channels()) {
                    pixel[0] = table[usize::from(pixel[0])];
                }
            }
            Conversion::Rgb { opaque, alpha } => {
                let transform = if format.has_alpha() { alpha } else { opaque };
                transform.transform(row, &mut self.row).map_err(failed)?;
            }
            Conversion::DeepGray(table) => {
                let values = load(row).enumerate().map(|(i, v)| {
                    // The others are alpha.
                    if i % format.channels() == 0 {
                        table[usize::from(v)]
                    } else {
                        v
                    }
                });
                store(values, &mut self.row);
            }
            Conversion::DeepRgb { opaque, alpha } => {
                let transform = if format.has_alpha() { alpha } else { opaque };
                let input: Vec<u16> = load(row).collect();
                let mut output = vec![0; input.len()];
                transform.transform(&input, &mut output).map_err(failed)?;
                store(output, &mut self.row);
            }
            Conversion::Cmyk(transform, deeper) => {
                self.input.clear();
                self.input.extend(row.iter().map(|v| 255 - v));
                transform
                    .transform(&self.input, &mut self.row)
                    .map_err(failed)?;
                for v in &mut self.row {
                    *v = deeper[usize::from(*v)];
                }
            }
        }
        Ok(&self.row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn black_ink_becomes_black_and_white_stays() {
        let same = deepen([0; 3]);
        assert!((0..=255).all(|v| same[usize::from(v)] == v));
        let table = deepen([41, 40, 40]);
        assert_eq!((table[20], table[40], table[255]), (0, 0, 255));
        assert!(table.is_sorted() && table[128] > 118);
    }
}
