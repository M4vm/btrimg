//! Colour profiles, which say what the stored colours look like.
//!
//! Unless the pixels are converted (see [`crate::srgb`]), the output needs the
//! same profile as the input. They are optional: a broken one is dropped rather than an error.

use std::io::{self, BufRead, Read};

use moxcms::{
    Chromaticity, CicpColorPrimaries, CicpProfile, ColorPrimaries, ColorProfile, LocalizableString,
    MatrixCoefficients, ProfileText, ToneReprCurve, TransferCharacteristics, XyY,
};

use crate::row::PixelFormat;

/// Larger profiles are dropped. Those for photos are mostly under 4 KB, and a
/// small PNG chunk could otherwise expand enormously.
pub(crate) const MAX_LEN: usize = 4 << 20;

/// Whether `profile` is sound and describes the kind of pixels in `format`.
/// CMYK profiles, for one, stop applying once the pixels are RGB.
pub(crate) fn fits(profile: &[u8], format: PixelFormat) -> bool {
    let space = if format.is_gray() { b"GRAY" } else { b"RGB " };
    let stated = profile.first_chunk().map(|n| u32::from_be_bytes(*n));
    (128..=MAX_LEN).contains(&profile.len())
        && stated.is_some_and(|n| n as usize <= profile.len())
        && profile[36..40] == *b"acsp"
        && profile[16..20] == *space
}

/// What the chunks of a PNG say about its colours.
#[derive(Default)]
pub(crate) struct PngColours {
    profile: Option<Vec<u8>>,
    /// Numbers for the primaries, the curve, the matrix and the range.
    code: Option<[u8; 4]>,
    is_srgb: bool,
    /// What the light was raised to, times 100000.
    gamma: Option<u32>,
    /// x and y of white, red, green and blue, times 100000.
    primaries: Option<[u32; 8]>,
}

impl PngColours {
    /// Notes a chunk, if it is about colours. Unreadable ones are skipped.
    pub(crate) fn read(&mut self, kind: &[u8; 4], content: &mut impl BufRead) {
        fn number(input: &mut impl BufRead) -> io::Result<u32> {
            let mut b = [0; 4];
            input.read_exact(&mut b)?;
            Ok(u32::from_be_bytes(b))
        }
        let _ = (|| -> io::Result<()> {
            match kind {
                b"iCCP" => self.profile = read_iccp(content)?,
                b"sRGB" => self.is_srgb = true,
                b"cICP" => {
                    let mut code = [0; 4];
                    content.read_exact(&mut code)?;
                    self.code = Some(code);
                }
                b"gAMA" => self.gamma = Some(number(content)?),
                b"cHRM" => {
                    let mut values = [0; 8];
                    for v in &mut values {
                        *v = number(content)?;
                    }
                    self.primaries = Some(values);
                }
                _ => {}
            }
            Ok(())
        })();
    }

    /// The profile to use, not checked if it is from the file. `None` stands for
    /// sRGB. Other formats have no such chunks, so they are turned into a profile.
    pub(crate) fn into_profile(self, format: PixelFormat) -> Option<Vec<u8>> {
        let gray = format.is_gray();
        // The order is from the PNG specification.
        // PNG allows no other matrix and range.
        if let Some([primaries, curve, 0, 1]) = self.code {
            match from_numbers(primaries.into(), curve.into(), gray) {
                Numbers::Srgb => return None,
                Numbers::Profile(profile) => return Some(profile),
                Numbers::Unknown => {}
            }
        }
        if self.profile.is_some() || self.is_srgb {
            return self.profile;
        }
        // Without a curve, browsers ignore the primaries too.
        let gamma = f64::from(self.gamma.filter(|g| (10_000..=1_000_000).contains(g))?) / 1e5;
        const SRGB: [f64; 8] = [0.3127, 0.329, 0.64, 0.33, 0.3, 0.6, 0.15, 0.06];
        let primaries = self
            .primaries
            .map(|p| p.map(|v| f64::from(v) / 1e5))
            .filter(|p| p.chunks(2).all(|c| c[1] > 0.0 && c[0] + c[1] <= 1.0))
            // On one line they make no colours.
            .filter(|&[_, _, rx, ry, gx, gy, bx, by]| {
                ((gx - rx) * (by - ry) - (gy - ry) * (bx - rx)).abs() > 1e-3
            })
            .unwrap_or(SRGB);
        let same_colours = primaries
            .iter()
            .zip(SRGB)
            .all(|(a, b)| (a - b).abs() < 0.002);
        // This is how sRGB is written in these chunks.
        if (gamma - 1.0 / 2.2).abs() < 0.002 && (gray || same_colours) {
            return None;
        }
        let [wx, wy, rx, ry, gx, gy, bx, by] = primaries;
        let at = |x: f64, y: f64| Chromaticity::new(x as f32, y as f32);
        let mut profile = ColorProfile::new_srgb();
        profile.update_rgb_colorimetry(
            XyY {
                x: wx,
                y: wy,
                yb: 1.0,
            },
            ColorPrimaries {
                red: at(rx, ry),
                green: at(gx, gy),
                blue: at(bx, by),
            },
        );
        let curve = ToneReprCurve::Parametric(vec![(1.0 / gamma) as f32]);
        profile.red_trc = Some(curve.clone());
        profile.green_trc = Some(curve.clone());
        profile.blue_trc = Some(curve);
        finish(profile, gray)
    }
}

/// The profile for the brightness of an image that has an RGB one.
pub(crate) fn to_gray(profile: &[u8]) -> Option<Vec<u8>> {
    if !fits(profile, PixelFormat::Rgb) {
        return None;
    }
    let profile = crate::srgb::read(profile)?;
    // The three curves are the same in all but broken or odd profiles.
    profile.green_trc.is_some().then(|| finish(profile, true))?
}

/// What numbers from ITU-T H.273 say about colours.
pub(crate) enum Numbers {
    /// They are sRGB, or close enough.
    Srgb,
    Profile(Vec<u8>),
    Unknown,
}

pub(crate) fn from_numbers(primaries: u16, curve: u16, gray: bool) -> Numbers {
    // Video curves are shown like that of sRGB everywhere, and are close to it.
    const LIKE_SRGB: [u16; 6] = [1, 2, 6, 13, 14, 15];
    let like_srgb = LIKE_SRGB.contains(&curve);
    if primaries == 1 && like_srgb {
        return Numbers::Srgb;
    }
    let profile = || {
        let number = |n: u16| u8::try_from(n).ok();
        let profile = ColorProfile::new_from_cicp(CicpProfile {
            color_primaries: CicpColorPrimaries::try_from(number(primaries)?).ok()?,
            transfer_characteristics: TransferCharacteristics::try_from(if like_srgb {
                13
            } else {
                number(curve)?
            })
            .ok()?,
            // Profiles are for red, green and blue.
            matrix_coefficients: MatrixCoefficients::Identity,
            full_range: true,
        });
        // It leaves this out when it does not know the numbers.
        profile.red_trc.as_ref()?;
        finish(profile, gray)
    };
    profile().map_or(Numbers::Unknown, Numbers::Profile)
}

fn finish(mut profile: ColorProfile, gray: bool) -> Option<Vec<u8>> {
    let colorants = [
        profile.red_colorant,
        profile.green_colorant,
        profile.blue_colorant,
    ];
    // Extreme values may have no solution.
    let fine = |v: f64| v.is_finite() && v.abs() < 4.0;
    if !colorants
        .iter()
        .all(|c| fine(c.x) && fine(c.y) && fine(c.z))
    {
        return None;
    }
    if gray {
        let mut to = ColorProfile::new_gray_with_gamma(1.0);
        to.gray_trc = profile.green_trc.take();
        profile = to;
    }
    let text = |s: &str| {
        let text = LocalizableString::new("en".into(), "US".into(), s.into());
        Some(ProfileText::Localizable(vec![text]))
    };
    profile.description = text("From the colours of the file");
    profile.copyright = text("Public Domain");
    let mut profile = profile.encode().ok()?;
    // The time it was made. The same input should always give the same output.
    let date = [2000u16, 1, 1, 0, 0, 0].map(u16::to_be_bytes);
    profile
        .get_mut(24..36)?
        .copy_from_slice(date.as_flattened());
    Some(profile)
}

fn read_iccp(chunk: &mut impl BufRead) -> io::Result<Option<Vec<u8>>> {
    // A name of up to 79 bytes and a zero, then the method.
    let mut name = Vec::new();
    chunk.by_ref().take(80).read_until(0, &mut name)?;
    let mut method = [0];
    chunk.read_exact(&mut method)?;
    if name.last() != Some(&0) || method != [0] {
        return Ok(None);
    }
    let mut profile = Vec::new();
    flate2::bufread::ZlibDecoder::new(chunk)
        .take(MAX_LEN as u64 + 1)
        .read_to_end(&mut profile)?;
    Ok(Some(profile))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_become_profiles() {
        for (primaries, curve) in [(1, 13), (1, 1), (1, 2)] {
            let numbers = from_numbers(primaries, curve, false);
            assert!(matches!(numbers, Numbers::Srgb));
        }
        for (primaries, curve) in [(900, 13), (2, 2), (12, 900), (12, 3)] {
            let numbers = from_numbers(primaries, curve, false);
            assert!(matches!(numbers, Numbers::Unknown), "{primaries} {curve}");
        }
        let profile = |primaries, curve, gray| match from_numbers(primaries, curve, gray) {
            Numbers::Profile(profile) => profile,
            _ => panic!("{primaries} {curve}"),
        };
        for (primaries, curve) in [(12, 13), (9, 14), (9, 16), (1, 4)] {
            assert!(fits(&profile(primaries, curve, false), PixelFormat::Rgb));
            assert!(fits(&profile(primaries, curve, true), PixelFormat::Luma));
        }
        let p3 = ColorProfile::new_from_slice(&profile(12, 13, false)).unwrap();
        let real = ColorProfile::new_display_p3();
        assert!((p3.red_colorant.x - real.red_colorant.x).abs() < 1e-3);
        assert!((p3.green_colorant.y - real.green_colorant.y).abs() < 1e-3);
    }
}
