//! Reading and writing WebP.

mod bits;
mod filter;
mod lossless;
mod lossy;
mod predict;
mod read;
mod tables;
mod transform;
mod vp8;

use std::io::Write;

use image_webp::{ColorType, WebPEncoder};
pub(crate) use read::{File, WebpSource};

use crate::metadata::Metadata;
use crate::row::{PixelFormat, RowSource};
use crate::{Error, Result};

/// Two rows, with the last pixel repeated to fill whole macroblocks.
struct Pair {
    rows: [Vec<u8>; 2],
    /// Gray is stored as RGB.
    channels: usize,
}

/// Converts two rows to the limited range that WebP uses.
#[inline(always)]
fn convert(pair: &Pair, ycbcr: bool, y: &mut [u8], u: &mut [u8], v: &mut [u8]) {
    let n = pair.channels;
    let width = y.len() / 2;
    for (row, y) in pair.rows.iter().zip(y.chunks_exact_mut(width)) {
        for (p, y) in row.chunks_exact(n).zip(y) {
            let [a, b, c] = [i32::from(p[0]), i32::from(p[1]), i32::from(p[2])];
            let sum = if ycbcr {
                a * 56284
            } else {
                16839 * a + 33059 * b + 6420 * c
            };
            *y = ((sum + (16 << 16) + (1 << 15)) >> 16) as u8;
        }
    }
    let [top, bottom] = &pair.rows;
    let pixels = top.chunks_exact(n * 2).zip(bottom.chunks_exact(n * 2));
    for (((t, b), u), v) in pixels.zip(u).zip(v) {
        let sum = |c: usize| {
            i32::from(t[c]) + i32::from(t[c + n]) + i32::from(b[c]) + i32::from(b[c + n])
        };
        let [x, y, z] = [sum(0), sum(1), sum(2)];
        let (cb, cr) = if ycbcr {
            ((y - 512) * 57569, (z - 512) * 57569)
        } else {
            (
                -9719 * x - 19081 * y + 28800 * z,
                28800 * x - 24116 * y - 4684 * z,
            )
        };
        let scale = |c: i32| ((c + (128 << 18) + (1 << 17)) >> 18).clamp(0, 255) as u8;
        (*u, *v) = (scale(cb), scale(cr));
    }
}

/// Writes a lossy WebP. `source` must not be CMYK.
pub(crate) fn encode<S: RowSource, W: Write>(
    mut source: S,
    quality: u8,
    metadata: Metadata,
    mut writer: W,
) -> Result<()> {
    let info = source.info();
    let (width, height) = (info.width, info.height);
    if width.max(height) > vp8::MAX_SIDE {
        return Err(Error::InvalidArgument(format!(
            "{width}x{height} px is too large for WebP, which allows {} per side",
            vp8::MAX_SIDE
        )));
    }
    let ycbcr = matches!(info.format, PixelFormat::YCbCr | PixelFormat::YCbCrRepeated);
    let channels = info.format.channels();
    let padded = width.div_ceil(16) * 16;
    let mut pair = Pair {
        rows: [vec![0; padded * 3], vec![0; padded * 3]],
        channels: 3,
    };
    let mut alpha = Vec::new();
    if info.format.has_alpha() {
        alpha.reserve_exact(width * height);
    }
    let (mut y, mut u, mut v) = (
        vec![0; padded * 16],
        vec![0; padded * 4],
        vec![0; padded * 4],
    );
    let mut encoder = vp8::Encoder::new(width, height, quality);
    for top in (0..height).step_by(16) {
        for i in 0..8 {
            for j in 0..2 {
                if top + i * 2 + j >= height {
                    // Repeat the last row.
                    if j == 1 {
                        let [first, second] = &mut pair.rows;
                        second.copy_from_slice(first);
                    } else {
                        pair.rows.swap(0, 1);
                        let [first, second] = &mut pair.rows;
                        second.copy_from_slice(first);
                    }
                    continue;
                }
                let row = source.next_row()?;
                let out = &mut pair.rows[j];
                if channels >= 3 {
                    if channels == 3 {
                        out[..width * 3].copy_from_slice(row);
                    } else {
                        for (out, p) in out.chunks_exact_mut(3).zip(row.chunks_exact(4)) {
                            out.copy_from_slice(&p[..3]);
                        }
                    }
                } else {
                    for (out, p) in out.chunks_exact_mut(3).zip(row.chunks_exact(channels)) {
                        out.fill(p[0]);
                    }
                }
                let last = [out[width * 3 - 3], out[width * 3 - 2], out[width * 3 - 1]];
                for p in out[width * 3..].chunks_exact_mut(3) {
                    p.copy_from_slice(&last);
                }
                if info.format.has_alpha() {
                    alpha.extend(row.chunks_exact(channels).map(|p| p[channels - 1]));
                }
            }
            let half = padded / 2;
            convert(
                &pair,
                ycbcr,
                &mut y[i * 2 * padded..][..padded * 2],
                &mut u[i * half..][..half],
                &mut v[i * half..][..half],
            );
        }
        encoder.push(vp8::Strip {
            y: &y,
            u: &u,
            v: &v,
        });
    }
    drop(source);
    let frame = encoder.finish().ok_or_else(|| {
        Error::Encode("the picture has too much detail for its size to fit in a WebP".into())
    })?;

    let mut chunks: Vec<([u8; 4], Vec<u8>)> = Vec::new();
    let see_through = alpha.iter().any(|&a| a != 255);
    let Metadata { profile, exif, xmp } = metadata;
    let flags = u8::from(profile.is_some()) << 5
        | u8::from(see_through) << 4
        | u8::from(exif.is_some()) << 3
        | u8::from(xmp.is_some()) << 2;
    if flags != 0 {
        let mut header = vec![flags, 0, 0, 0];
        for side in [width, height] {
            header.extend(&(side as u32 - 1).to_le_bytes()[..3]);
        }
        chunks.push((*b"VP8X", header));
    }
    if let Some(profile) = profile {
        chunks.push((*b"ICCP", profile));
    }
    if see_through {
        chunks.push((*b"ALPH", encode_alpha(&alpha, width, height)?));
    }
    drop(alpha);
    chunks.push((*b"VP8 ", frame));
    chunks.extend(exif.map(|exif| (*b"EXIF", exif)));
    chunks.extend(xmp.map(|xmp| (*b"XMP ", xmp)));

    let sizes = chunks.iter().map(|(_, c)| 8 + c.len() + c.len() % 2);
    let size = u32::try_from(4 + sizes.sum::<usize>())
        .map_err(|_| Error::Encode("the result is too large for WebP".into()))?;
    writer.write_all(b"RIFF")?;
    writer.write_all(&size.to_le_bytes())?;
    writer.write_all(b"WEBP")?;
    for (name, content) in chunks {
        writer.write_all(&name)?;
        writer.write_all(&(content.len() as u32).to_le_bytes())?;
        writer.write_all(&content)?;
        writer.write_all(&[0][..content.len() % 2])?;
    }
    Ok(())
}

/// Bytes per pixel that encoding needs, beside a few rows.
pub(crate) fn encoder_memory(format: PixelFormat) -> usize {
    // The choices for a very detailed picture at high quality. For transparency
    // also a copy, one as a full picture, and the result.
    2 + if format.has_alpha() { 6 } else { 0 }
}

/// Transparency without loss. It is stored like the green of a lossless WebP
/// without its headers.
fn encode_alpha(alpha: &[u8], width: usize, height: usize) -> Result<Vec<u8>> {
    let mut file = Vec::new();
    WebPEncoder::new(&mut file)
        .encode(alpha, width as u32, height as u32, ColorType::L8)
        .map_err(|e| Error::Encode(e.to_string()))?;
    // RIFF, size, WEBP, VP8L, size, and a header that is exactly five bytes long.
    const HEADERS: usize = 12 + 8 + 5;
    let mut out = file.split_off(HEADERS);
    // Compressed, not filtered.
    out.insert(0, 1);
    Ok(out)
}
