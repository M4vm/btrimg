//! Reading and writing WebP.

mod animation;
mod bits;
mod filter;
mod lossless;
mod lossless_out;
mod lossy;
mod predict;
mod read;
mod tables;
mod transform;
mod vp8;

use std::io::Write;

pub(crate) use animation::{count, WebpEncoder, WebpFrames, ENCODER_MEMORY};
pub(crate) use read::{File, WebpSource};

use crate::metadata::Metadata;
use crate::row::{ImageInfo, PixelFormat, RowSource};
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

fn check_side(width: usize, height: usize) -> Result<()> {
    if width.max(height) > vp8::MAX_SIDE {
        return Err(Error::InvalidArgument(format!(
            "{width}x{height} px is too large for WebP, which allows {} per side",
            vp8::MAX_SIDE
        )));
    }
    Ok(())
}

/// Names and contents.
type Chunks = Vec<([u8; 4], Vec<u8>)>;

/// Writes a lossy WebP. `source` must not be CMYK.
pub(crate) fn encode<S: RowSource, W: Write>(
    source: S,
    quality: u8,
    metadata: Metadata,
    writer: W,
) -> Result<()> {
    let info = source.info();
    let (chunks, see_through) = lossy_picture(source, quality)?;
    write_file(
        (info.width, info.height),
        see_through,
        metadata,
        chunks,
        writer,
    )
}

/// The chunks of a lossy picture, and whether any of it is transparent.
fn lossy_picture<S: RowSource>(mut source: S, quality: u8) -> Result<(Chunks, bool)> {
    let info = source.info();
    let (width, height) = (info.width, info.height);
    check_side(width, height)?;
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

    let see_through = alpha.iter().any(|&a| a != 255);
    let mut chunks = Vec::new();
    if see_through {
        chunks.push((*b"ALPH", encode_alpha(&alpha, width, height)?));
    }
    drop(alpha);
    chunks.push((*b"VP8 ", frame));
    Ok((chunks, see_through))
}

/// Writes a file around the chunks of a picture. If they are not all it needs,
/// that starts with a chunk that says so.
fn write_file<W: Write>(
    (width, height): (usize, usize),
    see_through: bool,
    metadata: Metadata,
    picture: Chunks,
    mut writer: W,
) -> Result<()> {
    let Metadata {
        profile, exif, xmp, ..
    } = metadata;
    let mut chunks = Vec::new();
    let flags = u8::from(profile.is_some()) << 5
        | u8::from(see_through) << 4
        | u8::from(exif.is_some()) << 3
        | u8::from(xmp.is_some()) << 2;
    let flags = flags | u8::from(picture[0].0 == *b"ANIM") << 1;
    if picture.len() > 1 || flags & !(1 << 4) != 0 {
        let mut header = vec![flags, 0, 0, 0];
        for side in [width, height] {
            header.extend(&(side as u32 - 1).to_le_bytes()[..3]);
        }
        chunks.push((*b"VP8X", header));
    }
    if let Some(profile) = profile {
        chunks.push((*b"ICCP", profile));
    }
    chunks.extend(picture);
    chunks.extend(exif.map(|exif| (*b"EXIF", exif)));
    chunks.extend(xmp.map(|xmp| (*b"XMP ", xmp)));

    let sizes = chunks.iter().map(|(_, c)| 8 + c.len() + c.len() % 2);
    let size = u32::try_from(4 + sizes.sum::<usize>())
        .map_err(|_| Error::Encode("the result is too large for WebP".into()))?;
    writer.write_all(b"RIFF")?;
    writer.write_all(&size.to_le_bytes())?;
    writer.write_all(b"WEBP")?;
    write_chunks(chunks, &mut writer)
}

fn write_chunks(chunks: Chunks, writer: &mut impl Write) -> Result<()> {
    for (name, content) in chunks {
        writer.write_all(&name)?;
        writer.write_all(&(content.len() as u32).to_le_bytes())?;
        writer.write_all(&content)?;
        writer.write_all(&[0][..content.len() % 2])?;
    }
    Ok(())
}

/// Bytes that encoding needs at most, beside a few rows.
pub(crate) fn encoder_memory(info: ImageInfo) -> usize {
    let pixels = info.width.saturating_mul(info.height);
    // The choices for a very detailed picture at high quality.
    let lossy = pixels.saturating_mul(2);
    if !info.format.has_alpha() {
        return lossy;
    }
    // Transparency is also kept until the end.
    lossy
        .saturating_add(pixels)
        .saturating_add(lossless_memory(info))
}

/// Transparency without loss. It is stored like the green of a lossless WebP
/// without its header.
fn encode_alpha(alpha: &[u8], width: usize, height: usize) -> Result<Vec<u8>> {
    let mut rows = alpha.chunks_exact(width);
    let (mut out, _) = lossless_out::encode((width, height), false, |out| {
        for (out, &a) in out.iter_mut().zip(rows.next().unwrap_or_default()) {
            *out = u32::from_le_bytes([a, a, a, 255]);
        }
        Ok(())
    })?;
    // Compressed, not filtered.
    out.insert(0, 1);
    Ok(out)
}

/// Writes a lossless WebP. `source` must hold gray or RGB.
pub(crate) fn encode_lossless<S: RowSource, W: Write>(
    source: S,
    metadata: Metadata,
    writer: W,
) -> Result<()> {
    let info = source.info();
    let (chunks, see_through) = lossless_picture(source)?;
    write_file(
        (info.width, info.height),
        see_through,
        metadata,
        chunks,
        writer,
    )
}

/// The same as [`lossy_picture`] without loss.
fn lossless_picture<S: RowSource>(mut source: S) -> Result<(Chunks, bool)> {
    let info = source.info();
    let size = (info.width, info.height);
    check_side(info.width, info.height)?;
    let (mut data, see_through) = lossless_out::encode(size, info.format.has_alpha(), |out| {
        let row = source.next_row()?;
        let pack = |r, g, b, a| u32::from_le_bytes([b, g, r, a]);
        match info.format {
            PixelFormat::Luma => {
                for (out, &v) in out.iter_mut().zip(row) {
                    *out = pack(v, v, v, 255);
                }
            }
            PixelFormat::LumaA => {
                for (out, p) in out.iter_mut().zip(row.chunks_exact(2)) {
                    *out = pack(p[0], p[0], p[0], p[1]);
                }
            }
            PixelFormat::Rgb => {
                for (out, p) in out.iter_mut().zip(row.chunks_exact(3)) {
                    *out = pack(p[0], p[1], p[2], 255);
                }
            }
            PixelFormat::Rgba => {
                for (out, p) in out.iter_mut().zip(row.chunks_exact(4)) {
                    *out = pack(p[0], p[1], p[2], p[3]);
                }
            }
            _ => unreachable!("lossless output is converted to 8-bit RGB first"),
        }
        Ok(())
    })?;
    drop(source);
    lossless_out::add_header(&mut data, size, see_through);
    Ok((vec![(*b"VP8L", data)], see_through))
}

/// Bytes that encoding a lossless picture needs at most.
pub(crate) fn lossless_memory(info: ImageInfo) -> usize {
    let pixels = info.width.saturating_mul(info.height);
    // A small picture needs less for the search, too.
    let fixed = lossless_out::FIXED_MEMORY.min((1 << 20) + pixels.saturating_mul(48));
    pixels
        .saturating_mul(lossless_out::BYTES_PER_PIXEL)
        .saturating_add(fixed)
}
