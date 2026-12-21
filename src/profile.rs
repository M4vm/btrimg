//! Colour profiles, which say what the stored colours look like.
//!
//! Unless the pixels are converted (see [`crate::srgb`]), the output needs the
//! same profile as the input. They are optional: a broken one is dropped rather than an error.

use std::io::{self, BufRead, Read, Seek, SeekFrom};

use crate::row::PixelFormat;

/// Larger profiles are dropped. Those for photos are mostly under 4 KB, and a
/// small PNG chunk could otherwise expand enormously.
pub(crate) const MAX_LEN: usize = 4 << 20;

/// Whether `profile` is sound and describes the kind of pixels in `format`.
/// CMYK profiles, for one, stop applying once the pixels are RGB.
pub(crate) fn fits(profile: &[u8], format: PixelFormat) -> bool {
    let space = match format {
        PixelFormat::Luma | PixelFormat::LumaA => b"GRAY",
        _ => b"RGB ",
    };
    let stated = profile.first_chunk().map(|n| u32::from_be_bytes(*n));
    (128..=MAX_LEN).contains(&profile.len())
        && stated.is_some_and(|n| n as usize <= profile.len())
        && profile[36..40] == *b"acsp"
        && profile[16..20] == *space
}

/// Reads the profile of a PNG, from the start of the file. Leaves `input`
/// anywhere.
pub(crate) fn from_png(input: &mut (impl BufRead + Seek)) -> io::Result<Option<Vec<u8>>> {
    input.seek(SeekFrom::Start(8))?;
    loop {
        let mut header = [0; 8];
        input.read_exact(&mut header)?;
        let [a, b, c, d, kind @ ..] = header;
        let len = u32::from_be_bytes([a, b, c, d]);
        match &kind {
            b"iCCP" => {
                let mut chunk = input.take(len.into());
                // A name of up to 79 bytes and a zero, then the method.
                let mut name = Vec::new();
                chunk.by_ref().take(80).read_until(0, &mut name)?;
                let mut method = [0];
                chunk.read_exact(&mut method)?;
                if name.last() != Some(&0) || method != [0] {
                    return Ok(None);
                }
                let mut profile = Vec::new();
                flate2::read::ZlibDecoder::new(chunk)
                    .take(MAX_LEN as u64 + 1)
                    .read_to_end(&mut profile)?;
                return Ok(Some(profile));
            }
            // It has to come before these.
            b"PLTE" | b"IDAT" | b"IEND" => return Ok(None),
            // The data and its checksum.
            _ => input.seek(SeekFrom::Current(i64::from(len) + 4))?,
        };
    }
}
