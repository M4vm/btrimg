use std::io::{BufRead, Seek, SeekFrom, Write};

use png::text_metadata::ITXtChunk;
use png::{
    BitDepth, ColorType, Decoder, DecodingError, Encoder, EncodingError, Filter, Info, Reader,
    Transformations,
};

use crate::limits::Budget;
use crate::metadata::{Metadata, PngChunks};
use crate::orient::Orientation;
use crate::palette::{Histogram, Mapper};
use crate::row::{ImageInfo, PixelFormat, RowSource};
use crate::{Error, Result};

pub(crate) struct PngSource<R: BufRead + Seek> {
    reader: Reader<R>,
    info: ImageInfo,
    orientation: Orientation,
    metadata: Metadata,
    /// Interlaced images arrive out of order, so they are decoded whole.
    interlaced: bool,
    /// That, or a row of 16-bit samples.
    image: Vec<u8>,
    y: usize,
}

fn decode_error(e: DecodingError) -> Error {
    match e {
        DecodingError::IoError(e) if e.kind() != std::io::ErrorKind::UnexpectedEof => Error::Io(e),
        DecodingError::LimitsExceeded => {
            Error::LimitExceeded("the PNG or its metadata is too large".into())
        }
        e => Error::Decode(e.to_string()),
    }
}

impl<R: BufRead + Seek> PngSource<R> {
    pub(crate) fn new(
        mut input: R,
        want_xmp: bool,
        want_deep: bool,
        budget: &mut Budget,
    ) -> Result<Self> {
        let chunks = PngChunks::read(&mut input, want_xmp);
        input.seek(SeekFrom::Start(0))?;
        let mut decoder = Decoder::new(input);
        // Compressed text is unused and can expand enormously. So can a profile,
        // which was read above with a limit.
        decoder.set_ignore_text_chunk(true);
        decoder.set_ignore_iccp_chunk(true);
        let header = decoder.read_header_info().map_err(decode_error)?;
        // At least 8 bits per channel, with palettes and transparency expanded.
        let transformations = if want_deep && header.bit_depth == BitDepth::Sixteen {
            Transformations::EXPAND
        } else {
            Transformations::normalize_to_color8()
        };
        let (width, height) = (header.width as usize, header.height as usize);
        budget.check_size(width, height)?;
        // The decoder keeps two rows, of up to 8 bytes per pixel.
        budget.claim(&[width, 16])?;
        decoder.set_transformations(transformations);

        let reader = decoder.read_info().map_err(decode_error)?;
        let format = match reader.output_color_type() {
            (ColorType::Grayscale, BitDepth::Eight) => PixelFormat::Luma,
            (ColorType::GrayscaleAlpha, BitDepth::Eight) => PixelFormat::LumaA,
            (ColorType::Rgb, BitDepth::Eight) => PixelFormat::Rgb,
            (ColorType::Rgba, BitDepth::Eight) => PixelFormat::Rgba,
            (ColorType::Grayscale, BitDepth::Sixteen) => PixelFormat::Luma16,
            (ColorType::GrayscaleAlpha, BitDepth::Sixteen) => PixelFormat::LumaA16,
            (ColorType::Rgb, BitDepth::Sixteen) => PixelFormat::Rgb16,
            (ColorType::Rgba, BitDepth::Sixteen) => PixelFormat::Rgba16,
            other => return Err(Error::Decode(format!("unsupported PNG layout {other:?}"))),
        };
        let info = ImageInfo {
            width,
            height,
            format,
        };
        let interlaced = reader.info().interlaced;
        if interlaced {
            budget.claim(&[info.row_len(), height])?;
        }
        let exif = reader.info().exif_metadata.as_deref();
        let orientation = exif.map_or(Orientation::default(), Orientation::from_exif);
        let metadata = Metadata {
            profile: chunks.colours.into_profile(format),
            exif: exif.map(Into::into),
            xmp: chunks.xmp,
            orientation,
        };
        Ok(Self {
            reader,
            info,
            orientation,
            metadata,
            interlaced,
            image: Vec::new(),
            y: 0,
        })
    }

    pub(crate) fn orientation(&self) -> Orientation {
        self.orientation
    }

    /// Not checked.
    pub(crate) fn take_metadata(&mut self) -> Metadata {
        std::mem::take(&mut self.metadata)
    }
}

impl<R: BufRead + Seek> RowSource for PngSource<R> {
    fn info(&self) -> ImageInfo {
        self.info
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        if !self.interlaced {
            let row = self
                .reader
                .next_row()
                .map_err(decode_error)?
                .ok_or_else(|| Error::Decode("unexpected end of image data".into()))?;
            if !self.info.format.is_deep() {
                return Ok(row.data());
            }
            self.image.clear();
            self.image.extend_from_slice(row.data());
            swap_bytes(&mut self.image);
            return Ok(&self.image);
        }
        let len = self.info.row_len();
        if self.image.is_empty() {
            self.image = vec![0; len * self.info.height];
            self.reader
                .next_frame(&mut self.image)
                .map_err(decode_error)?;
            if self.info.format.is_deep() {
                swap_bytes(&mut self.image);
            }
        }
        self.y += 1;
        Ok(&self.image[(self.y - 1) * len..][..len])
    }
}

/// Between the byte order of the machine and that of PNG.
fn swap_bytes(row: &mut [u8]) {
    for pair in row.as_chunks_mut().0 {
        *pair = u16::from_be_bytes(*pair).to_ne_bytes();
    }
}

/// What to store in a PNG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Every sample in 8 bits.
    Plain,
    /// The same in 16 bits.
    Deep,
    /// Up to 256 colours, with or without dithering.
    Palette(u16, bool),
}

/// Claims what [`encode`] needs beside a few rows.
pub(crate) fn claim_encoder(info: ImageInfo, kind: Kind, budget: &mut Budget) -> Result<()> {
    if let Kind::Palette(..) = kind {
        budget.claim(&[info.row_len(), info.height])?;
        budget.claim(&[Histogram::MEMORY + (1 << 20)])?;
        budget.claim(&[info.width, 64])?;
    }
    Ok(())
}

/// `source` must not be YCbCr, and only have 16 bits if `kind` says so.
pub(crate) fn encode<S: RowSource, W: Write>(
    mut source: S,
    kind: Kind,
    metadata: Metadata,
    writer: W,
) -> Result<()> {
    let info = source.info();
    let side = |n: usize| {
        u32::try_from(n).map_err(|_| Error::InvalidArgument(format!("{n} px is too large for PNG")))
    };
    let mut header = Info::with_size(side(info.width)?, side(info.height)?);
    header.icc_profile = metadata.profile.map(Into::into);
    header.exif_metadata = metadata.exif.map(Into::into);
    if let Some(xmp) = metadata.xmp.and_then(|x| String::from_utf8(x).ok()) {
        let xmp = ITXtChunk::new("XML:com.adobe.xmp", xmp);
        header.utf8_text.push(xmp);
    }
    header.bit_depth = BitDepth::Eight;
    header.color_type = match info.format.narrow() {
        PixelFormat::Luma => ColorType::Grayscale,
        PixelFormat::LumaA => ColorType::GrayscaleAlpha,
        PixelFormat::Rgb => ColorType::Rgb,
        PixelFormat::Rgba => ColorType::Rgba,
        _ => unreachable!("PNG output is converted to RGB first"),
    };
    let mut indexed = None;
    let mut image = Vec::new();
    match kind {
        Kind::Plain => {}
        Kind::Deep => header.bit_depth = BitDepth::Sixteen,
        Kind::Palette(colours, dither) => {
            let mut histogram = Histogram::new(false);
            image.reserve_exact(info.row_len() * info.height);
            for _ in 0..info.height {
                let row = source.next_row()?;
                histogram.add_row(row, info.format);
                image.extend_from_slice(row);
            }
            let palette = histogram.into_palette(colours.into());
            let count = palette.colours.len();
            // As plain gray, it has no loss either and compresses better.
            if info.format != PixelFormat::Luma || colours < 256 || count <= 16 {
                header.color_type = ColorType::Indexed;
                header.bit_depth = match count {
                    0..=2 => BitDepth::One,
                    3..=4 => BitDepth::Two,
                    5..=16 => BitDepth::Four,
                    _ => BitDepth::Eight,
                };
                let colours = palette.colours.iter();
                header.palette = Some(colours.flat_map(|c| [c[0], c[1], c[2]]).collect());
                // Those left out at the end are opaque.
                let alpha: Vec<u8> = palette.colours.iter().map(|c| c[3]).collect();
                let used = alpha.iter().rposition(|&a| a != 255).map_or(0, |i| i + 1);
                header.trns = (used > 0).then(|| alpha[..used].to_vec().into());
                indexed = Some(Mapper::new(&palette, info.width, dither));
            }
        }
    }
    let bits = header.bit_depth as usize;
    let encode_error = |e| match e {
        EncodingError::IoError(e) => Error::Io(e),
        e => Error::Encode(e.to_string()),
    };
    let mut encoder = Encoder::with_info(writer, header).map_err(encode_error)?;
    if indexed.is_some() {
        // The numbers of neighbouring colours have little to do with each other.
        encoder.set_filter(Filter::NoFilter);
    }
    let mut writer = encoder.write_header().map_err(encode_error)?;
    let mut rows = writer
        .stream_writer_with_size(32 * 1024)
        .map_err(encode_error)?;
    let mut out = Vec::new();
    for y in 0..info.height {
        let row = if image.is_empty() {
            source.next_row()?
        } else {
            &image[y * info.row_len()..][..info.row_len()]
        };
        if let Some(mapper) = &mut indexed {
            mapper.map_row(row, info.format, &mut out);
            pack(&mut out, bits);
            rows.write_all(&out)?;
        } else if kind == Kind::Deep {
            out.clear();
            if info.format.is_deep() {
                out.extend_from_slice(row);
                swap_bytes(&mut out);
            } else {
                // The same byte twice is the same share of the maximum.
                out.extend(row.iter().flat_map(|&v| [v, v]));
            }
            rows.write_all(&out)?;
        } else {
            rows.write_all(row)?;
        }
    }
    rows.finish().map_err(encode_error)?;
    writer.finish().map_err(encode_error)
}

/// Puts numbers of 1, 2 or 4 bits together in bytes, in place.
fn pack(row: &mut Vec<u8>, bits: usize) {
    if bits == 8 {
        return;
    }
    let per_byte = 8 / bits;
    let len = row.len().div_ceil(per_byte);
    for i in 0..len {
        let end = row.len().min((i + 1) * per_byte);
        let numbers = &row[i * per_byte..end];
        let shifts = (0..per_byte).rev().map(|n| n * bits);
        row[i] = numbers.iter().zip(shifts).fold(0, |b, (n, s)| b | n << s);
    }
    row.truncate(len);
}
