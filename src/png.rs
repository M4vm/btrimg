use std::io::{BufRead, Seek, SeekFrom, Write};

use png::text_metadata::ITXtChunk;
use png::{
    BitDepth, ColorType, Decoder, DecodingError, Encoder, EncodingError, Info, Reader,
    Transformations,
};

use crate::limits::Budget;
use crate::metadata::{Metadata, PngChunks};
use crate::orient::Orientation;
use crate::row::{ImageInfo, PixelFormat, RowSource};
use crate::{Error, Result};

pub(crate) struct PngSource<R: BufRead + Seek> {
    reader: Reader<R>,
    info: ImageInfo,
    orientation: Orientation,
    metadata: Metadata,
    /// Interlaced images arrive out of order, so they are decoded whole.
    interlaced: bool,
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
    pub(crate) fn new(mut input: R, want_xmp: bool, budget: &mut Budget) -> Result<Self> {
        let chunks = PngChunks::read(&mut input, want_xmp);
        input.seek(SeekFrom::Start(0))?;
        let mut decoder = Decoder::new(input);
        // Compressed text is unused and can expand enormously. So can a profile,
        // which was read above with a limit.
        decoder.set_ignore_text_chunk(true);
        decoder.set_ignore_iccp_chunk(true);
        // 8 bits per channel, with palettes and transparency expanded.
        decoder.set_transformations(Transformations::normalize_to_color8());
        let header = decoder.read_header_info().map_err(decode_error)?;
        let (width, height) = (header.width as usize, header.height as usize);
        budget.check_size(width, height)?;
        // The decoder keeps two rows, of up to 8 bytes per pixel.
        budget.claim(&[width, 16])?;

        let reader = decoder.read_info().map_err(decode_error)?;
        let format = match reader.output_color_type() {
            (ColorType::Grayscale, BitDepth::Eight) => PixelFormat::Luma,
            (ColorType::GrayscaleAlpha, BitDepth::Eight) => PixelFormat::LumaA,
            (ColorType::Rgb, BitDepth::Eight) => PixelFormat::Rgb,
            (ColorType::Rgba, BitDepth::Eight) => PixelFormat::Rgba,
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
            let row = self.reader.next_row().map_err(decode_error)?;
            return row
                .map(|r| r.data())
                .ok_or_else(|| Error::Decode("unexpected end of image data".into()));
        }
        let len = self.info.row_len();
        if self.image.is_empty() {
            self.image = vec![0; len * self.info.height];
            self.reader
                .next_frame(&mut self.image)
                .map_err(decode_error)?;
        }
        self.y += 1;
        Ok(&self.image[(self.y - 1) * len..][..len])
    }
}

/// `source` must not be YCbCr.
pub(crate) fn encode<S: RowSource, W: Write>(
    mut source: S,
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
    header.color_type = match info.format {
        PixelFormat::Luma => ColorType::Grayscale,
        PixelFormat::LumaA => ColorType::GrayscaleAlpha,
        PixelFormat::Rgb => ColorType::Rgb,
        PixelFormat::Rgba => ColorType::Rgba,
        PixelFormat::YCbCr | PixelFormat::YCbCrRepeated | PixelFormat::Cmyk => {
            unreachable!("PNG output is converted to RGB first")
        }
    };
    let encode_error = |e| match e {
        EncodingError::IoError(e) => Error::Io(e),
        e => Error::Encode(e.to_string()),
    };
    let encoder = Encoder::with_info(writer, header).map_err(encode_error)?;
    let mut writer = encoder.write_header().map_err(encode_error)?;
    let mut rows = writer
        .stream_writer_with_size(32 * 1024)
        .map_err(encode_error)?;
    for _ in 0..info.height {
        rows.write_all(source.next_row()?)?;
    }
    rows.finish().map_err(encode_error)?;
    writer.finish().map_err(encode_error)
}
