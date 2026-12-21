use std::cell::RefCell;
use std::io::Write;

use jpeg_encoder::{ChromaSubsamplingMethod, Encoder, EncodingError, ImageBuffer, JpegColorType};
use zune_core::bytestream::ZByteReaderTrait;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::{JpegDecoder, ScanlineReadStatus};

use crate::row::{ImageInfo, PixelFormat, RowSource};
use crate::{Error, Result};

/// Enough for one 4:2:0 MCU row, which lets the decoder write straight into
/// our buffer.
const STRIP_ROWS: usize = 16;

pub(crate) struct JpegSource<T: ZByteReaderTrait> {
    decoder: JpegDecoder<T>,
    info: ImageInfo,
    strip: Vec<u8>,
    strip_rows: usize,
    strip_pos: usize,
}

fn decode_error(e: impl std::fmt::Debug) -> Error {
    Error::Decode(format!("{e:?}"))
}

impl<T: ZByteReaderTrait> JpegSource<T> {
    pub(crate) fn new(reader: T) -> Result<Self> {
        let options = DecoderOptions::default();
        let mut decoder = JpegDecoder::new_with_options(reader, options);
        decoder.decode_headers().map_err(decode_error)?;
        let (format, out) = match decoder.input_colorspace() {
            Some(ColorSpace::Luma) => (PixelFormat::Luma, ColorSpace::Luma),
            Some(ColorSpace::YCbCr) => (PixelFormat::YCbCr, ColorSpace::YCbCr),
            _ => (PixelFormat::Rgb, ColorSpace::RGB),
        };
        decoder.set_options(options.jpeg_set_out_colorspace(out));
        let (width, height) = decoder
            .dimensions()
            .ok_or_else(|| Error::Decode("missing dimensions".into()))?;
        if width == 0 || height == 0 {
            return Err(Error::Decode("image has a zero dimension".into()));
        }
        let info = ImageInfo {
            width,
            height,
            format,
        };
        Ok(Self {
            decoder,
            info,
            strip: vec![0; info.row_len() * STRIP_ROWS],
            strip_rows: 0,
            strip_pos: 0,
        })
    }
}

impl<T: ZByteReaderTrait> RowSource for JpegSource<T> {
    fn info(&self) -> ImageInfo {
        self.info
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        let len = self.info.row_len();
        if self.strip_pos == self.strip_rows {
            let status = self
                .decoder
                .scanline_output()
                .read_scanlines(&mut self.strip, len)
                .map_err(decode_error)?;
            match status {
                ScanlineReadStatus::RowsProcessed { rows } if rows > 0 => {
                    self.strip_rows = rows;
                    self.strip_pos = 0;
                }
                _ => return Err(Error::Decode("unexpected end of image data".into())),
            }
        }
        let start = self.strip_pos * len;
        self.strip_pos += 1;
        Ok(&self.strip[start..start + len])
    }
}

/// Feeds rows to `jpeg-encoder`, which asks for them in order but repeats the
/// last one to fill the final block.
struct PullBuffer<S> {
    width: u16,
    height: u16,
    format: PixelFormat,
    state: RefCell<PullState<S>>,
}

struct PullState<S> {
    source: S,
    row: Vec<u8>,
    rows_read: usize,
    error: Option<Error>,
}

impl<S: RowSource> ImageBuffer for &PullBuffer<S> {
    fn get_jpeg_color_type(&self) -> JpegColorType {
        match self.format {
            PixelFormat::Luma => JpegColorType::Luma,
            PixelFormat::Rgb | PixelFormat::YCbCr => JpegColorType::Ycbcr,
        }
    }

    fn width(&self) -> u16 {
        self.width
    }

    fn height(&self) -> u16 {
        self.height
    }

    fn fill_buffers(&self, y: u16, buffers: &mut [Vec<u8>; 4]) {
        let state = &mut *self.state.borrow_mut();
        debug_assert!(
            usize::from(y) + 1 >= state.rows_read,
            "rows requested out of order"
        );
        while state.rows_read <= usize::from(y) {
            // This trait cannot report errors: keep the first one, stop reading
            // and let `encode` return it.
            if state.error.is_none() {
                match state.source.next_row() {
                    Ok(row) => state.row.copy_from_slice(row),
                    Err(e) => state.error = Some(e),
                }
            }
            state.rows_read += 1;
        }
        let [a, b, c, _] = buffers;
        match self.format {
            PixelFormat::Luma => a.extend_from_slice(&state.row),
            PixelFormat::YCbCr => {
                let n = usize::from(self.width);
                split_channels(&state.row, [grow(a, n), grow(b, n), grow(c, n)]);
            }
            PixelFormat::Rgb => {
                for p in state.row.chunks_exact(3) {
                    let (y, cb, cr) = jpeg_encoder::rgb_to_ycbcr(p[0], p[1], p[2]);
                    a.push(y);
                    b.push(cb);
                    c.push(cr);
                }
            }
        }
    }
}

/// Appends `n` bytes and returns them.
fn grow(v: &mut Vec<u8>, n: usize) -> &mut [u8] {
    let start = v.len();
    v.resize(start + n, 0);
    &mut v[start..]
}

fn split_channels(row: &[u8], planes: [&mut [u8]; 3]) {
    #[inline(always)]
    fn split(row: &[u8], [a, b, c]: [&mut [u8]; 3]) {
        for (((p, a), b), c) in row.chunks_exact(3).zip(a).zip(b).zip(c) {
            (*a, *b, *c) = (p[0], p[1], p[2]);
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // The same safe loop, but the compiler may vectorise it with AVX2.
        #[target_feature(enable = "avx2")]
        fn avx2(row: &[u8], planes: [&mut [u8]; 3]) {
            split(row, planes);
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was just checked.
            return unsafe { avx2(row, planes) };
        }
    }
    split(row, planes);
}

pub(crate) fn encode<S: RowSource, W: Write>(source: S, quality: u8, writer: W) -> Result<()> {
    let info = source.info();
    let side = |n: usize| {
        u16::try_from(n)
            .map_err(|_| Error::InvalidArgument(format!("{n} px is too large for JPEG")))
    };
    let buffer = PullBuffer {
        width: side(info.width)?,
        height: side(info.height)?,
        format: info.format,
        state: RefCell::new(PullState {
            source,
            row: vec![0; info.row_len()],
            rows_read: 0,
            error: None,
        }),
    };
    let mut encoder = Encoder::new(writer, quality);
    // The default drops chroma samples, which causes colour aliasing.
    encoder.set_chroma_subsampling_method(ChromaSubsamplingMethod::Average);
    let result = encoder.encode_image(&buffer);
    if let Some(e) = buffer.state.into_inner().error {
        return Err(e);
    }
    result.map_err(|e| match e {
        EncodingError::IoError(e) => Error::Io(e),
        e => Error::Encode(e.to_string()),
    })
}
