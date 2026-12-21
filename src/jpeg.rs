use std::cell::RefCell;
use std::io::Write;

use jpeg_encoder::{ChromaSubsamplingMethod, Encoder, EncodingError, ImageBuffer, JpegColorType};
use zune_core::bytestream::ZByteReaderTrait;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::{JpegDecoder, SampleRatios, ScanlineReadStatus};

use crate::limits::Budget;
use crate::orient::Orientation;
use crate::row::{ImageInfo, PixelFormat, RowSource};
use crate::{Error, Result};

/// Enough for one 4:2:0 MCU row, which lets the decoder write straight into
/// our buffer.
const STRIP_ROWS: usize = 16;

pub(crate) struct JpegSource<T: ZByteReaderTrait> {
    decoder: JpegDecoder<T>,
    info: ImageInfo,
    orientation: Orientation,
    strip: Vec<u8>,
    strip_rows: usize,
    strip_pos: usize,
}

fn decode_error(e: impl std::fmt::Debug) -> Error {
    Error::Decode(format!("{e:?}"))
}

impl<T: ZByteReaderTrait> JpegSource<T> {
    /// Colour images come out as YCbCr when `keep_ycbcr` is set and the file
    /// allows it, otherwise as RGB.
    pub(crate) fn new(reader: T, keep_ycbcr: bool, budget: &mut Budget) -> Result<Self> {
        // Size is checked below, against our own limits.
        let options = DecoderOptions::default()
            .set_max_width(65535)
            .set_max_height(65535);
        let mut decoder = JpegDecoder::new_with_options(reader, options);
        decoder.decode_headers().map_err(decode_error)?;
        let (format, out) = match decoder.input_colorspace() {
            Some(ColorSpace::Luma) => (PixelFormat::Luma, ColorSpace::Luma),
            Some(ColorSpace::YCbCr) if keep_ycbcr => (PixelFormat::YCbCr, ColorSpace::YCbCr),
            _ => (PixelFormat::Rgb, ColorSpace::RGB),
        };
        decoder.set_options(options.jpeg_set_out_colorspace(out));
        let header = decoder
            .info()
            .ok_or_else(|| Error::Decode("missing header".into()))?;
        let (width, height) = (usize::from(header.width), usize::from(header.height));
        budget.check_size(width, height)?;
        let info = ImageInfo {
            width,
            height,
            format,
        };

        let components = usize::from(header.components);
        // Our strip plus the decoder's own few rows of samples.
        budget.claim(&[width + 16, components.max(3), STRIP_ROWS, 4])?;
        if !header.sof.is_sequential_dct() || !is_interleaved(&mut decoder, components) {
            // Every 16-bit coefficient is kept, in two buffers. Half-samples
            // per pixel: luma 2, chroma less when subsampled.
            let half_samples = match (components, header.sample_ratio) {
                (3, SampleRatios::HV) => 3,
                (3, SampleRatios::H | SampleRatios::V) => 4,
                _ => components * 2,
            };
            budget.claim(&[
                width.next_multiple_of(16),
                height.next_multiple_of(16),
                half_samples,
                2,
            ])?;
        }
        let orientation = decoder
            .exif()
            .map_or(Orientation::default(), |e| Orientation::from_exif(e));
        Ok(Self {
            decoder,
            info,
            orientation,
            strip: vec![0; info.row_len() * STRIP_ROWS],
            strip_rows: 0,
            strip_pos: 0,
        })
    }

    pub(crate) fn orientation(&self) -> Orientation {
        self.orientation
    }
}

/// Whether the first scan holds every component. If not, the decoder has to
/// buffer the whole image, as it does for progressive files. It does not
/// expose this, so the scan header just before its position is read again.
fn is_interleaved<T: ZByteReaderTrait>(decoder: &mut JpegDecoder<T>, components: usize) -> bool {
    let reader = decoder.inner_reader();
    let Ok(end) = reader.position() else {
        return false;
    };
    let mut found = false;
    // Shortest first: a real short header cannot then pass for a longer one
    // made up from the bytes in front of it.
    for n in 1..=components {
        let len = 8 + 2 * n;
        let mut header = [0u8; 16];
        let Some(start) = end.checked_sub(len as u64) else {
            break;
        };
        if len > header.len()
            || reader.set_position(start as usize).is_err()
            || reader.read_exact_bytes(&mut header[..len]).is_err()
        {
            break;
        }
        if header[..5] == [0xFF, 0xDA, 0, (len - 2) as u8, n as u8] {
            found = n == components;
            break;
        }
    }
    reader.set_position(end as usize).is_ok() && found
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
            _ => JpegColorType::Ycbcr,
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
            _ => {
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

/// `source` must not have alpha.
pub(crate) fn encode<S: RowSource, W: Write>(source: S, quality: u8, writer: W) -> Result<()> {
    let info = source.info();
    debug_assert!(!info.format.has_alpha());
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
