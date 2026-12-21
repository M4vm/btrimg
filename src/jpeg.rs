use std::cell::RefCell;
use std::io::{BufRead, Seek, SeekFrom, Write};

use jpeg_encoder::{
    ChromaSubsamplingMethod, Encoder, EncodingError, ImageBuffer, JpegColorType, SamplingFactor,
};
use zune_core::bytestream::ZByteReaderTrait;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::{JpegDecoder, PlaneInfo, RawImcuRowStatus, SampleRatios, ScanlineReadStatus};

use crate::baseline::{self, Header, Request};
use crate::buffered;
use crate::limits::Budget;
use crate::orient::Orientation;
use crate::resize::{Scaler, Window};
use crate::row::{ImageInfo, PixelFormat, RowSource};
use crate::{Error, Result};

/// Enough for one 4:2:0 MCU row, which lets the decoder write straight into
/// our buffer.
const STRIP_ROWS: usize = 16;

pub(crate) struct JpegSource<T: ZByteReaderTrait> {
    decoder: JpegDecoder<T>,
    /// Set when one of our own faster decoders can take this file.
    header: Option<Header>,
    info: ImageInfo,
    orientation: Orientation,
    /// Size of the whole image in `zune-jpeg`, and how many copies it needs for
    /// planes and for rows.
    coefficients: [usize; 3],
    copies: (usize, usize),
    strip: Vec<u8>,
    strip_rows: usize,
    strip_pos: usize,
}

fn decode_error(e: impl std::fmt::Debug) -> Error {
    Error::Decode(format!("{e:?}"))
}

/// Reads up to the image data.
fn read_headers<T: BufRead + Seek>(reader: T) -> Result<JpegDecoder<T>> {
    // Size is checked by the caller, against our own limits.
    let options = DecoderOptions::default()
        .set_max_width(65535)
        .set_max_height(65535);
    let mut decoder = JpegDecoder::new_with_options(reader, options);
    decoder.decode_headers().map_err(decode_error)?;
    Ok(decoder)
}

fn exif_orientation<T: BufRead + Seek>(decoder: &JpegDecoder<T>) -> Orientation {
    let exif = decoder.exif();
    exif.map_or(Orientation::default(), |e| Orientation::from_exif(e))
}

/// The stored size and the orientation.
pub(crate) fn read_info(reader: impl BufRead + Seek) -> Result<(usize, usize, Orientation)> {
    let decoder = read_headers(reader)?;
    let (width, height) = decoder
        .dimensions()
        .ok_or_else(|| Error::Decode("missing header".into()))?;
    if width == 0 || height == 0 {
        return Err(Error::Decode("image has a zero dimension".into()));
    }
    Ok((width, height, exif_orientation(&decoder)))
}

impl<T: BufRead + Seek> JpegSource<T> {
    /// Colour images come out as YCbCr when `keep_ycbcr` is set and the file
    /// allows it, otherwise as RGB.
    pub(crate) fn new(mut reader: T, keep_ycbcr: bool, budget: &mut Budget) -> Result<Self> {
        let own = Header::read(&mut reader)?;
        reader.seek(SeekFrom::Start(0))?;
        let mut decoder = read_headers(reader)?;
        let (format, out) = match decoder.input_colorspace() {
            Some(ColorSpace::Luma) => (PixelFormat::Luma, ColorSpace::Luma),
            Some(ColorSpace::YCbCr) if keep_ycbcr => (PixelFormat::YCbCr, ColorSpace::YCbCr),
            _ => (PixelFormat::Rgb, ColorSpace::RGB),
        };
        let options = decoder.options().jpeg_set_out_colorspace(out);
        decoder.set_options(options);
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
        let progressive = !header.sof.is_sequential_dct();
        // Half-samples per pixel: luma 2, chroma less when subsampled.
        let half_samples = match (components, header.sample_ratio) {
            (3, SampleRatios::HV) => 3,
            (3, SampleRatios::H | SampleRatios::V) => 4,
            _ => components * 2,
        };
        // One 16-bit coefficient per sample.
        let coefficients = [
            width.next_multiple_of(16),
            height.next_multiple_of(16),
            half_samples,
        ];
        let copies = if progressive {
            (1, 2)
        } else if is_interleaved(&mut decoder, components) {
            (0, 0)
        } else {
            (2, 2)
        };
        let orientation = exif_orientation(&decoder);
        Ok(Self {
            decoder,
            header: own
                .filter(|h| (h.width, h.height, h.components.len()) == (width, height, components)),
            info,
            orientation,
            coefficients,
            copies,
            strip: Vec::new(),
            strip_rows: 0,
            strip_pos: 0,
        })
    }

    /// Claims what `next_row` needs. Not required before `into_resized`.
    pub(crate) fn into_rows(self, budget: &mut Budget) -> Result<Self> {
        self.claim_coefficients(self.copies.1, budget)?;
        Ok(self)
    }

    fn claim_coefficients(&self, copies: usize, budget: &mut Budget) -> Result<()> {
        let [w, h, half_samples] = self.coefficients;
        budget.claim(&[w, h, half_samples, copies])
    }

    pub(crate) fn orientation(&self) -> Orientation {
        self.orientation
    }

    /// The colour profile. Not checked.
    pub(crate) fn profile(&self) -> Option<Vec<u8>> {
        self.decoder.icc_profile()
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
        // Allocated late: `into_resized` never needs it.
        self.strip.resize(len * STRIP_ROWS, 0);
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

/// Resizes a JPEG straight from its colour planes.
///
/// Most photos store colour at half size. Resizing the planes as stored skips
/// enlarging them first, and halves the samples to filter.
pub(crate) struct PlanarResize<T: ZByteReaderTrait> {
    decoder: PlaneDecoder<T>,
    info: ImageInfo,
    planes: Vec<Plane>,
    /// Colour is made at half size and each sample used for 2x2 pixels.
    half_chroma: bool,
    rows_written: usize,
    out: Vec<u8>,
}

enum PlaneDecoder<T: ZByteReaderTrait> {
    Baseline(Box<baseline::Decoder<T>>),
    Buffered(Box<buffered::Decoder<T>>),
    Zune(Box<JpegDecoder<T>>),
}

struct Plane {
    scaler: Scaler,
    /// Samples per decoded row, including any padding.
    width: usize,
    /// Rows per decoded strip.
    strip_rows: usize,
    /// Decoded rows. Planes can want slightly different parts of the image, so
    /// rows left over from one strip are kept in front of the next.
    rows: Vec<u8>,
    next: usize,
    end: usize,
    out: Vec<u8>,
}

impl Plane {
    /// Moves unused rows to the front and returns the space after them.
    fn make_room(&mut self) -> &mut [u8] {
        self.rows
            .copy_within(self.next * self.width..self.end * self.width, 0);
        self.end -= self.next;
        self.next = 0;
        let start = self.end * self.width;
        let needed = start + self.strip_rows * self.width;
        if self.rows.len() < needed {
            self.rows.resize(needed, 0);
        }
        &mut self.rows[start..needed]
    }
}

impl<T: BufRead + Seek> JpegSource<T> {
    /// Whether `into_resized` can handle this file.
    pub(crate) fn is_planar(&mut self) -> bool {
        let components = self.decoder.raw_output().num_components();
        matches!(
            (self.decoder.input_colorspace(), components),
            (Some(ColorSpace::YCbCr), Some(3)) | (Some(ColorSpace::Luma), Some(1))
        )
    }

    /// Crops and resizes. `windows` are in pixels of the whole image. Colour
    /// images come out as YCbCr.
    ///
    /// With `half_chroma`, colour is computed at half size and repeated. An
    /// encoder that halves it anyway gets the same samples back, for a quarter
    /// of the work.
    ///
    /// With `shrink`, blocks may be decoded at reduced size when the output is
    /// much smaller. See [`block_size`].
    pub(crate) fn into_resized(
        mut self,
        windows: (Window, Window),
        width: usize,
        height: usize,
        half_chroma: bool,
        shrink: bool,
        budget: &mut Budget,
    ) -> Result<PlanarResize<T>> {
        // Samples per MCU, or relative to the other planes.
        let factors: Vec<(usize, usize)> = match &self.header {
            Some(header) => header.components.iter().map(|c| (c.h, c.v)).collect(),
            None => {
                let raw = self.decoder.raw_output();
                let count = raw.num_components().unwrap_or(0);
                let layout = raw
                    .layout()
                    .ok_or_else(|| Error::Decode("missing plane layout".into()))?;
                let factors =
                    |p: &PlaneInfo| (p.horizontal_sampling_factor, p.vertical_sampling_factor);
                layout[..count].iter().map(factors).collect()
            }
        };
        let h_max = factors.iter().map(|f| f.0).max().unwrap_or(1);
        let v_max = factors.iter().map(|f| f.1).max().unwrap_or(1);
        let mcu_columns = self.info.width.div_ceil(8 * h_max);

        if self.header.is_none() {
            self.claim_coefficients(self.copies.0, budget)?;
        }
        let mut planes = Vec::with_capacity(factors.len());
        let mut requests = Vec::with_capacity(factors.len());
        for (i, &(h, v)) in factors.iter().enumerate() {
            let halve = half_chroma && i > 0;
            let (width, height, windows) = if halve {
                // An odd side rounds up, so the last sample reaches past it.
                let half = |n: usize, w: Window| {
                    let m = n.div_ceil(2);
                    let len = w.len * (2 * m) as f64 / n as f64;
                    (m, Window { len, ..w })
                };
                let ((w, columns), (h, lines)) = (half(width, windows.0), half(height, windows.1));
                (w, h, (columns, lines))
            } else {
                (width, height, windows)
            };
            let size = if shrink && self.header.is_some() {
                let ratio = |w: Window, factor: usize, max: usize, out: usize| {
                    w.len * factor as f64 / max as f64 / out as f64
                };
                block_size(
                    ratio(windows.0, h, h_max, width).min(ratio(windows.1, v, v_max, height)),
                )
            } else {
                8
            };
            let columns = scale_window(windows.0, self.info.width, h * size, h_max * 8);
            let lines = scale_window(windows.1, self.info.height, v * size, v_max * 8);
            let stride = match &self.header {
                Some(_) => mcu_columns * h * size,
                None => (self.info.width * h).div_ceil(h_max),
            };
            let strip_rows = v * size;
            // One strip and about as much again in rows left over.
            budget.claim(&[stride, strip_rows, 2])?;
            requests.push(Request {
                size,
                columns: columns.from..columns.to,
                rows: lines.from..lines.to,
            });
            planes.push(Plane {
                scaler: Scaler::new(stride, 1, (columns, lines), width, height, budget)?,
                width: stride,
                strip_rows,
                rows: Vec::new(),
                next: 0,
                end: 0,
                out: vec![0; width],
            });
        }
        let format = match (planes.len(), half_chroma) {
            (1, _) => PixelFormat::Luma,
            (_, false) => PixelFormat::YCbCr,
            (_, true) => PixelFormat::YCbCrRepeated,
        };
        let info = ImageInfo {
            width,
            height,
            format,
        };
        let decoder = match self.header {
            Some(header) if header.buffered => {
                let input = self.decoder.into_inner();
                let decoder = buffered::Decoder::new(input, header, requests, shrink, budget)?;
                PlaneDecoder::Buffered(Box::new(decoder))
            }
            Some(header) => {
                let input = self.decoder.into_inner();
                PlaneDecoder::Baseline(Box::new(baseline::Decoder::new(input, header, requests)?))
            }
            None => PlaneDecoder::Zune(Box::new(self.decoder)),
        };
        Ok(PlanarResize {
            decoder,
            info,
            planes,
            half_chroma,
            rows_written: 0,
            out: vec![0; info.row_len()],
        })
    }
}

/// How large to decode each 8x8 block of a plane that will be made `ratio` times
/// smaller: 8, 4, 2 or 1 samples a side.
///
/// Lanczos gives better results than the block transform, so it is always left
/// a good part of the work. Doing the rest while decoding saves time.
fn block_size(ratio: f64) -> usize {
    const LEFT: f64 = 1.75;
    [8.0, 4.0, 2.0]
        .into_iter()
        .find(|n| ratio >= n * LEFT)
        .map_or(8, |n| 8 / n as usize)
}

/// Converts a window of a `full` pixel wide image to the samples of a plane that
/// stores `num` samples for every `den` pixels.
fn scale_window(window: Window, full: usize, num: usize, den: usize) -> Window {
    let ratio = num as f64 / den as f64;
    // Samples on the edge of a crop also show what was cut off, so leave them
    // out unless there is nothing else.
    let outer = (window.from * num / den, (window.to * num).div_ceil(den));
    let inner = (
        (window.from * num).div_ceil(den),
        if window.to == full {
            outer.1
        } else {
            window.to * num / den
        },
    );
    let (from, to) = if inner.0 < inner.1 { inner } else { outer };
    Window {
        start: window.start * ratio,
        len: window.len * ratio,
        from,
        to,
    }
}

impl<T: BufRead + Seek> PlanarResize<T> {
    fn read_strip(&mut self) -> Result<()> {
        let strides: Vec<usize> = self.planes.iter().map(|p| p.width).collect();
        let mut targets: Vec<&mut [u8]> = self.planes.iter_mut().map(Plane::make_room).collect();
        match &mut self.decoder {
            PlaneDecoder::Baseline(decoder) => {
                decoder.next_row(&mut targets)?;
                self.planes.iter_mut().for_each(|p| p.end += p.strip_rows);
                Ok(())
            }
            PlaneDecoder::Buffered(decoder) => {
                decoder.next_row(&mut targets)?;
                self.planes.iter_mut().for_each(|p| p.end += p.strip_rows);
                Ok(())
            }
            PlaneDecoder::Zune(decoder) => {
                let status = decoder
                    .raw_output()
                    .decode_next_imcu_row(&mut targets, &strides);
                match status.map_err(decode_error)? {
                    RawImcuRowStatus::RowReady { rows_written } => {
                        for (plane, rows) in self.planes.iter_mut().zip(rows_written) {
                            plane.end += rows;
                        }
                        Ok(())
                    }
                    _ => Err(Error::Decode("unexpected end of image data".into())),
                }
            }
        }
    }
}

impl<T: BufRead + Seek> RowSource for PlanarResize<T> {
    fn info(&self) -> ImageInfo {
        self.info
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        // Half-size colour rows are used twice.
        let repeat = self.half_chroma && self.rows_written % 2 == 1;
        let fresh = if repeat { 1 } else { self.planes.len() };
        for i in 0..fresh {
            while self.planes[i].scaler.needs_row() {
                if self.planes[i].next == self.planes[i].end {
                    self.read_strip()?;
                    continue;
                }
                let plane = &mut self.planes[i];
                plane
                    .scaler
                    .push(&plane.rows[plane.next * plane.width..][..plane.width]);
                plane.next += 1;
            }
            let plane = &mut self.planes[i];
            plane.scaler.pull(&mut plane.out);
        }
        self.rows_written += 1;
        match &self.planes[..] {
            [y, cb, cr] if self.half_chroma => {
                let samples = y.out.chunks(2).zip(&cb.out).zip(&cr.out);
                for (p, ((y, cb), cr)) in self.out.chunks_mut(6).zip(samples) {
                    for (p, y) in p.chunks_exact_mut(3).zip(y) {
                        p.copy_from_slice(&[*y, *cb, *cr]);
                    }
                }
            }
            [y, cb, cr] => {
                let samples = y.out.iter().zip(&cb.out).zip(&cr.out);
                for (p, ((y, cb), cr)) in self.out.chunks_exact_mut(3).zip(samples) {
                    p.copy_from_slice(&[*y, *cb, *cr]);
                }
            }
            planes => self.out.copy_from_slice(&planes[0].out),
        }
        Ok(&self.out)
    }
}

/// Converts full-range JPEG YCbCr to RGB.
pub(crate) struct ToRgb<S> {
    source: S,
    row: Vec<u8>,
}

impl<S: RowSource> ToRgb<S> {
    pub(crate) fn new(source: S) -> Self {
        Self {
            source,
            row: Vec::new(),
        }
    }
}

impl<S: RowSource> RowSource for ToRgb<S> {
    fn info(&self) -> ImageInfo {
        ImageInfo {
            format: PixelFormat::Rgb,
            ..self.source.info()
        }
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        self.row.clear();
        self.row.extend_from_slice(self.source.next_row()?);
        for p in self.row.chunks_exact_mut(3) {
            // The JFIF formulas, scaled by 2^16.
            let (y, cb, cr) = (
                (i32::from(p[0]) << 16) + (1 << 15),
                i32::from(p[1]) - 128,
                i32::from(p[2]) - 128,
            );
            let rgb = [y + 91881 * cr, y - 22554 * cb - 46802 * cr, y + 116130 * cb];
            for (out, v) in p.iter_mut().zip(rgb) {
                *out = (v >> 16).clamp(0, 255) as u8;
            }
        }
        Ok(&self.row)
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
            PixelFormat::YCbCr | PixelFormat::YCbCrRepeated => {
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

/// Whether JPEG output of this quality stores colour at half size.
pub(crate) fn halves_chroma(quality: u8) -> bool {
    quality < 90
}

/// `source` must not have alpha.
pub(crate) fn encode<S: RowSource, W: Write>(
    source: S,
    quality: u8,
    profile: Option<Vec<u8>>,
    writer: W,
) -> Result<()> {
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
    if let Some(profile) = profile {
        encoder
            .add_icc_profile(&profile)
            .map_err(|e| Error::Encode(e.to_string()))?;
    }
    encoder.set_sampling_factor(if halves_chroma(quality) {
        SamplingFactor::F_2_2
    } else {
        SamplingFactor::F_1_1
    });
    // Keeping every other colour sample causes aliasing, unless they come in
    // equal pairs. Then it is the same as averaging, only faster.
    encoder.set_chroma_subsampling_method(match info.format {
        PixelFormat::YCbCrRepeated => ChromaSubsamplingMethod::Nearest,
        _ => ChromaSubsamplingMethod::Average,
    });
    let result = encoder.encode_image(&buffer);
    if let Some(e) = buffer.state.into_inner().error {
        return Err(e);
    }
    result.map_err(|e| match e {
        EncodingError::IoError(e) => Error::Io(e),
        e => Error::Encode(e.to_string()),
    })
}
