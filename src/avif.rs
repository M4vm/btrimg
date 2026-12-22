//! Reading and writing AVIF.
//!
//! The AV1 data inside is left to `heifer-av1-dec` and `heifer-av1-enc`. Neither
//! can work in rows, so a whole picture is in memory at a time, or one row of
//! tiles.

mod container;

use std::io::{BufRead, Seek, Write};
use std::panic::{self, AssertUnwindSafe};

use heifer_av1_dec::{CodedFrame, Decoder, NativePicture, SamplePlanes};
use heifer_av1_enc::encoder::{
    encode_image, ChromaFormat, EncodedImage, EncoderConfig, Planes, SpeedPreset,
};

use crate::jpeg_out::halves_chroma;
use crate::limits::Budget;
use crate::metadata::Metadata;
use crate::orient::Orientation;
use crate::profile::{from_numbers, Numbers};
use crate::row::{ImageInfo, PixelFormat, RowSource};
use crate::{Error, Result};
pub(crate) use container::is_avif;
pub(crate) use container::File;
use container::{damaged, unsupported, Colour, Picture, Stream, Tile};

/// A still picture has one frame, or one for each layer of quality.
const MAX_FRAMES: usize = 4;

fn decode_error(e: heifer_av1_dec::Error) -> Error {
    Error::Decode(e.to_string())
}

/// The samples of a row of tiles.
struct Band {
    /// Of brightness, then of colour.
    widths: [usize; 2],
    heights: [usize; 2],
    planes: SamplePlanes,
}

/// Copies a tile to its place in a wider picture.
fn paste<T: Copy + Default>(from: &[Vec<T>], to: &mut Vec<Vec<T>>, sizes: [Copying; 2]) {
    to.resize_with(from.len(), Vec::new);
    for (i, (from, to)) in from.iter().zip(to).enumerate() {
        let size = &sizes[i.min(1)];
        to.resize(size.all * size.height, T::default());
        let rows = from.chunks_exact(size.width);
        for (from, to) in rows.zip(to.chunks_exact_mut(size.all)) {
            to[size.left..][..size.width].copy_from_slice(from);
        }
    }
}

/// The size of a tile, how far from the left it goes, and the width of all.
struct Copying {
    width: usize,
    height: usize,
    left: usize,
    all: usize,
}

/// How samples are stored.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Layout {
    depth: u8,
    gray: bool,
    /// Colour has half the width, and half the height.
    half: (bool, bool),
}

impl Layout {
    fn of(frame: &CodedFrame) -> Self {
        let color = &frame.sequence.color;
        Self {
            depth: color.bit_depth,
            gray: color.monochrome,
            half: (color.subsampling_x, color.subsampling_y),
        }
    }

    /// What the samples of a picture take.
    fn bytes(self, size: (usize, usize)) -> usize {
        let (w, h) = self.halved(size);
        let colour = if self.gray { 0 } else { w.saturating_mul(h) };
        let samples = size.0.saturating_mul(size.1);
        let samples = samples.saturating_add(colour.saturating_mul(2));
        samples.saturating_mul(1 + usize::from(self.depth > 8))
    }

    /// The width and height for colour.
    fn halved(self, (width, height): (usize, usize)) -> (usize, usize) {
        let halve = |n: usize, half: bool| if half { n.div_ceil(2) } else { n };
        (halve(width, self.half.0), halve(height, self.half.1))
    }
}

/// The most that decoding these frames needs, with the finished picture.
fn decoder_memory(frames: &[CodedFrame], (width, height): (usize, usize)) -> usize {
    // Tiny pictures are still decoded in blocks.
    let [width, height] = [width, height].map(|n| n.saturating_add(127) & !127);
    let pixels = width.saturating_mul(height);
    let each = frames.iter().map(|frame| {
        // Its own buffers and the result, and the copies that some filters make.
        let mut copies = 2;
        if frame.header.superres_denom != 8 {
            copies += 2;
        }
        // The notes on each block are about a byte per pixel. There are more if other
        // frames are used.
        let notes = if frames.len() > 1 { 5 } else { 1 };
        let samples = Layout::of(frame).bytes((width, height));
        samples
            .saturating_mul(copies)
            .saturating_add(pixels.saturating_mul(notes))
    });
    each.fold(0, usize::saturating_add)
}

/// The brightness and colour, or the alpha, one row of tiles at a time.
struct Layer {
    picture: Picture,
    layout: Layout,
    /// What the AV1 data says about its colours.
    colour: Colour,
    /// What was claimed for decoding a tile.
    memory: usize,
    band: Option<(usize, Band)>,
}

/// Finds the frames in a tile, and checks that they are what was promised.
fn frames<'a>(picture: &Picture, tile: &Tile, data: &'a [u8]) -> Result<Vec<CodedFrame<'a>>> {
    let mut frames = heifer_av1_dec::frames(data, &tile.config).map_err(decode_error)?;
    if let Some(layer) = tile.layer {
        // Later ones build on it, not the other way round.
        let wanted = |f: &CodedFrame| u16::from(f.spatial_id) == layer;
        let last = frames.iter().rposition(wanted);
        frames.truncate(last.map_or(0, |i| i + 1));
    }
    if frames.len() > MAX_FRAMES {
        return Err(unsupported("so many layers"));
    }
    let (width, height) = picture.tile;
    let last = frames.last().ok_or_else(|| damaged("no picture"))?;
    let size = |f: &CodedFrame| {
        (
            f.header.upscaled_width as usize,
            f.header.frame_height as usize,
        )
    };
    if size(last) != picture.tile
        || last.sequence.color.monochrome != picture.gray
        || frames.iter().any(|f| {
            let (w, h) = size(f);
            w > width || h > height || Layout::of(f) != Layout::of(last)
        })
    {
        return Err(damaged("the headers do not agree"));
    }
    Ok(frames)
}

impl Layer {
    fn new(
        file: &File,
        picture: Picture,
        input: &mut (impl BufRead + Seek),
        budget: &mut Budget,
    ) -> Result<Self> {
        let data = file.read_tile(&picture.tiles[0], input)?;
        let frames = frames(&picture, &picture.tiles[0], &data)?;
        let last = frames.last().expect("it was checked for frames");
        let layout = Layout::of(last);
        let color = &last.sequence.color;
        let colour = Colour {
            primaries: color.color_primaries.into(),
            transfer: color.transfer_characteristics.into(),
            matrix: color.matrix_coefficients.into(),
            full_range: color.full_range,
        };

        let memory = decoder_memory(&frames, picture.tile);
        budget.claim(&[memory])?;
        if picture.columns > 1 {
            let all = picture.tile.0.saturating_mul(picture.columns);
            budget.claim(&[layout.bytes((all, picture.tile.1))])?;
        }
        Ok(Self {
            picture,
            layout,
            colour,
            memory,
            band: None,
        })
    }

    fn decode(&self, file: &File, tile: &Tile, input: &mut (impl BufRead + Seek)) -> Result<Band> {
        let data = file.read_tile(tile, input)?;
        let frames = frames(&self.picture, tile, &data)?;
        let memory = decoder_memory(&frames, self.picture.tile);
        if frames.iter().any(|f| Layout::of(f) != self.layout) || memory > self.memory {
            return Err(damaged("the tiles differ"));
        }
        let (width, height) = self.picture.tile;
        let decode = || -> Result<Option<NativePicture>> {
            let mut decoder = Decoder::new().with_max_pixels(width as u64 * height as u64);
            let mut shown = None;
            for frame in &frames {
                shown = decoder
                    .decode_native(frame)
                    .map_err(decode_error)?
                    .or(shown);
            }
            Ok(shown)
        };
        // The decoder is young. It has no unsafe code, so the worst that a bug can
        // do is this. Fuzzing should still find them.
        let shown = if cfg!(fuzzing) {
            decode()?
        } else {
            panic::catch_unwind(AssertUnwindSafe(decode))
                .map_err(|_| Error::Decode("the AV1 decoder failed".into()))??
        };
        let shown = shown.ok_or_else(|| damaged("no picture"))?;
        let halved = self.layout.halved((width, height));
        let sizes = [width * height, halved.0 * halved.1];
        let fits = |lens: Vec<usize>| {
            lens.len() == if self.layout.gray { 1 } else { 3 }
                && lens.iter().enumerate().all(|(i, &n)| n == sizes[i.min(1)])
        };
        let good = match &shown.planes {
            SamplePlanes::U8(p) => fits(p.iter().map(Vec::len).collect()),
            SamplePlanes::U16(p) => fits(p.iter().map(Vec::len).collect()),
        };
        if !good {
            return Err(damaged("the headers do not agree"));
        }
        Ok(Band {
            widths: [width, halved.0],
            heights: [height, halved.1],
            planes: shown.planes,
        })
    }

    /// The tiles that row `y` is in, and its place there.
    fn band(
        &mut self,
        y: usize,
        file: &File,
        input: &mut (impl BufRead + Seek),
    ) -> Result<(&Band, usize)> {
        let (index, y) = (y / self.picture.tile.1, y % self.picture.tile.1);
        if self.band.as_ref().is_none_or(|(i, _)| *i != index) {
            self.band = None;
            let columns = self.picture.columns;
            let tiles = &self.picture.tiles[index * columns..][..columns];
            let mut all: Option<Band> = None;
            for (i, tile) in tiles.iter().enumerate() {
                let mut band = self.decode(file, tile, input)?;
                if columns == 1 {
                    all = Some(band);
                    break;
                }
                let sizes = [0, 1].map(|p| Copying {
                    width: band.widths[p],
                    height: band.heights[p],
                    left: band.widths[p] * i,
                    all: band.widths[p] * columns,
                });
                let widths = [sizes[0].all, sizes[1].all];
                let all = all.get_or_insert_with(|| Band {
                    widths,
                    heights: band.heights,
                    planes: match band.planes {
                        SamplePlanes::U8(_) => SamplePlanes::U8(Vec::new()),
                        SamplePlanes::U16(_) => SamplePlanes::U16(Vec::new()),
                    },
                });
                match (&mut band.planes, &mut all.planes) {
                    (SamplePlanes::U8(from), SamplePlanes::U8(to)) => paste(from, to, sizes),
                    (SamplePlanes::U16(from), SamplePlanes::U16(to)) => paste(from, to, sizes),
                    _ => return Err(damaged("the tiles differ")),
                }
            }
            self.band = all.map(|b| (index, b));
        }
        let (_, band) = self.band.as_ref().expect("a row of tiles was decoded");
        Ok((band, y))
    }
}

/// How to get from samples to red, green and blue.
#[derive(Clone, Copy)]
enum Matrix {
    /// They are green, blue and red already.
    None,
    /// With these parts of red and blue in the brightness.
    YCbCr(f32, f32),
    YCgCo,
}

impl Matrix {
    fn new(colour: Colour) -> Result<Self> {
        Ok(match colour.matrix {
            0 => Matrix::None,
            1 => Matrix::YCbCr(0.2126, 0.0722),
            // Not stated is mostly this one.
            2 | 5 | 6 => Matrix::YCbCr(0.299, 0.114),
            4 => Matrix::YCbCr(0.30, 0.11),
            7 => Matrix::YCbCr(0.212, 0.087),
            8 => Matrix::YCgCo,
            9 => Matrix::YCbCr(0.2627, 0.0593),
            // It follows from the primaries.
            12 => match colour.primaries {
                1 | 2 => Matrix::YCbCr(0.2126, 0.0722),
                5 => Matrix::YCbCr(0.2220, 0.0713),
                6 | 7 => Matrix::YCbCr(0.2124, 0.0866),
                9 => Matrix::YCbCr(0.2627, 0.0593),
                12 => Matrix::YCbCr(0.2290, 0.0793),
                _ => return Err(unsupported("these colours")),
            },
            _ => return Err(unsupported("these colours")),
        })
    }
}

/// Turns samples into numbers from 0 to 1, or from -0.5 to 0.5 for colour.
#[derive(Clone, Copy)]
struct Range {
    light: (f32, f32),
    colour: (f32, f32),
}

impl Range {
    fn new(depth: u8, full: bool) -> Self {
        let one = f32::from(1u16 << (depth - 8));
        let max = one * 256.0 - 1.0;
        if full {
            Self {
                light: (0.0, 1.0 / max),
                colour: (128.0 * one, 1.0 / max),
            }
        } else {
            Self {
                light: (16.0 * one, 1.0 / (219.0 * one)),
                colour: (128.0 * one, 1.0 / (224.0 * one)),
            }
        }
    }
}

fn read_row<T: Copy + Into<f32>>(row: &[T], (zero, scale): (f32, f32), out: &mut [f32]) {
    for (out, &v) in out.iter_mut().zip(row) {
        *out = (v.into() - zero) * scale;
    }
}

/// Reads a row of colour, and enlarges it if it is stored at half size.
fn read_colour<T: Copy + Into<f32>>(
    plane: &[T],
    (width, height): (usize, usize),
    y: usize,
    half: (bool, bool),
    (zero, scale): (f32, f32),
    half_row: &mut Vec<f32>,
    out: &mut [f32],
) {
    let row = |y: usize| &plane[y * width..][..width];
    if !half.0 && !half.1 {
        return read_row(row(y), (zero, scale), out);
    }
    // Every pixel is 3/4 its nearest sample and 1/4 the next, both ways.
    let near = if half.1 { y / 2 } else { y };
    let far = match (half.1, y % 2) {
        (false, _) => near,
        (true, 0) => near.saturating_sub(1),
        (true, _) => (near + 1).min(height - 1),
    };
    half_row.clear();
    half_row.extend(row(near).iter().zip(row(far)).map(|(&a, &b)| {
        let (a, b): (f32, f32) = (a.into(), b.into());
        ((a * 3.0 + b) * 0.25 - zero) * scale
    }));
    let len = out.len();
    out[0] = half_row[0];
    for (out, pair) in out[1..].chunks_exact_mut(2).zip(half_row.windows(2)) {
        out[0] = pair[0] * 0.75 + pair[1] * 0.25;
        out[1] = pair[0] * 0.25 + pair[1] * 0.75;
    }
    if len.is_multiple_of(2) {
        // The tiles can go on after the picture.
        let i = len / 2 - 1;
        out[len - 1] = half_row[i] * 0.75 + half_row[(i + 1).min(width - 1)] * 0.25;
    }
}

fn to_byte(v: f32) -> u8 {
    // Out of range values end up at the limits.
    (v * 255.0 + 0.5) as u8
}

/// Decodes an AVIF file.
pub(crate) struct AvifSource<R> {
    input: R,
    file: File,
    info: ImageInfo,
    colour: Layer,
    alpha: Option<Layer>,
    matrix: Matrix,
    meaning: Colour,
    range: Range,
    /// The samples as numbers.
    samples: [Vec<f32>; 3],
    half_row: Vec<f32>,
    row: Vec<u8>,
    y: usize,
}

impl File {
    /// What the picture is like once decoded.
    pub(crate) fn info(&self) -> ImageInfo {
        ImageInfo {
            width: self.rect.width,
            height: self.rect.height,
            format: match (self.colour.gray, self.alpha.is_some()) {
                (true, false) => PixelFormat::Luma,
                (true, true) => PixelFormat::LumaA,
                (false, false) => PixelFormat::Rgb,
                (false, true) => PixelFormat::Rgba,
            },
        }
    }

    pub(crate) fn orientation(&self) -> Orientation {
        self.orientation
    }
}

impl<R: BufRead + Seek> AvifSource<R> {
    pub(crate) fn new(mut input: R, want_metadata: bool, budget: &mut Budget) -> Result<Self> {
        let mut file = File::read(&mut input, want_metadata)?;
        let info = file.info();
        for picture in [Some(&file.colour), file.alpha.as_ref()]
            .into_iter()
            .flatten()
        {
            budget.check_size(picture.width, picture.height)?;
            // The tiles may stick out.
            budget.check_size(picture.tile.0, picture.tile.1)?;
        }
        container::claim(&file, budget)?;
        let width = file.colour.width;
        // Numbers for three samples and half a row, and the result.
        budget.claim(&[width, 18])?;

        let none = |p: &mut Picture| Picture {
            tiles: Vec::new(),
            ..*p
        };
        let picture = none(&mut file.colour);
        let picture = std::mem::replace(&mut file.colour, picture);
        let colour = Layer::new(&file, picture, &mut input, budget)?;
        let alpha = file.alpha.take();
        let alpha = alpha
            .map(|picture| Layer::new(&file, picture, &mut input, budget))
            .transpose()?;
        if alpha.as_ref().is_some_and(|a| !a.layout.gray) {
            return Err(damaged("the transparency has colours"));
        }
        // What the file says goes before what its AV1 data says.
        let meaning = file.stated.unwrap_or(colour.colour);
        let matrix = Matrix::new(meaning)?;
        if matches!(matrix, Matrix::None)
            && colour.layout.half != (false, false)
            && !info.format.is_gray()
        {
            return Err(damaged("red and blue at half size"));
        }
        let range = Range::new(colour.layout.depth, meaning.full_range);
        Ok(Self {
            input,
            samples: [(); 3].map(|()| vec![0.0; width]),
            half_row: Vec::new(),
            row: vec![0; info.row_len()],
            y: 0,
            file,
            info,
            colour,
            alpha,
            matrix,
            meaning,
            range,
        })
    }

    pub(crate) fn orientation(&self) -> Orientation {
        self.file.orientation
    }

    /// Not checked. Colours that are only described by numbers get a profile made
    /// for them, unless they are sRGB.
    pub(crate) fn take_metadata(&mut self) -> Metadata {
        let mut metadata = std::mem::take(&mut self.file.metadata);
        if metadata.profile.is_none() {
            let Colour {
                primaries,
                transfer,
                ..
            } = self.meaning;
            let gray = self.info.format.is_gray();
            // The first number that is not known means sRGB.
            if let (true, Numbers::Profile(profile)) =
                (primaries != 2, from_numbers(primaries, transfer, gray))
            {
                metadata.profile = Some(profile);
            }
        }
        metadata.orientation = self.file.orientation;
        metadata
    }
}

impl<R: BufRead + Seek> RowSource for AvifSource<R> {
    fn info(&self) -> ImageInfo {
        self.info
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        let rect = self.file.rect;
        let y = self.y + rect.y;
        self.y += 1;
        let half = self.colour.layout.half;
        let (band, row) = self.colour.band(y, &self.file, &mut self.input)?;
        let colour_row = if half.1 { row / 2 } else { row };
        debug_assert!(colour_row < band.heights[1]);
        let range = self.range;
        let half_row = &mut self.half_row;
        let mut read = |i: usize, range, out: &mut [f32]| {
            let (width, height) = (band.widths[i.min(1)], band.heights[i.min(1)]);
            let half = if i == 0 { (false, false) } else { half };
            let size = (width, height);
            match &band.planes {
                SamplePlanes::U8(p) => read_colour(&p[i], size, row, half, range, half_row, out),
                SamplePlanes::U16(p) => read_colour(&p[i], size, row, half, range, half_row, out),
            }
        };
        let [a, b, c] = &mut self.samples;
        read(0, range.light, a);
        let channels = self.info.format.channels();
        let shown = rect.x..rect.x + rect.width;
        let pixels = self.row.chunks_exact_mut(channels);
        if self.info.format.is_gray() {
            for (out, &v) in pixels.zip(&a[shown.clone()]) {
                out[0] = to_byte(v);
            }
        } else {
            let of_colour = match self.matrix {
                Matrix::None => range.light,
                _ => range.colour,
            };
            read(1, of_colour, b);
            read(2, of_colour, c);
            let samples = a[shown.clone()]
                .iter()
                .zip(&b[shown.clone()])
                .zip(&c[shown.clone()]);
            let samples = samples.map(|((&a, &b), &c)| (a, b, c));
            match self.matrix {
                Matrix::None => {
                    for (out, (g, b, r)) in pixels.zip(samples) {
                        out[..3].copy_from_slice(&[r, g, b].map(to_byte));
                    }
                }
                Matrix::YCbCr(red, blue) => {
                    let green = 1.0 - red - blue;
                    let (to_r, to_b) = (2.0 * (1.0 - red), 2.0 * (1.0 - blue));
                    let (g_r, g_b) = (to_r * red / green, to_b * blue / green);
                    for (out, (y, cb, cr)) in pixels.zip(samples) {
                        let rgb = [y + to_r * cr, y - g_b * cb - g_r * cr, y + to_b * cb];
                        out[..3].copy_from_slice(&rgb.map(to_byte));
                    }
                }
                Matrix::YCgCo => {
                    for (out, (y, cg, co)) in pixels.zip(samples) {
                        let rest = y - cg;
                        out[..3].copy_from_slice(&[rest + co, y + cg, rest - co].map(to_byte));
                    }
                }
            }
        }
        if let Some(alpha) = &mut self.alpha {
            let range = Range::new(alpha.layout.depth, alpha.colour.full_range).light;
            let (band, row) = alpha.band(y, &self.file, &mut self.input)?;
            let width = band.widths[0];
            match &band.planes {
                SamplePlanes::U8(p) => read_row(&p[0][row * width..], range, a),
                SamplePlanes::U16(p) => read_row(&p[0][row * width..], range, a),
            }
            for (out, &v) in self.row.chunks_exact_mut(channels).zip(&a[shown]) {
                out[channels - 1] = to_byte(v);
            }
            if self.file.premultiplied {
                crate::alpha::unpremultiply(&mut self.row, self.info.format);
            }
        }
        Ok(&self.row)
    }
}

/// How hard to try for a small AVIF. See [`Pipeline::avif_speed`](crate::Pipeline::avif_speed).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Speed {
    /// About three times as fast, for files that are some 6% larger.
    Fast,
    /// In between.
    #[default]
    Medium,
    /// Slightly slower, for files that are some 2% smaller.
    Slow,
}

/// Bytes per pixel that encoding needs.
pub(crate) fn encoder_memory(format: PixelFormat, quality: u8) -> usize {
    let colour = match format {
        PixelFormat::Luma | PixelFormat::LumaA => 1,
        _ if halves_chroma(quality) => 2,
        _ => 3,
    };
    // Measured on noise. Photos need about two thirds of it.
    [20, 22, 46][colour - 1] + if format.has_alpha() { 2 } else { 0 }
}

/// The parts of a picture as the encoder wants them.
#[derive(Default)]
struct Samples {
    light: Vec<u16>,
    colour: [Vec<u16>; 2],
    alpha: Vec<u16>,
}

/// Adds up to two rows of three-channel pixels, halving the colours both ways.
fn add_halved(rows: [&[u8]; 2], channels: usize, ycbcr: bool, out: &mut [Vec<u16>; 2]) {
    let [top, bottom] = rows.map(|r| r.chunks(channels * 2));
    let [cb, cr] = out;
    for (t, b) in top.zip(bottom) {
        // The last column may be alone.
        let next = t.len() - channels;
        let sum = |c: usize| {
            i32::from(t[c]) + i32::from(t[c + next]) + i32::from(b[c]) + i32::from(b[c + next])
        };
        let [x, y, z] = [sum(0), sum(1), sum(2)];
        let pair = if ycbcr {
            [(y + 2) >> 2, (z + 2) >> 2]
        } else {
            let round = (128 << 18) + (1 << 17) - 1;
            [
                (-11059 * x - 21709 * y + 32768 * z + round) >> 18,
                (32768 * x - 27439 * y - 5329 * z + round) >> 18,
            ]
        };
        cb.push(pair[0] as u16);
        cr.push(pair[1] as u16);
    }
}

fn collect(source: &mut impl RowSource, halved: bool) -> Result<Samples> {
    let info = source.info();
    let (channels, pixels) = (info.format.channels(), info.width * info.height);
    let ycbcr = matches!(info.format, PixelFormat::YCbCr | PixelFormat::YCbCrRepeated);
    let gray = info.format.is_gray();
    let mut samples = Samples::default();
    samples.light.reserve_exact(pixels);
    if info.format.has_alpha() {
        samples.alpha.reserve_exact(pixels);
    }
    if !gray {
        let len = if halved {
            info.width.div_ceil(2) * info.height.div_ceil(2)
        } else {
            pixels
        };
        samples.colour.iter_mut().for_each(|c| c.reserve_exact(len));
    }
    let mut above = Vec::new();
    for y in 0..info.height {
        let row = source.next_row()?;
        let pixels = row.chunks_exact(channels);
        if gray || ycbcr {
            samples
                .light
                .extend(pixels.clone().map(|p| u16::from(p[0])));
        } else {
            let light = |p: &[u8]| crate::jpeg_out::rgb_to_ycbcr([p[0], p[1], p[2]])[0];
            samples
                .light
                .extend(pixels.clone().map(|p| u16::from(light(p))));
        }
        if info.format.has_alpha() {
            samples
                .alpha
                .extend(pixels.clone().map(|p| u16::from(p[channels - 1])));
        }
        if gray {
            continue;
        }
        if !halved {
            for p in pixels {
                let p = [p[0], p[1], p[2]];
                let [_, b, r] = if ycbcr {
                    p
                } else {
                    crate::jpeg_out::rgb_to_ycbcr(p)
                };
                samples.colour[0].push(b.into());
                samples.colour[1].push(r.into());
            }
        } else if y % 2 == 1 {
            add_halved([&above, row], channels, ycbcr, &mut samples.colour);
        } else if y + 1 == info.height {
            add_halved([row, row], channels, ycbcr, &mut samples.colour);
        } else {
            above.clear();
            above.extend_from_slice(row);
        }
    }
    Ok(samples)
}

fn stream(image: EncodedImage) -> Stream {
    let bit = |b: bool, n: u8| u8::from(b) << n;
    let kind = bit(image.monochrome, 4) | bit(image.subsampling_x, 3) | bit(image.subsampling_y, 2);
    let mut config = vec![0x81, image.profile << 5 | image.level_idx, kind, 0];
    config.extend(image.sequence_header);
    Stream {
        config,
        data: image.data,
        channels: if image.monochrome { 1 } else { 3 },
    }
}

fn encode_planes(
    (width, height): (usize, usize),
    y: &[u16],
    chroma: Option<(&[u16], &[u16])>,
    config: EncoderConfig,
) -> Result<Stream> {
    let planes = Planes {
        y,
        chroma,
        bit_depth: 8,
    };
    encode_image(width as u32, height as u32, planes, &config)
        .map(stream)
        .map_err(|e| Error::Encode(e.to_string()))
}

/// Writes an AVIF with 8 bits per channel. `source` must not be CMYK.
///
/// The quality from 1 to 100 means about the same as in other programs that write
/// AVIF, where 50 to 60 looks like a JPEG of 80.
pub(crate) fn encode<S: RowSource, W: Write>(
    mut source: S,
    quality: u8,
    speed: Speed,
    metadata: Metadata,
    writer: W,
) -> Result<()> {
    let info = source.info();
    let size = (info.width, info.height);
    if size.0.max(size.1) > 65535 {
        return Err(Error::InvalidArgument(format!(
            "{}x{} px is too large for AVIF, which allows 65535 per side",
            size.0, size.1
        )));
    }
    let gray = info.format.is_gray();
    let halved = halves_chroma(quality);
    let mut samples = collect(&mut source, halved)?;
    drop(source);

    // A profile takes the place of the numbers.
    let named = if metadata.profile.is_some() { 2 } else { 1 };
    let meaning = Colour {
        primaries: named,
        transfer: if metadata.profile.is_some() { 2 } else { 13 },
        matrix: 6,
        full_range: true,
    };
    // Zero would be lossless.
    let step = |quality: u8| (u32::from(100 - quality.min(100)) * 252 / 100).max(1) as u8;
    let config = EncoderConfig::default()
        .with_full_range(true)
        .with_speed(match speed {
            Speed::Fast => SpeedPreset::Fast,
            Speed::Medium => SpeedPreset::Medium,
            Speed::Slow => SpeedPreset::Thorough,
        })
        .with_threads(1);
    let [cb, cr] = std::mem::take(&mut samples.colour);
    let format = match (gray, halved) {
        (true, _) => ChromaFormat::Monochrome,
        (false, true) => ChromaFormat::Yuv420,
        (false, false) => ChromaFormat::Yuv444,
    };
    let colour = encode_planes(
        size,
        &samples.light,
        (!gray).then_some((&cb[..], &cr[..])),
        config
            .with_base_q_idx(step(quality))
            .with_colour((named as u8, meaning.transfer as u8, meaning.matrix as u8))
            .with_chroma_format(format),
    )?;
    samples.light = Vec::new();
    drop((cb, cr));
    let see_through = samples.alpha.iter().any(|&a| a != 255);
    let alpha = if see_through {
        // Errors in it are easier to see, and it takes little room.
        let config = config.with_base_q_idx(step(quality) / 2);
        let config = config.with_chroma_format(ChromaFormat::Monochrome);
        Some(encode_planes(size, &samples.alpha, None, config)?)
    } else {
        None
    };
    container::write(writer, size, &colour, alpha.as_ref(), meaning, &metadata)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::limits::Limits;
    use crate::row::Pixels;

    fn budget(max_pixels: u64, max_memory: u64) -> Budget {
        Budget::new(Limits {
            max_pixels,
            max_memory,
        })
    }

    fn open(data: &[u8]) -> Result<AvifSource<Cursor<&[u8]>>> {
        AvifSource::new(Cursor::new(data), true, &mut budget(1 << 24, 1 << 28))
    }

    fn decode(data: &[u8]) -> Result<(ImageInfo, Vec<u8>)> {
        let mut source = open(data)?;
        let info = source.info();
        let mut out = Vec::new();
        for _ in 0..info.height {
            out.extend_from_slice(source.next_row()?);
        }
        Ok((info, out))
    }

    /// Smooth, with an edge, and a different picture in each channel.
    fn picture(width: usize, height: usize, format: PixelFormat) -> Pixels {
        let channels = format.channels();
        let mut data = Vec::new();
        for y in 0..height {
            for x in 0..width {
                for c in 0..channels {
                    let v = 128.0 + 90.0 * ((x * (c + 1) + y * 2) as f32 / 40.0).sin();
                    data.push(if x > width / 2 && c == 0 { 30 } else { v as u8 });
                }
            }
        }
        let info = ImageInfo {
            width,
            height,
            format,
        };
        Pixels { info, data, y: 0 }
    }

    fn write(source: Pixels, quality: u8, speed: Speed, profile: Option<Vec<u8>>) -> Vec<u8> {
        let mut out = Vec::new();
        let metadata = Metadata {
            profile,
            ..Default::default()
        };
        encode(source, quality, speed, metadata, &mut out).unwrap();
        assert!(is_avif(&out));
        out
    }

    fn mean_difference(a: &[u8], b: &[u8]) -> f64 {
        assert_eq!(a.len(), b.len());
        let sum: u64 = a
            .iter()
            .zip(b)
            .map(|(a, b)| u64::from(a.abs_diff(*b)))
            .sum();
        sum as f64 / a.len() as f64
    }

    #[test]
    fn what_is_written_can_be_read() {
        use PixelFormat::{Luma, LumaA, Rgb, Rgba};
        for format in [Luma, LumaA, Rgb, Rgba] {
            for (w, h) in [(1, 1), (2, 3), (7, 1), (64, 65), (131, 66)] {
                for speed in [Speed::Fast, Speed::Medium, Speed::Slow] {
                    let source = picture(w, h, format);
                    let expected = source.data.clone();
                    let (info, out) = decode(&write(source, 95, speed, None)).unwrap();
                    let same = (info.width, info.height, info.format) == (w, h, format);
                    assert!(same, "{info:?}");
                    let off = mean_difference(&out, &expected);
                    assert!(off < 2.5, "{format:?} {w}x{h} {speed:?}: {off}");
                }
            }
        }
    }

    #[test]
    fn files_of_libavif_are_read_right() {
        // Together with a file, its orientation and how far off it may be.
        macro_rules! check {
            ($($name:literal $turn:literal $most:literal;)*) => {
                [$(($name, &include_bytes!(concat!("../tests/data/avif/", $name, ".avif"))[..], $turn, $most)),*]
            };
        }
        let files = check! {
            "rgb-420" 1 2.0; "rgb-422" 1 2.0; "rgb-444" 1 2.0; "limited" 1 2.0; "gray" 1 2.0;
            "rgba" 1 2.0; "premultiplied" 1 3.0; "turned-6" 6 2.0; "turned-7" 7 2.0; "grid" 1 2.0;
        };
        for (name, file, turn, most) in files {
            assert_eq!(
                open(file).unwrap().orientation().exif_value(),
                turn,
                "{name}"
            );
            let (info, out) = decode(file).unwrap();
            assert_eq!((info.width, info.height), (100, 90), "{name}");
            let channels = info.format.channels();
            let mut expected = Vec::new();
            for y in 0..90 {
                for x in 0..100 {
                    let p = [x * 2, y * 2 + 40, 255 - x - y, 255 - y].map(|v| v as u8);
                    match channels {
                        1 => expected.push(crate::jpeg_out::rgb_to_ycbcr([p[0], p[1], p[2]])[0]),
                        n => expected.extend(&p[..n]),
                    }
                }
            }
            let off = mean_difference(&out, &expected);
            assert!(off < most, "{name}: {off}");
        }
    }

    #[test]
    fn jpeg_colours_need_no_detour() {
        let rgb = picture(80, 60, PixelFormat::Rgb);
        let expected = rgb.data.clone();
        let data = rgb.data.as_chunks::<3>().0.iter();
        let data = data
            .flat_map(|&p| crate::jpeg_out::rgb_to_ycbcr(p))
            .collect();
        let info = ImageInfo {
            format: PixelFormat::YCbCr,
            ..rgb.info
        };
        let source = Pixels { info, data, y: 0 };
        let (info, out) = decode(&write(source, 95, Speed::Fast, None)).unwrap();
        assert_eq!(info.format, PixelFormat::Rgb);
        assert!(mean_difference(&out, &expected) < 2.5);
    }

    #[test]
    fn lower_quality_is_smaller_and_opaque_alpha_is_left_out() {
        let size = |q| write(picture(128, 128, PixelFormat::Rgb), q, Speed::Fast, None).len();
        assert!(size(20) < size(60) && size(60) < size(89) && size(1) < size(20));
        let mut opaque = picture(32, 32, PixelFormat::Rgba);
        opaque
            .data
            .iter_mut()
            .skip(3)
            .step_by(4)
            .for_each(|a| *a = 255);
        let (info, _) = decode(&write(opaque, 60, Speed::Fast, None)).unwrap();
        assert_eq!(info.format, PixelFormat::Rgb);
    }

    #[test]
    fn profiles_are_kept_or_made() {
        let profile: Vec<u8> = (0..5000).map(|i| (i % 251) as u8).collect();
        let source = picture(16, 16, PixelFormat::Rgb);
        let file = write(source, 60, Speed::Fast, Some(profile.clone()));
        assert!(open(&file).unwrap().take_metadata().profile == Some(profile));
        let file = write(picture(16, 16, PixelFormat::Rgb), 60, Speed::Fast, None);
        assert!(open(&file).unwrap().take_metadata().profile.is_none());
    }

    #[test]
    fn limits_come_before_decoding() {
        let file = write(picture(300, 200, PixelFormat::Rgb), 60, Speed::Fast, None);
        let over = |pixels, memory| {
            let source =
                AvifSource::new(Cursor::new(&file[..]), false, &mut budget(pixels, memory));
            matches!(source.err(), Some(Error::LimitExceeded(_)))
        };
        assert!(over(59_999, 1 << 30) && over(1 << 20, 100_000));
        assert!(!over(60_000, 1 << 20));
    }

    #[test]
    fn damage_is_an_error() {
        let file = write(picture(40, 30, PixelFormat::Rgba), 60, Speed::Fast, None);
        for len in 0..file.len() {
            assert!(decode(&file[..len]).is_err(), "{len}");
        }
        for i in 0..file.len() {
            for bit in [1, 0x80] {
                let mut file = file.clone();
                file[i] ^= bit;
                // Not every change can be noticed.
                let _ = decode(&file);
            }
        }
    }
}
