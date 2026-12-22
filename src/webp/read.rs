//! The parts of a WebP file, and its picture as rows.

use std::io::{BufRead, Read, Seek, SeekFrom};

use super::lossless::LosslessDecoder;
use super::lossy::LossyDecoder;
use crate::limits::Budget;
use crate::metadata::Metadata;
use crate::orient::Orientation;
use crate::profile;
use crate::row::{ImageInfo, PixelFormat, RowSource};
use crate::{Error, Result};

pub(super) fn damaged(what: &str) -> Error {
    Error::Decode(format!("damaged WebP: {what}"))
}

/// Where a chunk's content is in the file.
#[derive(Clone, Copy, Debug)]
pub(super) struct Chunk {
    pub name: [u8; 4],
    start: u64,
    len: u64,
}

impl Chunk {
    /// The chunk at the current position, or `None` at the end of the file.
    pub(super) fn next(input: &mut (impl BufRead + Seek)) -> Result<Option<Self>> {
        let mut header = Vec::new();
        input.by_ref().take(8).read_to_end(&mut header)?;
        let Some(&[a, b, c, d, ref len @ ..]) = header.first_chunk::<8>() else {
            return Ok(None);
        };
        Ok(Some(Self {
            name: [a, b, c, d],
            start: input.stream_position()?,
            len: u32::from_le_bytes(*len).into(),
        }))
    }

    /// Where the one after it starts.
    pub(super) fn end(&self) -> u64 {
        self.start + self.len + self.len % 2
    }

    /// Up to `max` bytes from the start of its content.
    pub(super) fn read(&self, input: &mut (impl BufRead + Seek), max: u64) -> Result<Vec<u8>> {
        input.seek(SeekFrom::Start(self.start))?;
        let mut data = Vec::new();
        input.take(self.len.min(max)).read_to_end(&mut data)?;
        Ok(data)
    }

    fn read_all(&self, input: &mut (impl BufRead + Seek), budget: &mut Budget) -> Result<Vec<u8>> {
        // The length may be a lie, so look before making room.
        if input.seek(SeekFrom::End(0))? < self.start + self.len {
            return Err(damaged("the file is cut off"));
        }
        budget.claim(&[self.len as usize])?;
        input.seek(SeekFrom::Start(self.start))?;
        let mut data = vec![0; self.len as usize];
        input.read_exact(&mut data)?;
        Ok(data)
    }
}

/// The picture, or the first frame of an animation.
#[derive(Default)]
pub(super) struct Frame {
    /// The top left corner.
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
    image: Option<Chunk>,
    alpha: Option<Chunk>,
    /// For lossless ones, which have no `alpha`.
    transparent: bool,
}

impl Frame {
    /// One frame of an animation.
    pub(super) fn from_animation(chunk: Chunk, input: &mut (impl BufRead + Seek)) -> Result<Self> {
        let data = chunk.read(input, 16)?;
        if data.len() < 16 {
            return Err(damaged("the animation is cut off"));
        }
        let mut frame = Self {
            x: number(&data[..3]) * 2,
            y: number(&data[3..6]) * 2,
            ..Self::default()
        };
        let stated = (number(&data[6..9]) + 1, number(&data[9..12]) + 1);
        let end = chunk.start + chunk.len;
        while let Some(part) = Chunk::next(input)?.filter(|c| c.end() <= end + 1) {
            if frame.add(part, input)? {
                break;
            }
            input.seek(SeekFrom::Start(part.end()))?;
        }
        if frame.image.is_none() || stated != (frame.width, frame.height) {
            return Err(damaged("invalid frame"));
        }
        Ok(frame)
    }

    /// Notes a chunk if it is a part of the frame. Returns whether it is complete.
    fn add(&mut self, chunk: Chunk, input: &mut (impl BufRead + Seek)) -> Result<bool> {
        match &chunk.name {
            b"ALPH" => {
                self.alpha.get_or_insert(chunk);
                return Ok(false);
            }
            b"VP8 " => {
                let start = chunk.read(input, 10)?;
                let Some(&[.., w0, w1, h0, h1]) = start.first_chunk::<10>() else {
                    return Err(damaged("the image data is cut off"));
                };
                self.width = usize::from(u16::from_le_bytes([w0, w1]) & 0x3FFF);
                self.height = usize::from(u16::from_le_bytes([h0, h1]) & 0x3FFF);
            }
            b"VP8L" => {
                let start = chunk.read(input, 5)?;
                let Some(&[0x2F, ref bits @ ..]) = start.first_chunk::<5>() else {
                    return Err(damaged("invalid lossless image"));
                };
                let bits = u32::from_le_bytes(*bits);
                if bits >> 29 != 0 {
                    return Err(damaged("unknown version"));
                }
                self.width = (bits & 0x3FFF) as usize + 1;
                self.height = (bits >> 14 & 0x3FFF) as usize + 1;
                self.transparent = bits >> 28 & 1 == 1;
                self.alpha = None;
            }
            _ => return Ok(false),
        }
        self.image = Some(chunk);
        Ok(true)
    }
}

/// What a file says about its picture, before decoding.
pub(crate) struct File {
    pub info: ImageInfo,
    pub orientation: Orientation,
    /// Not checked.
    metadata: Metadata,
    frame: Frame,
}

impl File {
    pub(crate) fn read(input: &mut (impl BufRead + Seek), want_xmp: bool) -> Result<Self> {
        input.seek(SeekFrom::Start(12))?;
        let mut frame = Frame::default();
        // The size of the whole picture.
        let mut header: Option<(usize, usize)> = None;
        let (mut has_exif, mut has_xmp) = (false, false);
        let mut animated = false;
        let mut profile = None;
        let (mut exif, mut xmp) = (None, None);
        while let Some(chunk) = Chunk::next(input)? {
            match &chunk.name {
                b"VP8X" if header.is_none() && frame.image.is_none() => {
                    let data = chunk.read(input, 10)?;
                    let Some(&[flags, _, _, _, ref size @ ..]) = data.first_chunk::<10>() else {
                        return Err(damaged("the header is cut off"));
                    };
                    let [w, h] = [&size[..3], &size[3..]].map(number);
                    animated = flags & 2 != 0;
                    header = Some((w + 1, h + 1));
                    (has_exif, has_xmp) = (flags & 8 != 0, flags & 4 != 0);
                }
                b"ICCP" if profile.is_none() && chunk.len <= profile::MAX_LEN as u64 => {
                    profile = Some(chunk.read(input, u64::MAX)?);
                }
                b"EXIF" if exif.is_none() && chunk.len <= profile::MAX_LEN as u64 => {
                    exif = Some(chunk.read(input, u64::MAX)?);
                }
                b"XMP " if xmp.is_none() && want_xmp && chunk.len <= profile::MAX_LEN as u64 => {
                    xmp = Some(chunk.read(input, u64::MAX)?);
                }
                b"ANMF" if animated && frame.image.is_none() => {
                    frame = Frame::from_animation(chunk, input)?;
                }
                _ if !animated && frame.image.is_none() => {
                    frame.add(chunk, input)?;
                }
                _ => {}
            }
            let more = has_exif && exif.is_none() || want_xmp && has_xmp && xmp.is_none();
            if frame.image.is_some() && !more {
                break;
            }
            input.seek(SeekFrom::Start(chunk.end()))?;
        }

        if frame.image.is_none() {
            return Err(damaged("there is no picture in it"));
        }
        if frame.width == 0 || frame.height == 0 {
            return Err(Error::Decode("image has a zero dimension".into()));
        }
        let (width, height) = header.unwrap_or((frame.width, frame.height));
        let covers = (frame.width, frame.height) == (width, height);
        let inside = frame.x + frame.width <= width && frame.y + frame.height <= height;
        if !inside || !(covers || animated) {
            return Err(damaged("the picture and the file differ in size"));
        }
        let transparent = frame.transparent || frame.alpha.is_some() || !covers;
        let orientation = exif.as_ref().map_or(Orientation::default(), |exif| {
            // Some programs keep the prefix that JPEG files need.
            Orientation::from_exif(exif.strip_prefix(b"Exif\0\0").unwrap_or(exif))
        });
        Ok(Self {
            info: ImageInfo {
                width,
                height,
                format: if transparent {
                    PixelFormat::Rgba
                } else {
                    PixelFormat::Rgb
                },
            },
            orientation,
            metadata: Metadata {
                profile,
                exif,
                xmp,
                orientation,
            },
            frame,
        })
    }
}

impl File {
    pub(super) fn take_metadata(&mut self) -> Metadata {
        std::mem::take(&mut self.metadata)
    }
}

pub(super) fn number(bytes: &[u8]) -> usize {
    bytes.iter().rev().fold(0, |n, &b| n << 8 | usize::from(b))
}

pub(super) enum Picture {
    Lossy(Box<LossyDecoder>, Option<Alpha>),
    Lossless(Box<LosslessDecoder>),
}

impl Picture {
    pub(super) fn open(
        frame: &Frame,
        input: &mut (impl BufRead + Seek),
        budget: &mut Budget,
    ) -> Result<Self> {
        let size = (frame.width, frame.height);
        let image = frame.image.expect("it was checked for a picture");
        let mut data = image.read_all(input, budget)?;
        Ok(if image.name == *b"VP8L" {
            budget.claim(&[size.0, LosslessDecoder::MEMORY])?;
            data.drain(..5);
            Picture::Lossless(Box::new(LosslessDecoder::new(data, size, budget)?))
        } else {
            budget.claim(&[size.0.next_multiple_of(16), LossyDecoder::MEMORY])?;
            let decoder = LossyDecoder::new(data)?;
            debug_assert_eq!(decoder.size(), size);
            let alpha = match &frame.alpha {
                Some(chunk) => Some(Alpha::new(chunk.read_all(input, budget)?, size, budget)?),
                None => None,
            };
            Picture::Lossy(Box::new(decoder), alpha)
        })
    }

    /// Fills a row of the frame, with 3 or 4 channels.
    pub(super) fn next_row(
        &mut self,
        frame: &Frame,
        row: &mut [u8],
        channels: usize,
    ) -> Result<()> {
        match self {
            Picture::Lossy(decoder, alpha) => {
                decoder.next_row(row, channels)?;
                if let Some(alpha) = alpha {
                    for (p, &a) in row.chunks_exact_mut(4).zip(alpha.next_row()?) {
                        p[3] = a;
                    }
                } else if channels == 4 {
                    row.chunks_exact_mut(4).for_each(|p| p[3] = 255);
                }
            }
            Picture::Lossless(decoder) => {
                let pixels = decoder.next_row()?;
                if channels == 4 {
                    let opaque = if frame.transparent { 0 } else { 0xFF00_0000 };
                    for (p, &v) in row.chunks_exact_mut(4).zip(pixels) {
                        let [b, g, r, a] = (v | opaque).to_le_bytes();
                        p.copy_from_slice(&[r, g, b, a]);
                    }
                } else {
                    for (p, &v) in row.chunks_exact_mut(3).zip(pixels) {
                        let [b, g, r, _] = v.to_le_bytes();
                        p.copy_from_slice(&[r, g, b]);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Decodes a WebP file row by row.
pub(crate) struct WebpSource {
    file: File,
    picture: Picture,
    y: usize,
    row: Vec<u8>,
}

impl WebpSource {
    pub(crate) fn new(
        mut input: impl BufRead + Seek,
        want_xmp: bool,
        budget: &mut Budget,
    ) -> Result<Self> {
        let file = File::read(&mut input, want_xmp)?;
        let ImageInfo { width, height, .. } = file.info;
        budget.check_size(width, height)?;
        let picture = Picture::open(&file.frame, &mut input, budget)?;
        budget.claim(&[file.info.row_len()])?;
        Ok(Self {
            row: vec![0; file.info.row_len()],
            file,
            picture,
            y: 0,
        })
    }

    pub(crate) fn orientation(&self) -> Orientation {
        self.file.orientation
    }

    /// Not checked.
    pub(crate) fn take_metadata(&mut self) -> Metadata {
        self.file.take_metadata()
    }
}

impl RowSource for WebpSource {
    fn info(&self) -> ImageInfo {
        self.file.info
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        let frame = &self.file.frame;
        let channels = self.file.info.format.channels();
        let y = self.y;
        self.y += 1;
        // An animation can start with a frame that leaves some of it empty.
        if y < frame.y || y >= frame.y + frame.height {
            self.row.fill(0);
            return Ok(&self.row);
        }
        let row = &mut self.row[frame.x * channels..][..frame.width * channels];
        self.picture.next_row(frame, row, channels)?;
        Ok(&self.row)
    }
}

enum AlphaData {
    Plain(Vec<u8>),
    Compressed(Box<LosslessDecoder>),
}

/// The transparency of a lossy picture.
pub(super) struct Alpha {
    data: AlphaData,
    /// What is stored: 0 for the values, or their difference to 1 the left, 2 the
    /// one above and 3 a mix of both.
    filter: u8,
    y: usize,
    row: Vec<u8>,
}

impl Alpha {
    fn new(mut data: Vec<u8>, size: (usize, usize), budget: &mut Budget) -> Result<Self> {
        let Some(&header) = data.first() else {
            return Err(damaged("the transparency is cut off"));
        };
        let data = match header & 3 {
            0 if data.len() > size.0 * size.1 => AlphaData::Plain(data),
            0 => return Err(damaged("the transparency is cut off")),
            1 => {
                data.remove(0);
                budget.claim(&[size.0, LosslessDecoder::MEMORY])?;
                AlphaData::Compressed(Box::new(LosslessDecoder::new(data, size, budget)?))
            }
            _ => return Err(damaged("unknown kind of transparency")),
        };
        Ok(Self {
            data,
            filter: header >> 2 & 3,
            y: 0,
            row: vec![0; size.0],
        })
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        let width = self.row.len();
        match &mut self.data {
            AlphaData::Plain(data) => {
                let row = &data[1 + self.y * width..][..width];
                undo_filter(self.filter, self.y == 0, &mut self.row, row.iter().copied());
            }
            AlphaData::Compressed(decoder) => {
                // It is stored as green.
                let row = decoder.next_row()?.iter().map(|p| (p >> 8) as u8);
                undo_filter(self.filter, self.y == 0, &mut self.row, row);
            }
        }
        self.y += 1;
        Ok(&self.row)
    }
}

/// Replaces the row above by the next one.
fn undo_filter(filter: u8, first: bool, row: &mut [u8], stored: impl Iterator<Item = u8>) {
    let mut left = if first { 0 } else { row[0] };
    let mut corner = left;
    for (out, stored) in row.iter_mut().zip(stored) {
        let above = *out;
        let guess = match filter {
            0 => 0,
            _ if first => left,
            1 => left,
            2 => above,
            _ => (i16::from(left) + i16::from(above) - i16::from(corner)).clamp(0, 255) as u8,
        };
        corner = above;
        left = stored.wrapping_add(guess);
        *out = left;
    }
}
