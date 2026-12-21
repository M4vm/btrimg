//! A streaming decoder for ordinary baseline JPEGs.
//!
//! It hands out colour planes one MCU row at a time, optionally at 1/2, 1/4 or
//! 1/8 size. Anything unusual (progressive, 12-bit, arithmetic coding, one scan
//! per component) is left to `zune-jpeg`; see [`Header::read`].

use std::io::{self, BufRead, Seek, SeekFrom};
use std::ops::Range;

use crate::idct::idct;
use crate::{Error, Result};

/// Zigzag position to natural order. Positions past the block go to a spare
/// slot, so a damaged file cannot write anywhere else.
const NATURAL: [u8; 256] = {
    let order: [u8; 64] = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
        20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ];
    let mut table = [64; 256];
    let mut i = 0;
    while i < 64 {
        table[i] = order[i];
        i += 1;
    }
    table
};

/// Bits used to index the lookup tables.
const LOOKUP: u32 = 11;
/// Added to the position by an end-of-block code.
const END: u32 = 64;

/// A Huffman table as stored in the file: 16 counts, then the symbols. Only those
/// that get used are expanded, or a file full of them would take long to read.
type RawTable = Option<Vec<u8>>;

/// One Huffman table.
struct Huffman {
    /// For codes of up to `LOOKUP` bits: the total length in bits 0-7, the code
    /// length in 8-12, the value size in 13-16 and the distance to move in 17-23.
    /// Zero for longer codes.
    single: Box<[u32; 1 << LOOKUP]>,
    /// Two coefficients at once, when both fit in `LOOKUP` bits: total length in
    /// bits 0-7, position after the first in 8-15 and after the second in 16-23,
    /// length of the first in 24-31, then the two values. If only one fits it is
    /// listed twice. Zero if none does.
    pairs: Box<[u64; 1 << LOOKUP]>,
    /// First code past each length, left aligned to 16 bits.
    limit: [u32; 17],
    /// Index of a code's symbol, less the code itself.
    offset: [i32; 17],
    symbols: [u8; 256],
}

impl Huffman {
    /// `None` if the table is malformed.
    fn new(table: &RawTable) -> Option<Self> {
        let (counts, symbols) = table.as_ref()?.split_at_checked(16)?;
        let mut table = Self {
            single: Box::new([0; 1 << LOOKUP]),
            pairs: Box::new([0; 1 << LOOKUP]),
            limit: [0; 17],
            offset: [0; 17],
            symbols: [0; 256],
        };
        table
            .symbols
            .get_mut(..symbols.len())?
            .copy_from_slice(symbols);
        let (mut code, mut index) = (0u32, 0i32);
        for len in 1..=16 {
            table.offset[len] = index - code as i32;
            code += u32::from(counts[len - 1]);
            index += i32::from(counts[len - 1]);
            if code > 1 << len {
                return None;
            }
            table.limit[len] = code << (16 - len);
            code <<= 1;
        }
        for i in 0..1u32 << LOOKUP {
            let bits = i << (16 - LOOKUP);
            let Some(first) = table.search(bits) else {
                continue;
            };
            if first >> 8 & 31 > LOOKUP {
                continue;
            }
            table.single[i as usize] = first;
            let (len1, move1) = (first & 255, first >> 17);
            if len1 > LOOKUP {
                continue;
            }
            let value1 = value(u64::from(bits) << 48, first) as i16;
            let rest = bits << len1 & 0xFFFF;
            let second = if move1 == END {
                None
            } else {
                table.search(rest)
            };
            let (len2, move2, value2) = match second {
                Some(e) if len1 + (e & 255) <= LOOKUP => {
                    (e & 255, e >> 17, value(u64::from(rest) << 48, e) as i16)
                }
                _ => (0, 0, value1),
            };
            table.pairs[i as usize] = u64::from(len1 + len2)
                | u64::from(move1) << 8
                | u64::from(move1 + move2) << 16
                | u64::from(len1) << 24
                | u64::from(value1 as u16) << 32
                | u64::from(value2 as u16) << 48;
        }
        Some(table)
    }

    /// Finds the code at the top of `bits` (16 bits) the slow way.
    #[inline(always)]
    fn search(&self, bits: u32) -> Option<u32> {
        let len = (1..=16).find(|&len| bits < self.limit[len])?;
        let index = (bits >> (16 - len)) as i32 + self.offset[len];
        let symbol = u32::from(self.symbols[(index & 255) as usize]);
        let (run, size) = (symbol >> 4, symbol & 15);
        let distance = match (run, size) {
            (15, 0) => 16,
            (_, 0) => END,
            _ => run + 1,
        };
        let len = len as u32;
        Some((len + size) | len << 8 | size << 13 | distance << 17)
    }

    #[inline(always)]
    fn lookup(&self, buffer: u64) -> Option<u32> {
        let entry = self.single[(buffer >> (64 - LOOKUP)) as usize];
        if entry != 0 {
            return Some(entry);
        }
        self.search((buffer >> 48) as u32)
    }
}

/// The coefficient that follows the code for `entry` at the top of `buffer`.
/// Zero when it has no value bits.
#[inline(always)]
fn value(buffer: u64, entry: u32) -> i32 {
    let size = entry >> 13 & 15;
    let bits = buffer << (entry >> 8 & 31);
    // A leading zero bit marks a negative number.
    let negative = !((bits as i64 >> 63) as i32);
    ((bits >> 1) >> (63 - size)) as i32 + (negative & ((-1 << size) + 1))
}

/// Everything needed from the file up to the start of the image data.
pub(crate) struct Header {
    pub width: usize,
    pub height: usize,
    pub components: Vec<Component>,
    restart_interval: usize,
    /// Where the image data starts in the file.
    start: u64,
}

pub(crate) struct Component {
    /// Blocks per MCU in each direction.
    pub h: usize,
    pub v: usize,
    quant: [u16; 64],
    dc: Huffman,
    ac: Huffman,
}

impl Header {
    /// Reads the header, or returns `None` for a file this decoder does not
    /// handle. That includes broken ones, so that `zune-jpeg` gets to judge them.
    pub(crate) fn read(input: &mut (impl BufRead + Seek)) -> Result<Option<Self>> {
        match Self::parse(input) {
            Ok(header) => Ok(header),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    fn parse(input: &mut (impl BufRead + Seek)) -> io::Result<Option<Self>> {
        let mut quant: [Option<[u16; 64]>; 4] = [None; 4];
        let mut dc: [RawTable; 4] = [None, None, None, None];
        let mut ac = dc.clone();
        let mut frame: Option<Vec<u8>> = None;
        let mut restart_interval = 0;

        let mut soi = [0; 2];
        input.read_exact(&mut soi)?;
        loop {
            let mut marker = [0; 2];
            input.read_exact(&mut marker)?;
            while marker == [0xFF, 0xFF] {
                input.read_exact(&mut marker[1..])?;
            }
            if marker[0] != 0xFF {
                return Ok(None);
            }
            let mut len = [0; 2];
            input.read_exact(&mut len)?;
            let Some(len) = usize::from(u16::from_be_bytes(len)).checked_sub(2) else {
                return Ok(None);
            };
            if matches!(marker[1], 0xE0..=0xEF | 0xFE) {
                input.seek(SeekFrom::Current(len as i64))?;
                continue;
            }
            let mut segment = vec![0; len];
            input.read_exact(&mut segment)?;
            let mut rest = &segment[..];
            match marker[1] {
                0xDB => {
                    while let Some((&id, tail)) = rest.split_first() {
                        let bytes = if id >> 4 == 0 { 1 } else { 2 };
                        let (Some(slot), Some((values, tail))) = (
                            quant.get_mut(usize::from(id & 15)),
                            tail.split_at_checked(64 * bytes),
                        ) else {
                            return Ok(None);
                        };
                        let mut table = [0; 64];
                        for (i, v) in values.chunks_exact(bytes).enumerate() {
                            table[usize::from(NATURAL[i])] =
                                v.iter().fold(0, |n, &b| n << 8 | u16::from(b));
                        }
                        *slot = Some(table);
                        rest = tail;
                    }
                }
                0xC4 => {
                    while let Some((&id, tail)) = rest.split_first() {
                        let tables = if id >> 4 == 0 { &mut dc } else { &mut ac };
                        let Some((counts, tail)) = tail.split_at_checked(16) else {
                            return Ok(None);
                        };
                        let total = counts.iter().map(|&n| usize::from(n)).sum();
                        let (Some(slot), Some((symbols, tail)), true) = (
                            tables.get_mut(usize::from(id & 15)),
                            tail.split_at_checked(total),
                            id >> 4 < 2,
                        ) else {
                            return Ok(None);
                        };
                        // DC symbols are sizes only.
                        if id >> 4 == 0 && symbols.iter().any(|&s| s > 15) {
                            return Ok(None);
                        }
                        *slot = Some([counts, symbols].concat());
                        rest = tail;
                    }
                }
                0xC0 | 0xC1 if frame.is_none() => frame = Some(segment),
                0xDD if len == 2 => {
                    restart_interval = usize::from(u16::from_be_bytes([rest[0], rest[1]]))
                }
                0xDA => {
                    let Some(frame) = frame else { return Ok(None) };
                    let Some((width, height, components)) =
                        components(&frame, rest, &quant, &dc, &ac)
                    else {
                        return Ok(None);
                    };
                    let start = input.stream_position()?;
                    return Ok(Some(Self {
                        width,
                        height,
                        components,
                        restart_interval,
                        start,
                    }));
                }
                _ => return Ok(None),
            }
        }
    }
}

/// Matches the scan header with the frame header.
fn components(
    frame: &[u8],
    scan: &[u8],
    quant: &[Option<[u16; 64]>; 4],
    dc: &[RawTable; 4],
    ac: &[RawTable; 4],
) -> Option<(usize, usize, Vec<Component>)> {
    let (&[precision, h1, h0, w1, w0, count], specs) = frame.split_first_chunk()?;
    let (height, width) = (u16::from_be_bytes([h1, h0]), u16::from_be_bytes([w1, w0]));
    let count = usize::from(count);
    let valid = precision == 8
        && width > 0
        && height > 0
        && matches!(count, 1 | 3)
        && specs.len() == count * 3
        && scan.len() == 4 + count * 2
        && usize::from(scan[0]) == count
        && scan.ends_with(&[0, 63, 0]);
    if !valid {
        return None;
    }
    let mut components = Vec::new();
    for (spec, select) in specs.chunks_exact(3).zip(scan[1..].chunks_exact(2)) {
        let (h, v) = (usize::from(spec[1] >> 4), usize::from(spec[1] & 15));
        if spec[0] != select[0] || !(1..=4).contains(&h) || !(1..=4).contains(&v) {
            return None;
        }
        components.push(Component {
            // A lone component is stored block by block whatever it says here.
            h: if count == 1 { 1 } else { h },
            v: if count == 1 { 1 } else { v },
            quant: (*quant.get(usize::from(spec[2]))?)?,
            dc: Huffman::new(dc.get(usize::from(select[1] >> 4))?)?,
            ac: Huffman::new(ac.get(usize::from(select[1] & 15))?)?,
        });
    }
    // The standard allows ten blocks per MCU, and `MARGIN` relies on it.
    let blocks: usize = components.iter().map(|c| c.h * c.v).sum();
    (blocks <= 10).then_some((width.into(), height.into(), components))
}

/// More than one MCU can use: ten blocks of 64 symbols of at most 31 bits, plus
/// the eight bytes loaded ahead.
const MARGIN: usize = 4096;
const CAPACITY: usize = 32 * 1024;

/// The compressed data with its escapes removed, a buffer at a time.
struct Scan<R> {
    input: R,
    /// `CAPACITY` bytes, and room for a `MARGIN` of zeros after the last ones.
    data: Vec<u8>,
    end: usize,
    /// A marker or the end of the file follows `end`.
    ended: bool,
    marker: Option<u8>,
    /// The last byte read was an 0xFF that still needs its second half.
    escape: bool,
}

/// Position in [`Scan::data`], and up to 64 bits read ahead of it.
#[derive(Clone, Copy, Default)]
struct Bits {
    buffer: u64,
    count: u32,
    pos: usize,
}

impl Bits {
    /// Tops up to at least 56 bits. `None` past the end of `data`, which the
    /// margin rules out.
    #[inline(always)]
    fn refill(&mut self, data: &[u8]) -> Option<()> {
        let bytes = data.get(self.pos..)?.first_chunk::<8>()?;
        self.buffer |= u64::from_be_bytes(*bytes) >> self.count;
        self.pos += ((63 - self.count) >> 3) as usize;
        self.count |= 56;
        Some(())
    }

    #[inline(always)]
    fn skip(&mut self, n: u32) {
        self.buffer <<= n;
        self.count -= n;
    }
}

impl<R: BufRead> Scan<R> {
    /// Moves unread data to the front and reads more after it. Afterwards there
    /// is a `MARGIN` of data after `pos`, or else the segment has ended.
    #[cold]
    fn fill(&mut self, pos: &mut usize) -> Result<()> {
        self.data.copy_within(*pos..self.end, 0);
        self.end -= *pos;
        *pos = 0;
        while self.end < CAPACITY && !self.ended {
            let input = self.input.fill_buf()?;
            if self.escape {
                match input.first() {
                    Some(0xFF) => {}
                    Some(0) => {
                        self.data[self.end] = 0xFF;
                        self.end += 1;
                        self.escape = false;
                    }
                    other => {
                        self.marker = other.copied();
                        self.ended = true;
                        self.escape = false;
                    }
                }
                let used = input.len().min(1);
                self.input.consume(used);
                continue;
            }
            if input.is_empty() {
                self.ended = true;
                break;
            }
            let input = &input[..input.len().min(CAPACITY - self.end)];
            let found = memchr::memchr(0xFF, input);
            let len = found.unwrap_or(input.len());
            self.data[self.end..self.end + len].copy_from_slice(&input[..len]);
            self.end += len;
            self.escape = found.is_some();
            self.input.consume(len + usize::from(found.is_some()));
        }
        if self.ended {
            self.data[self.end..self.end + MARGIN].fill(0);
        }
        Ok(())
    }
}

/// One component of a running decode.
struct Plane {
    component: Component,
    /// Side of a decoded block: 8, 4, 2 or 1.
    size: usize,
    /// Samples per output row, including padding.
    stride: usize,
    /// Blocks that are wanted. The others are read but not computed.
    columns: Range<usize>,
    rows: Range<usize>,
    prediction: i32,
}

pub(crate) struct Decoder<R> {
    scan: Scan<R>,
    bits: Bits,
    planes: Vec<Plane>,
    mcu_columns: usize,
    row: usize,
    restart_interval: usize,
    until_restart: usize,
    next_restart: u8,
}

/// What a caller wants from one component.
pub(crate) struct Request {
    /// Side of a decoded block: 8 for full size, or 4, 2 or 1.
    pub size: usize,
    /// The samples that will be used, at that size.
    pub columns: Range<usize>,
    pub rows: Range<usize>,
}

impl<R: BufRead + Seek> Decoder<R> {
    pub(crate) fn new(mut input: R, header: Header, requests: Vec<Request>) -> Result<Self> {
        input.seek(SeekFrom::Start(header.start))?;
        let mcu_columns = header.mcu_columns();
        let blocks = |r: Range<usize>, size: usize| r.start / size..r.end.div_ceil(size);
        let planes = header
            .components
            .into_iter()
            .zip(requests)
            .map(|(component, request)| Plane {
                size: request.size,
                stride: mcu_columns * component.h * request.size,
                columns: blocks(request.columns, request.size),
                rows: blocks(request.rows, request.size),
                prediction: 0,
                component,
            });
        Ok(Self {
            planes: planes.collect(),
            scan: Scan {
                input,
                data: vec![0; CAPACITY + MARGIN],
                end: 0,
                ended: false,
                marker: None,
                escape: false,
            },
            bits: Bits::default(),
            mcu_columns,
            row: 0,
            restart_interval: header.restart_interval,
            until_restart: header.restart_interval,
            next_restart: 0,
        })
    }

    /// Decodes the next MCU row into one buffer per component, each of `stride`
    /// by `v * size` samples.
    pub(crate) fn next_row(&mut self, outputs: &mut [&mut [u8]]) -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        if crate::idct::x86_64_v3() {
            // SAFETY: the CPU features were just checked.
            return unsafe { self.next_row_v3(outputs) };
        }
        self.next_row_generic::<false>(outputs)
    }

    /// The same code, compiled for CPUs with AVX2 and BMI2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn next_row_v3(&mut self, outputs: &mut [&mut [u8]]) -> Result<()> {
        self.next_row_generic::<true>(outputs)
    }

    /// `V3` must only be set when AVX2 is available.
    #[inline(always)]
    fn next_row_generic<const V3: bool>(&mut self, outputs: &mut [&mut [u8]]) -> Result<()> {
        // Kept in registers rather than behind `self`.
        let mut bits = self.bits;
        // 64 coefficients and a spare slot; the size saves bounds checks.
        let mut block = [0i16; 128];
        for mcu in 0..self.mcu_columns {
            if self.restart_interval > 0 {
                if self.until_restart == 0 {
                    self.restart(&mut bits)?;
                }
                self.until_restart -= 1;
            }
            if !self.scan.ended && self.scan.end - bits.pos < MARGIN {
                self.scan.fill(&mut bits.pos)?;
            }
            let data = &self.scan.data[..];
            for (plane, output) in self.planes.iter_mut().zip(outputs.iter_mut()) {
                let Component { h, v, .. } = plane.component;
                for y in 0..v {
                    let wanted = plane.rows.contains(&(self.row * v + y));
                    for x in 0..h {
                        block[..64].fill(0);
                        let last = decode_block(
                            &mut bits,
                            data,
                            &plane.component,
                            &mut plane.prediction,
                            &mut block,
                        )
                        .ok_or_else(|| Error::Decode("invalid code in image data".into()))?;
                        let column = mcu * h + x;
                        if wanted && plane.columns.contains(&column) {
                            let start = (y * plane.stride + column) * plane.size;
                            let block = block.first_chunk().expect("the block is longer than 64");
                            let out = &mut output[start..];
                            idct::<V3>(
                                block,
                                &plane.component.quant,
                                last,
                                plane.size,
                                out,
                                plane.stride,
                            );
                        }
                    }
                }
            }
            // The zeros after the end keep decoding safe, but are not data.
            // Bits already loaded can lie before the start of the buffer.
            if self.scan.ended && bits.pos * 8 > self.scan.end * 8 + bits.count as usize {
                return Err(Error::Decode("unexpected end of image data".into()));
            }
        }
        self.bits = bits;
        self.row += 1;
        Ok(())
    }

    #[cold]
    fn restart(&mut self, bits: &mut Bits) -> Result<()> {
        while !self.scan.ended {
            bits.pos = self.scan.end;
            self.scan.fill(&mut bits.pos)?;
        }
        if self.scan.marker != Some(0xD0 + self.next_restart) {
            return Err(Error::Decode("missing restart marker".into()));
        }
        self.scan.ended = false;
        self.scan.marker = None;
        self.scan.end = 0;
        *bits = Bits::default();
        self.next_restart = (self.next_restart + 1) % 8;
        self.until_restart = self.restart_interval;
        self.planes.iter_mut().for_each(|p| p.prediction = 0);
        Ok(())
    }
}

impl Header {
    pub(crate) fn mcu_columns(&self) -> usize {
        self.width
            .div_ceil(8 * self.components.iter().map(|c| c.h).max().unwrap_or(1))
    }
}

/// Reads one block of coefficients in natural order. Returns the zigzag
/// position of the last one, or `None` for an invalid code.
#[inline(always)]
fn decode_block(
    bits: &mut Bits,
    data: &[u8],
    component: &Component,
    prediction: &mut i32,
    block: &mut [i16; 128],
) -> Option<usize> {
    let mut b = *bits;
    b.refill(data)?;
    let entry = component.dc.lookup(b.buffer)?;
    *prediction = prediction.wrapping_add(value(b.buffer, entry));
    b.skip(entry & 255);
    block[0] = *prediction as i16;

    let mut position = 0;
    loop {
        // A code and its value take at most 31 bits.
        if b.count < 32 {
            b.refill(data)?;
        }
        let pair = component.ac.pairs[(b.buffer >> (64 - LOOKUP)) as usize];
        if pair != 0 {
            let first = position + (pair >> 8 & 255) as usize;
            let second = position + (pair >> 16 & 255) as usize;
            block[usize::from(NATURAL[first & 255]) & 127] = (pair >> 32) as i16;
            if first == 63 {
                // A full block has no end code, so what follows belongs to the
                // next one.
                b.skip((pair >> 24 & 255) as u32);
                position = first;
                break;
            }
            block[usize::from(NATURAL[second & 255]) & 127] = (pair >> 48) as i16;
            b.skip((pair & 255) as u32);
            position = second;
        } else {
            let entry = component.ac.lookup(b.buffer)?;
            position += (entry >> 17) as usize;
            block[usize::from(NATURAL[position & 255]) & 127] = value(b.buffer, entry) as i16;
            b.skip(entry & 255);
        }
        if position >= 63 {
            break;
        }
    }
    *bits = b;
    Some(if position >= END as usize {
        position - END as usize
    } else {
        position
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use jpeg_encoder::{ColorType, Encoder, SamplingFactor};
    use std::io::Cursor;
    use zune_jpeg::zune_core::bytestream::ZCursor;
    use zune_jpeg::{JpegDecoder, RawImcuRowStatus};

    /// Noise over a gradient, so that all code lengths and block shapes occur.
    fn picture(width: usize, height: usize, channels: usize) -> Vec<u8> {
        let mut state = 1u32;
        let mut out = Vec::new();
        for y in 0..height {
            for x in 0..width {
                for c in 0..channels {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    let noise = if x / 40 % 2 == 0 {
                        (state >> 24) as usize
                    } else {
                        (state >> 30) as usize
                    };
                    out.push(((x * (c + 1) + y * 2) / 4 + noise) as u8);
                }
            }
        }
        out
    }

    /// Decodes everything at one block size, without the padding.
    fn planes(data: &[u8], size: usize) -> Result<Vec<Vec<u8>>> {
        let mut input = Cursor::new(data);
        let header = Header::read(&mut input)?.expect("a file for this decoder");
        let columns = header.mcu_columns();
        let v_max = header.components.iter().map(|c| c.v).max().unwrap();
        let mcu_rows = header.height.div_ceil(8 * v_max);
        let shapes: Vec<_> = header
            .components
            .iter()
            .map(|c| (columns * c.h * size, c.v * size))
            .collect();
        let requests = shapes.iter().map(|&(w, h)| Request {
            size,
            columns: 0..w,
            rows: 0..h * mcu_rows,
        });
        let requests = requests.collect();
        let mut decoder = Decoder::new(input, header, requests)?;
        let mut strips: Vec<Vec<u8>> = shapes.iter().map(|&(w, h)| vec![0; w * h]).collect();
        let mut out = vec![Vec::new(); shapes.len()];
        for _ in 0..mcu_rows {
            let mut targets: Vec<&mut [u8]> = strips.iter_mut().map(|s| &mut s[..]).collect();
            decoder.next_row(&mut targets)?;
            for (out, strip) in out.iter_mut().zip(&strips) {
                out.extend_from_slice(strip);
            }
        }
        Ok(out)
    }

    /// Checks every sample against `zune-jpeg`.
    fn compare(data: &[u8]) {
        let ours = planes(data, 8).unwrap();
        let mut decoder = JpegDecoder::new(ZCursor::new(data));
        decoder.decode_headers().unwrap();
        let (width, height) = decoder.dimensions().unwrap();
        let mut raw = decoder.raw_output();
        let count = raw.num_components().unwrap();
        let layout = raw.layout().unwrap();
        let v = |i: usize| {
            if count == 1 {
                1
            } else {
                layout[i].vertical_sampling_factor
            }
        };
        let mcu_rows = height.div_ceil(8 * (0..count).map(v).max().unwrap());
        assert_eq!(count, ours.len());
        let strides: Vec<usize> = layout[..count].iter().map(|p| p.stride).collect();
        let rows: Vec<usize> = layout[..count]
            .iter()
            .map(|p| p.vertical_sampling_factor * 8)
            .collect();
        let mut strips: Vec<Vec<u8>> = strides
            .iter()
            .zip(&rows)
            .map(|(s, r)| vec![0; s * r])
            .collect();
        let mut done = vec![0; count];
        loop {
            let mut targets: Vec<&mut [u8]> = strips.iter_mut().map(|s| &mut s[..]).collect();
            let RawImcuRowStatus::RowReady { rows_written } =
                raw.decode_next_imcu_row(&mut targets, &strides).unwrap()
            else {
                break;
            };
            for i in 0..count {
                let stride = ours[i].len() / (mcu_rows * v(i) * 8);
                for row in 0..rows_written[i] {
                    let a = &ours[i][done[i] * stride..][..layout[i].width];
                    let b = &strips[i][row * strides[i]..][..layout[i].width];
                    for (x, (a, b)) in a.iter().zip(b).enumerate() {
                        assert!(
                            a.abs_diff(*b) <= 1,
                            "{width}x{height} plane {i} at {x},{}: {a} vs {b}",
                            done[i]
                        );
                    }
                    done[i] += 1;
                }
            }
        }
        assert_eq!(
            done,
            layout[..count].iter().map(|p| p.height).collect::<Vec<_>>()
        );
    }

    fn encode(
        width: usize,
        height: usize,
        sampling: Option<SamplingFactor>,
        quality: u8,
        restart: u16,
        optimize: bool,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        let mut encoder = Encoder::new(&mut out, quality);
        if let Some(sampling) = sampling {
            encoder.set_sampling_factor(sampling);
        }
        if restart > 0 {
            encoder.set_restart_interval(restart);
        }
        encoder.set_optimized_huffman_tables(optimize);
        let (color, channels) = if sampling.is_some() {
            (ColorType::Rgb, 3)
        } else {
            (ColorType::Luma, 1)
        };
        encoder
            .encode(
                &picture(width, height, channels),
                width as u16,
                height as u16,
                color,
            )
            .unwrap();
        out
    }

    #[test]
    fn agrees_with_zune_jpeg() {
        use SamplingFactor::*;
        for sampling in [
            None,
            Some(F_1_1),
            Some(F_2_1),
            Some(F_1_2),
            Some(F_2_2),
            Some(F_4_1),
            Some(F_4_2),
        ] {
            for (width, height) in [(1, 1), (17, 33), (200, 150)] {
                for quality in [20, 85, 100] {
                    for restart in [0, 1, 7] {
                        // `jpeg-encoder` cannot optimise tables for a tiny image.
                        let optimize = quality == 85 && width == 200;
                        let data = encode(width, height, sampling, quality, restart, optimize);
                        // One scan per component is not for this decoder.
                        if Header::read(&mut Cursor::new(&data)).unwrap().is_some() {
                            compare(&data);
                        } else {
                            assert!(
                                optimize || matches!(sampling, Some(F_4_1 | F_4_2)),
                                "{sampling:?} was refused"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Set `BTRIMG_COMPARE` to a list of files, split by `:`.
    #[test]
    fn agrees_with_zune_jpeg_on_given_files() {
        for path in std::env::var("BTRIMG_COMPARE")
            .iter()
            .flat_map(|v| v.split(':'))
        {
            compare(&std::fs::read(path).unwrap());
        }
    }

    #[test]
    fn data_larger_than_the_buffer_with_odd_reads() {
        let data = encode(400, 300, Some(SamplingFactor::F_2_2), 100, 0, false);
        assert!(data.len() > 3 * CAPACITY);
        let want = planes(&data, 8).unwrap();
        let mut input = std::io::BufReader::with_capacity(7, Cursor::new(&data));
        let header = Header::read(&mut input).unwrap().unwrap();
        let all = |_| Request {
            size: 8,
            columns: 0..1000,
            rows: 0..1000,
        };
        let requests = (0..3).map(all).collect();
        let mut decoder = Decoder::new(input, header, requests).unwrap();
        let mut strips = [vec![0; 400 * 16], vec![0; 200 * 8], vec![0; 200 * 8]];
        for row in 0..19 {
            decoder
                .next_row(&mut strips.each_mut().map(|s| &mut s[..]))
                .unwrap();
            for (strip, want) in strips.iter().zip(&want) {
                assert!(strip[..] == want[row * strip.len()..][..strip.len()]);
            }
        }
    }

    #[test]
    fn missing_data_is_an_error() {
        let data = encode(200, 150, Some(SamplingFactor::F_2_2), 85, 0, false);
        for cut in [data.len() / 2, data.len() * 9 / 10, data.len() - 40] {
            assert!(planes(&data[..cut], 8).is_err());
        }
        let restarts = encode(200, 150, Some(SamplingFactor::F_2_2), 85, 5, false);
        let marker = restarts.windows(2).position(|w| w == [0xFF, 0xD2]).unwrap();
        let mut bad = restarts.clone();
        bad[marker + 1] = 0xD5;
        assert!(planes(&bad, 8).is_err());
    }
}
