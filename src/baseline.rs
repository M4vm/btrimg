//! JPEG headers and entropy coding, and a streaming decoder for ordinary
//! baseline files.
//!
//! It hands out colour planes one MCU row at a time, optionally at 1/2, 1/4 or
//! 1/8 size. Files that need several scans to complete a row go to
//! [`crate::buffered`]. Anything unusual (12-bit, arithmetic coding, CMYK,
//! irregular scans) is left to `zune-jpeg`; see [`Header::read`].

use std::io::{self, BufRead, Seek, SeekFrom};
use std::ops::Range;

use crate::idct::idct;
use crate::{Error, Result};

/// Zigzag position to natural order. Positions past the block go to a spare
/// slot, so a damaged file cannot write anywhere else.
pub(crate) const NATURAL: [u8; 256] = {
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
pub(crate) type RawTable = Option<Vec<u8>>;

/// One Huffman table.
pub(crate) struct Huffman {
    /// For codes of up to `LOOKUP` bits: the total length in bits 0-7, the code
    /// length in 8-12, the value size in 13-16, the distance to move in 17-23 and
    /// the run length as stored in 24-27.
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
    /// `None` if the table is malformed. `pairs` are only of use to
    /// [`decode_block`].
    pub(crate) fn new(table: &RawTable, pairs: bool) -> Option<Self> {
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
            let (len1, move1) = (first & 255, distance(first));
            if !pairs || len1 > LOOKUP {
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
                    (e & 255, distance(e), value(u64::from(rest) << 48, e) as i16)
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
        Some((len + size) | len << 8 | size << 13 | distance << 17 | run << 24)
    }

    #[inline(always)]
    pub(crate) fn lookup(&self, buffer: u64) -> Option<u32> {
        let entry = self.single[(buffer >> (64 - LOOKUP)) as usize];
        if entry != 0 {
            return Some(entry);
        }
        self.search((buffer >> 48) as u32)
    }
}

/// How far an entry moves the position.
#[inline(always)]
fn distance(entry: u32) -> u32 {
    entry >> 17 & 127
}

/// The coefficient that follows the code for `entry` at the top of `buffer`.
/// Zero when it has no value bits.
#[inline(always)]
pub(crate) fn value(buffer: u64, entry: u32) -> i32 {
    let size = entry >> 13 & 15;
    let bits = buffer << (entry >> 8 & 31);
    // A leading zero bit marks a negative number.
    let negative = !((bits as i64 >> 63) as i32);
    ((bits >> 1) >> (63 - size)) as i32 + (negative & ((-1 << size) + 1))
}

/// Everything needed from the file before decoding.
pub(crate) struct Header {
    pub width: usize,
    pub height: usize,
    pub components: Vec<Component>,
    /// One for a file that can be streamed.
    pub scans: Vec<ScanHeader>,
    /// The scans have to be combined before any row is complete.
    pub buffered: bool,
    pub progressive: bool,
}

pub(crate) struct Component {
    /// Blocks per MCU in each direction.
    pub h: usize,
    pub v: usize,
    pub quant: [u16; 64],
}

/// One pass over the image.
pub(crate) struct ScanHeader {
    pub components: Vec<ScanComponent>,
    /// The first and last coefficient, in zigzag order.
    pub band: (u8, u8),
    /// The values lack this many low bits, and lacked `high` before. Zero for
    /// the first scan of a band.
    pub high: u8,
    pub low: u8,
    restart_interval: usize,
    /// Where the data starts in the file.
    start: u64,
}

impl ScanHeader {
    /// Completes AC coefficients that came without their lowest bit.
    pub(crate) fn adds_last_ac_bit(&self) -> bool {
        self.band.0 > 0 && self.high == 1
    }
}

pub(crate) struct ScanComponent {
    pub index: usize,
    pub dc: RawTable,
    pub ac: RawTable,
}

/// Real files have about ten.
const MAX_SCANS: usize = 200;

/// Tables in force at some point of the file.
#[derive(Default)]
struct Tables {
    quant: [Option<[u16; 64]>; 4],
    dc: [RawTable; 4],
    ac: [RawTable; 4],
    restart_interval: usize,
}

impl Tables {
    /// Takes in a segment of quantisation tables.
    fn add_quant(&mut self, mut rest: &[u8]) -> Option<()> {
        while let Some((&id, tail)) = rest.split_first() {
            let bytes = if id >> 4 == 0 { 1 } else { 2 };
            let (values, tail) = tail.split_at_checked(64 * bytes)?;
            let mut table = [0; 64];
            for (i, v) in values.chunks_exact(bytes).enumerate() {
                table[usize::from(NATURAL[i])] = v.iter().fold(0, |n, &b| n << 8 | u16::from(b));
            }
            *self.quant.get_mut(usize::from(id & 15))? = Some(table);
            rest = tail;
        }
        Some(())
    }

    /// Takes in a segment of Huffman tables.
    fn add_huffman(&mut self, mut rest: &[u8]) -> Option<()> {
        while let Some((&id, tail)) = rest.split_first() {
            let (counts, tail) = tail.split_at_checked(16)?;
            let total = counts.iter().map(|&n| usize::from(n)).sum();
            let (symbols, tail) = tail.split_at_checked(total)?;
            let tables = match id >> 4 {
                // DC symbols are sizes only.
                0 if symbols.iter().all(|&s| s < 16) => &mut self.dc,
                1 => &mut self.ac,
                _ => return None,
            };
            *tables.get_mut(usize::from(id & 15))? = Some([counts, symbols].concat());
            rest = tail;
        }
        Some(())
    }
}

/// The frame header.
struct Frame {
    width: usize,
    height: usize,
    progressive: bool,
    components: Vec<FrameComponent>,
}

struct FrameComponent {
    id: u8,
    h: usize,
    v: usize,
    /// Index of the quantisation table, and the table itself from the time of
    /// the first scan.
    quant_index: usize,
    quant: Option<[u16; 64]>,
    /// How many low bits each coefficient still lacks. `None` before its first
    /// scan.
    missing: [Option<u8>; 64],
}

impl Frame {
    fn new(segment: &[u8], progressive: bool) -> Option<Self> {
        let (&[precision, h1, h0, w1, w0, count], specs) = segment.split_first_chunk()?;
        let (height, width) = (u16::from_be_bytes([h1, h0]), u16::from_be_bytes([w1, w0]));
        let valid = precision == 8
            && width > 0
            && height > 0
            && matches!(count, 1 | 3)
            && specs.len() == usize::from(count) * 3;
        if !valid {
            return None;
        }
        let mut components: Vec<FrameComponent> = Vec::new();
        for spec in specs.chunks_exact(3) {
            let (h, v) = (usize::from(spec[1] >> 4), usize::from(spec[1] & 15));
            if !(1..=4).contains(&h)
                || !(1..=4).contains(&v)
                || components.iter().any(|c| c.id == spec[0])
            {
                return None;
            }
            components.push(FrameComponent {
                id: spec[0],
                // A lone component is stored block by block whatever it says here.
                h: if count == 1 { 1 } else { h },
                v: if count == 1 { 1 } else { v },
                quant_index: spec[2].into(),
                quant: None,
                missing: [None; 64],
            });
        }
        // The standard allows ten blocks per MCU, and `MARGIN` relies on it.
        let blocks: usize = components.iter().map(|c| c.h * c.v).sum();
        (blocks <= 10).then_some(Self {
            width: width.into(),
            height: height.into(),
            progressive,
            components,
        })
    }

    /// Reads a scan header. `None` unless the scan follows on from the earlier
    /// ones as the standard demands, which also limits how many there can be.
    fn scan(&mut self, segment: &[u8], tables: &Tables, start: u64) -> Option<ScanHeader> {
        let (&count, rest) = segment.split_first()?;
        let (selectors, rest) = rest.split_at_checked(usize::from(count) * 2)?;
        let &[first, last, precision] = rest else {
            return None;
        };
        let (high, low) = (precision >> 4, precision & 15);
        let valid = if self.progressive {
            (first == 0 && last == 0 || first > 0 && first <= last && last < 64 && count == 1)
                && low < 14
                && (high == 0 || high == low + 1)
        } else {
            (first, last, precision) == (0, 63, 0)
        };
        if !valid || count == 0 {
            return None;
        }
        let mut components = Vec::new();
        let mut previous = None;
        for selector in selectors.chunks_exact(2) {
            let index = self.components.iter().position(|c| c.id == selector[0])?;
            // They have to be in the same order as in the frame.
            if previous.is_some_and(|p| p >= index) {
                return None;
            }
            previous = Some(index);
            let component = &mut self.components[index];
            if component.quant.is_none() {
                component.quant = *tables.quant.get(component.quant_index)?;
                component.quant?;
            }
            for missing in &mut component.missing[usize::from(first)..=usize::from(last)] {
                if *missing != (high > 0).then_some(high) {
                    return None;
                }
                *missing = Some(low);
            }
            components.push(ScanComponent {
                index,
                dc: tables.dc.get(usize::from(selector[1] >> 4))?.clone(),
                ac: tables.ac.get(usize::from(selector[1] & 15))?.clone(),
            });
        }
        Some(ScanHeader {
            components,
            band: (first, last),
            high,
            low,
            restart_interval: tables.restart_interval,
            start,
        })
    }
}

impl Header {
    /// Reads the header, or returns `None` for a file this crate's decoders do
    /// not handle. That includes broken ones, so that `zune-jpeg` gets to judge
    /// them. For files with several scans this looks through the whole file.
    pub(crate) fn read(input: &mut (impl BufRead + Seek)) -> Result<Option<Self>> {
        match Self::parse(input) {
            Ok(header) => Ok(header),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    fn parse(input: &mut (impl BufRead + Seek)) -> io::Result<Option<Self>> {
        let mut tables = Tables::default();
        let mut frame: Option<Frame> = None;
        let mut scans: Vec<ScanHeader> = Vec::new();

        let mut soi = [0; 2];
        input.read_exact(&mut soi)?;
        loop {
            let marker = if scans.is_empty() {
                let mut marker = [0; 2];
                input.read_exact(&mut marker)?;
                while marker == [0xFF, 0xFF] {
                    input.read_exact(&mut marker[1..])?;
                }
                if marker[0] != 0xFF {
                    return Ok(None);
                }
                marker[1]
            } else {
                next_marker(input)?
            };
            if marker == 0xD9 {
                return Ok(frame.and_then(|f| Self::new(f, scans, true)));
            }
            let mut len = [0; 2];
            input.read_exact(&mut len)?;
            let Some(len) = usize::from(u16::from_be_bytes(len)).checked_sub(2) else {
                return Ok(None);
            };
            if matches!(marker, 0xE0..=0xEF | 0xFE) {
                input.seek(SeekFrom::Current(len as i64))?;
                continue;
            }
            let mut segment = vec![0; len];
            input.read_exact(&mut segment)?;
            let read = match (marker, &mut frame) {
                (0xDB, _) => tables.add_quant(&segment),
                (0xC4, _) => tables.add_huffman(&segment),
                (0xC0..=0xC2, None) => {
                    frame = Frame::new(&segment, marker == 0xC2);
                    frame.as_ref().map(|_| ())
                }
                (0xDD, _) if len == 2 => {
                    tables.restart_interval =
                        usize::from(u16::from_be_bytes([segment[0], segment[1]]));
                    Some(())
                }
                (0xDA, Some(frame)) if scans.len() < MAX_SCANS => {
                    let start = input.stream_position()?;
                    frame.scan(&segment, &tables, start).map(|s| scans.push(s))
                }
                _ => None,
            };
            if read.is_none() {
                return Ok(None);
            }
            // Once a baseline scan has everything, there is no need to look for more.
            if let (0xDA, Some(f), [scan]) = (marker, &frame, &scans[..]) {
                if !f.progressive && scan.components.len() == f.components.len() {
                    return Ok(frame.and_then(|f| Self::new(f, scans, false)));
                }
            }
        }
    }

    /// `None` if a component is missing, or a table is broken or missing.
    fn new(frame: Frame, scans: Vec<ScanHeader>, buffered: bool) -> Option<Self> {
        let mut components = Vec::new();
        for c in frame.components {
            c.missing[0]?;
            components.push(Component {
                h: c.h,
                v: c.v,
                quant: c.quant?,
            });
        }
        for scan in &scans {
            for c in &scan.components {
                if scan.band.0 == 0 && scan.high == 0 {
                    Huffman::new(&c.dc, false)?;
                }
                if scan.band.1 > 0 {
                    Huffman::new(&c.ac, false)?;
                }
            }
        }
        Some(Self {
            width: frame.width,
            height: frame.height,
            components,
            scans,
            buffered,
            progressive: frame.progressive,
        })
    }

    pub(crate) fn mcu_columns(&self) -> usize {
        self.width
            .div_ceil(8 * self.components.iter().map(|c| c.h).max().unwrap_or(1))
    }

    pub(crate) fn mcu_rows(&self) -> usize {
        self.height
            .div_ceil(8 * self.components.iter().map(|c| c.v).max().unwrap_or(1))
    }
}

/// Skips image data up to the next marker other than a restart.
fn next_marker(input: &mut impl BufRead) -> io::Result<u8> {
    loop {
        let data = input.fill_buf()?;
        if data.is_empty() {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let len = data.len();
        let Some(at) = memchr::memchr(0xFF, data) else {
            input.consume(len);
            continue;
        };
        input.consume(at + 1);
        let mut byte = [0xFF];
        while byte == [0xFF] {
            input.read_exact(&mut byte)?;
        }
        if !matches!(byte[0], 0 | 0xD0..=0xD7) {
            return Ok(byte[0]);
        }
    }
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
pub(crate) struct Bits {
    pub buffer: u64,
    pub count: u32,
    pos: usize,
}

impl Bits {
    /// Tops up to at least 56 bits. `None` past the end of `data`, which the
    /// margin rules out.
    #[inline(always)]
    pub(crate) fn refill(&mut self, data: &[u8]) -> Option<()> {
        let bytes = data.get(self.pos..)?.first_chunk::<8>()?;
        self.buffer |= u64::from_be_bytes(*bytes) >> self.count;
        self.pos += ((63 - self.count) >> 3) as usize;
        self.count |= 56;
        Some(())
    }

    #[inline(always)]
    pub(crate) fn skip(&mut self, n: u32) {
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

/// Reads the data of one scan, MCU by MCU.
pub(crate) struct Reader<R> {
    scan: Scan<R>,
    restart_interval: usize,
    until_restart: usize,
    next_restart: u8,
}

pub(crate) fn invalid_code() -> Error {
    Error::Decode("invalid code in image data".into())
}

impl<R: BufRead + Seek> Reader<R> {
    pub(crate) fn new(input: R) -> Self {
        Self {
            scan: Scan {
                input,
                data: vec![0; CAPACITY + MARGIN],
                end: 0,
                ended: false,
                marker: None,
                escape: false,
            },
            restart_interval: 0,
            until_restart: 0,
            next_restart: 0,
        }
    }

    /// Goes to the start of a scan. Any [`Bits`] have to start over too.
    pub(crate) fn start(&mut self, header: &ScanHeader) -> Result<()> {
        self.scan.input.seek(SeekFrom::Start(header.start))?;
        self.scan.end = 0;
        self.scan.ended = false;
        self.scan.marker = None;
        self.scan.escape = false;
        self.restart_interval = header.restart_interval;
        self.until_restart = header.restart_interval;
        self.next_restart = 0;
        Ok(())
    }

    /// Makes enough data available for the next MCU. Returns whether a restart
    /// came before it, which resets all predictions and runs.
    #[inline(always)]
    pub(crate) fn next_mcu(&mut self, bits: &mut Bits) -> Result<bool> {
        let mut restarted = false;
        if self.restart_interval > 0 {
            if self.until_restart == 0 {
                self.restart(bits)?;
                restarted = true;
            }
            self.until_restart -= 1;
        }
        if !self.scan.ended && self.scan.end - bits.pos < MARGIN {
            self.scan.fill(&mut bits.pos)?;
        }
        Ok(restarted)
    }

    #[inline(always)]
    pub(crate) fn data(&self) -> &[u8] {
        &self.scan.data
    }

    /// Fails if more bits were used than there are. The zeros after the end keep
    /// decoding safe, but are not data.
    #[inline(always)]
    pub(crate) fn check(&self, bits: &Bits) -> Result<()> {
        // Bits already loaded can lie before the start of the buffer.
        if self.scan.ended && bits.pos * 8 > self.scan.end * 8 + bits.count as usize {
            return Err(Error::Decode("unexpected end of image data".into()));
        }
        Ok(())
    }

    #[cold]
    fn restart(&mut self, bits: &mut Bits) -> Result<()> {
        self.check(bits)?;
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
        Ok(())
    }
}

/// One component of a running decode.
struct Plane {
    component: Component,
    dc: Huffman,
    ac: Huffman,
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
    reader: Reader<R>,
    bits: Bits,
    planes: Vec<Plane>,
    mcu_columns: usize,
    row: usize,
}

/// What a caller wants from one component.
pub(crate) struct Request {
    /// Side of a decoded block: 8 for full size, or 4, 2 or 1.
    pub size: usize,
    /// The samples that will be used, at that size.
    pub columns: Range<usize>,
    pub rows: Range<usize>,
}

impl Request {
    /// The wanted columns and rows of blocks.
    pub(crate) fn blocks(&self) -> (Range<usize>, Range<usize>) {
        let blocks = |r: &Range<usize>| r.start / self.size..r.end.div_ceil(self.size);
        (blocks(&self.columns), blocks(&self.rows))
    }
}

impl<R: BufRead + Seek> Decoder<R> {
    /// `header` must not be `buffered`.
    pub(crate) fn new(input: R, header: Header, requests: Vec<Request>) -> Result<Self> {
        let mut reader = Reader::new(input);
        let mcu_columns = header.mcu_columns();
        let scan = &header.scans[0];
        reader.start(scan)?;
        let mut planes = Vec::new();
        let components = header.components.into_iter().zip(&scan.components);
        for ((component, tables), request) in components.zip(requests) {
            let (columns, rows) = request.blocks();
            planes.push(Plane {
                size: request.size,
                stride: mcu_columns * component.h * request.size,
                columns,
                rows,
                prediction: 0,
                dc: Huffman::new(&tables.dc, false).ok_or_else(invalid_code)?,
                ac: Huffman::new(&tables.ac, true).ok_or_else(invalid_code)?,
                component,
            });
        }
        Ok(Self {
            planes,
            reader,
            bits: Bits::default(),
            mcu_columns,
            row: 0,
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
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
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
            if self.reader.next_mcu(&mut bits)? {
                self.planes.iter_mut().for_each(|p| p.prediction = 0);
            }
            let data = self.reader.data();
            for (plane, output) in self.planes.iter_mut().zip(outputs.iter_mut()) {
                let Component { h, v, .. } = plane.component;
                for y in 0..v {
                    let wanted = plane.rows.contains(&(self.row * v + y));
                    for x in 0..h {
                        block[..64].fill(0);
                        let last = decode_block(
                            &mut bits,
                            data,
                            (&plane.dc, &plane.ac),
                            &mut plane.prediction,
                            &mut block,
                        )
                        .ok_or_else(invalid_code)?;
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
            self.reader.check(&bits)?;
        }
        self.bits = bits;
        self.row += 1;
        Ok(())
    }
}

/// Reads one block of coefficients in natural order. Returns the zigzag
/// position of the last one, or `None` for an invalid code.
#[inline(always)]
pub(crate) fn decode_block(
    bits: &mut Bits,
    data: &[u8],
    (dc, ac): (&Huffman, &Huffman),
    prediction: &mut i32,
    block: &mut [i16; 128],
) -> Option<usize> {
    let mut b = *bits;
    b.refill(data)?;
    let entry = dc.lookup(b.buffer)?;
    *prediction = prediction.wrapping_add(value(b.buffer, entry));
    b.skip(entry & 255);
    block[0] = *prediction as i16;

    let mut position = 0;
    loop {
        // A code and its value take at most 31 bits.
        if b.count < 32 {
            b.refill(data)?;
        }
        let pair = ac.pairs[(b.buffer >> (64 - LOOKUP)) as usize];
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
            let entry = ac.lookup(b.buffer)?;
            position += distance(entry) as usize;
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
pub(crate) mod tests {
    use super::*;
    use crate::buffered;
    use crate::limits::{Budget, Limits};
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

    type NextRow<'a> = dyn FnMut(&mut [&mut [u8]]) -> Result<()> + 'a;

    /// Decodes everything at one block size, without the padding.
    /// Fails on a file that is left to `zune-jpeg`.
    fn planes(data: &[u8], size: usize) -> Result<Vec<Vec<u8>>> {
        let mut input = Cursor::new(data);
        let header = Header::read(&mut input)?.expect("a file for this decoder");
        let columns = header.mcu_columns();
        let mcu_rows = header.mcu_rows();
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
        let mut next_row: Box<NextRow> = if header.buffered {
            let mut budget = Budget::new(Limits::default());
            let mut decoder = buffered::Decoder::new(input, header, requests, false, &mut budget)?;
            Box::new(move |t| decoder.next_row(t))
        } else {
            let mut decoder = Decoder::new(input, header, requests)?;
            Box::new(move |t| decoder.next_row(t))
        };
        let mut strips: Vec<Vec<u8>> = shapes.iter().map(|&(w, h)| vec![0; w * h]).collect();
        let mut out = vec![Vec::new(); shapes.len()];
        for _ in 0..mcu_rows {
            let mut targets: Vec<&mut [u8]> = strips.iter_mut().map(|s| &mut s[..]).collect();
            next_row(&mut targets)?;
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

    fn encode_progressive(
        width: usize,
        height: usize,
        sampling: Option<SamplingFactor>,
        scans: u8,
        restart: u16,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        let mut encoder = Encoder::new(&mut out, 90);
        encoder.set_progressive_scans(scans);
        encoder.set_restart_interval(restart);
        let (color, channels) = match sampling {
            Some(sampling) => {
                encoder.set_sampling_factor(sampling);
                (ColorType::Rgb, 3)
            }
            None => (ColorType::Luma, 1),
        };
        let picture = picture(width, height, channels);
        encoder
            .encode(&picture, width as u16, height as u16, color)
            .unwrap();
        out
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
                        compare(&data);
                    }
                }
            }
        }
    }

    #[test]
    fn progressive_agrees_with_zune_jpeg() {
        use SamplingFactor::*;
        for sampling in [None, Some(F_1_1), Some(F_2_1), Some(F_1_2), Some(F_2_2)] {
            for (width, height) in [(17, 33), (200, 150)] {
                for (scans, restart) in [(2, 0), (4, 7), (9, 1)] {
                    compare(&encode_progressive(width, height, sampling, scans, restart));
                }
            }
        }
        // These also refine values in later scans.
        for data in crate::buffered::tests::files() {
            compare(&data);
        }
    }

    #[test]
    fn irregular_scans_are_refused() {
        let good = encode_progressive(64, 64, None, 4, 0);
        let read = |data: &[u8]| Header::read(&mut Cursor::new(data)).unwrap();
        assert!(read(&good).is_some());
        let starts: Vec<usize> = (0..good.len() - 1)
            .filter(|&i| good[i..i + 2] == [0xFF, 0xDA])
            .collect();
        // Without the end marker, or with a scan twice.
        assert!(read(&good[..good.len() - 2]).is_none());
        let twice = [&good[..starts[2]], &good[starts[1]..]].concat();
        assert!(read(&twice).is_none());
        // A refinement of something that was complete.
        let mut bad = good.clone();
        bad[starts[1] + 9] = 0x10;
        assert!(read(&bad).is_none());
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
