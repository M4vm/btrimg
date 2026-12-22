//! Decodes lossless WebP pictures row by row.
//!
//! Pixels are packed into numbers as alpha, red, green and blue, from the top.

use crate::limits::Budget;
use crate::{Error, Result};

fn damaged(what: &str) -> Error {
    Error::Decode(format!("damaged WebP: {what}"))
}

struct BitReader {
    data: Vec<u8>,
    pos: usize,
    value: u64,
    bits: u32,
}

impl BitReader {
    /// Makes at least 56 bits available. Zeros follow the end.
    #[inline(always)]
    fn fill(&mut self) {
        if let Some(bytes) = self.data.get(self.pos..self.pos + 8) {
            let bytes = u64::from_le_bytes(bytes.try_into().expect("eight bytes"));
            self.value |= bytes << self.bits;
            let taken = (63 - self.bits) / 8;
            self.pos += taken as usize;
            self.bits += taken * 8;
        } else {
            while self.bits < 56 {
                let byte = self.data.get(self.pos).copied().unwrap_or(0);
                self.value |= u64::from(byte) << self.bits;
                self.pos += 1;
                self.bits += 8;
            }
        }
    }

    /// Up to 56 bits have to be there.
    #[inline(always)]
    fn take(&mut self, n: u32) -> usize {
        let v = self.value & ((1 << n) - 1);
        self.value >>= n;
        self.bits -= n;
        v as usize
    }

    fn read(&mut self, n: u32) -> usize {
        self.fill();
        self.take(n)
    }

    fn check(&self) -> Result<()> {
        if self.pos * 8 - self.bits as usize > self.data.len() * 8 {
            return Err(damaged("the image data is cut off"));
        }
        Ok(())
    }
}

/// Codes of up to 15 bits, looked up by the next bits.
struct Code {
    /// The symbol above eight bits of length. Longer codes go through a second
    /// table: then this is where it starts and how many bits it takes.
    table: Vec<u32>,
    bits: u32,
}

const LINK: u32 = 0x80;
const DIRECT: u32 = 8;

impl Code {
    fn new(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u32; 16];
        for &l in lengths {
            counts[usize::from(l)] += 1;
        }
        counts[0] = 0;
        let used: u32 = counts.iter().sum();
        if used == 1 {
            // It is known without reading anything.
            let symbol = lengths.iter().position(|&l| l > 0).unwrap_or(0);
            return Ok(Self {
                table: vec![(symbol as u32) << 8],
                bits: 0,
            });
        }
        let filled: u32 = (1..16).map(|l| counts[l] << (15 - l)).sum();
        if filled != 1 << 15 {
            return Err(damaged("invalid codes"));
        }
        let longest = (1..16).rev().find(|&l| counts[l] > 0).unwrap_or(1) as u32;
        let bits = longest.min(DIRECT);
        let mut starts = [0u32; 16];
        for l in 1..15 {
            starts[l + 1] = (starts[l] + counts[l]) << 1;
        }
        // Each symbol with its code, which is stored from the top bit down.
        let codes = |mut next: [u32; 16]| {
            let used = lengths.iter().enumerate().filter(|(_, &l)| l > 0);
            used.map(move |(symbol, &l)| {
                let code = next[usize::from(l)];
                next[usize::from(l)] += 1;
                let l = u32::from(l);
                (symbol as u32, l, (code.reverse_bits() >> (32 - l)) as usize)
            })
        };
        let mut table = vec![0u32; 1 << bits];
        let direct = table.len();
        if longest > bits {
            for (_, l, code) in codes(starts).filter(|c| c.1 > bits) {
                let link = &mut table[code % direct];
                *link = (*link).max(l - bits);
            }
            let mut size = direct;
            for link in &mut table {
                if *link > 0 {
                    let more = *link;
                    *link = (size as u32) << 8 | LINK | more;
                    size += 1 << more;
                }
            }
            table.resize(size, 0);
        }
        for (symbol, l, code) in codes(starts) {
            let (start, end, code, l) = if l <= bits {
                (0, direct, code, l)
            } else {
                let link = table[code % direct];
                let start = (link >> 8) as usize;
                let size = 1 << (link & 15);
                (start, start + size, code >> bits, l - bits)
            };
            for entry in table[start..end].iter_mut().skip(code).step_by(1 << l) {
                *entry = symbol << 8 | l;
            }
        }
        Ok(Self { table, bits })
    }

    /// Takes up to 15 bits, which have to be there.
    #[inline(always)]
    fn read(&self, reader: &mut BitReader) -> usize {
        let mut entry = self.table[reader.value as usize & ((1 << self.bits) - 1)];
        if entry & LINK != 0 {
            reader.take(self.bits);
            let more = reader.value as usize & ((1 << (entry & 15)) - 1);
            entry = self.table[(entry >> 8) as usize + more];
        }
        reader.take(entry & 15);
        (entry >> 8) as usize
    }
}

fn read_code(reader: &mut BitReader, lengths: &mut [u8]) -> Result<Code> {
    lengths.fill(0);
    if reader.read(1) == 1 {
        // One or two symbols, spelled out.
        let two = reader.take(1) == 1;
        let bits = if reader.take(1) == 1 { 8 } else { 1 };
        let mut add = |symbol: usize| match lengths.get_mut(symbol) {
            Some(l) => {
                *l = 1;
                Ok(())
            }
            None => Err(damaged("invalid codes")),
        };
        add(reader.take(bits))?;
        if two {
            add(reader.take(8))?;
        }
        return Code::new(lengths);
    }
    const ORDER: [usize; 19] = [
        17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    ];
    let mut code_lengths = [0; 19];
    let count = reader.take(4) + 4;
    for &i in &ORDER[..count] {
        code_lengths[i] = reader.read(3) as u8;
    }
    let code = Code::new(&code_lengths)?;
    let mut left = usize::MAX;
    if reader.read(1) == 1 {
        let bits = 2 + 2 * reader.take(3) as u32;
        left = 2 + reader.take(bits);
        if left > lengths.len() {
            return Err(damaged("invalid codes"));
        }
    }
    let mut previous = 8;
    let mut at = 0;
    while at < lengths.len() && left > 0 {
        left -= 1;
        reader.fill();
        let (length, times) = match code.read(reader) {
            length @ 0..=15 => {
                if length != 0 {
                    previous = length as u8;
                }
                (length as u8, 1)
            }
            16 => (previous, 3 + reader.take(2)),
            17 => (0, 3 + reader.take(3)),
            _ => (0, 11 + reader.take(7)),
        };
        lengths
            .get_mut(at..at + times)
            .ok_or_else(|| damaged("invalid codes"))?
            .fill(length);
        at += times;
    }
    Code::new(lengths)
}

/// For green and lengths, red, blue, alpha and distances.
type Codes = [Code; 5];

/// Lengths and distances are stored as a class and some more bits.
#[inline(always)]
fn read_number(reader: &mut BitReader, class: usize) -> usize {
    if class < 4 {
        return class + 1;
    }
    let extra = (class as u32 - 2) >> 1;
    ((2 + (class & 1)) << extra) + reader.take(extra) + 1
}

/// Where short distances lead: rows up in the high half, and eight less the
/// columns to the left in the low one.
pub(super) const NEAR: [u8; 120] = [
    0x18, 0x07, 0x17, 0x19, 0x28, 0x06, 0x27, 0x29, 0x16, 0x1a, 0x26, 0x2a, 0x38, 0x05, 0x37, 0x39,
    0x15, 0x1b, 0x36, 0x3a, 0x25, 0x2b, 0x48, 0x04, 0x47, 0x49, 0x14, 0x1c, 0x35, 0x3b, 0x46, 0x4a,
    0x24, 0x2c, 0x58, 0x45, 0x4b, 0x34, 0x3c, 0x03, 0x57, 0x59, 0x13, 0x1d, 0x56, 0x5a, 0x23, 0x2d,
    0x44, 0x4c, 0x55, 0x5b, 0x33, 0x3d, 0x68, 0x02, 0x67, 0x69, 0x12, 0x1e, 0x66, 0x6a, 0x22, 0x2e,
    0x54, 0x5c, 0x43, 0x4d, 0x65, 0x6b, 0x32, 0x3e, 0x78, 0x01, 0x77, 0x79, 0x53, 0x5d, 0x11, 0x1f,
    0x64, 0x6c, 0x42, 0x4e, 0x76, 0x7a, 0x21, 0x2f, 0x75, 0x7b, 0x31, 0x3f, 0x63, 0x6d, 0x52, 0x5e,
    0x00, 0x74, 0x7c, 0x41, 0x4f, 0x10, 0x20, 0x62, 0x6e, 0x30, 0x73, 0x7d, 0x51, 0x5f, 0x40, 0x72,
    0x7e, 0x61, 0x6f, 0x50, 0x71, 0x7f, 0x60, 0x70,
];

#[inline(always)]
fn distance(class: usize, width: usize) -> usize {
    if class > 120 {
        return class - 120;
    }
    let near = usize::from(NEAR[class - 1]);
    // It can fall short of one in a very narrow picture.
    ((near >> 4) * width + 8).saturating_sub(near & 15).max(1)
}

/// The most that a distance can be.
const WINDOW: usize = 1 << 20;

/// Pixels as they are stored, before the transforms.
struct Stored {
    width: usize,
    /// Pixels to come after the current row, and in it.
    left: usize,
    /// Recently used colours, by a hash. Empty if there are none.
    cache: Vec<u32>,
    groups: Vec<Codes>,
    /// Which group to use for each square of the picture.
    group_map: Vec<u16>,
    group_bits: u32,
    y: usize,
    window: Vec<u32>,
    at: usize,
    /// The length and distance of a copy that goes on in the next row.
    copy: (usize, usize),
}

impl Stored {
    fn new(
        reader: &mut BitReader,
        (width, height): (usize, usize),
        whole: bool,
        budget: &mut Budget,
    ) -> Result<Self> {
        let mut cache_bits = 0;
        if reader.read(1) == 1 {
            cache_bits = reader.take(4);
            if !(1..=11).contains(&cache_bits) {
                return Err(damaged("invalid colour cache"));
            }
        }
        let cache = vec![0; if cache_bits > 0 { 1 << cache_bits } else { 0 }];
        let mut group_map = Vec::new();
        let mut group_bits = 0;
        if whole && reader.read(1) == 1 {
            group_bits = 2 + reader.take(3) as u32;
            let map = read_image(reader, blocks(width, height, group_bits), budget)?;
            budget.claim(&[map.len(), 2])?;
            group_map = map.iter().map(|p| (p >> 8) as u16).collect();
        }
        let count = group_map.iter().max().map_or(1, |&n| usize::from(n) + 1);
        let mut lengths = vec![0; 280 + cache.len()];
        let mut groups = Vec::new();
        for _ in 0..count {
            let mut read = |n: usize| {
                let code = read_code(reader, &mut lengths[..n])?;
                budget.claim(&[code.table.len() * 4 + 64])?;
                Ok::<Code, Error>(code)
            };
            let codes = [
                read(280 + cache.len())?,
                read(256)?,
                read(256)?,
                read(256)?,
                read(40)?,
            ];
            groups.push(codes);
            reader.check()?;
        }
        let window = (width * height).next_power_of_two().min(WINDOW);
        if whole {
            // The smaller images are finished before this.
            budget.claim(&[window, 4])?;
        }
        Ok(Self {
            width,
            left: width * height,
            cache,
            groups,
            group_map,
            group_bits,
            y: 0,
            window: vec![0; window],
            at: 0,
            copy: (0, 0),
        })
    }

    fn next_row(&mut self, reader: &mut BitReader, out: &mut [u32]) -> Result<()> {
        let mask = self.window.len() - 1;
        let hash_shift = 32 - self.cache.len().max(2).trailing_zeros();
        let slot = |p: u32| (p.wrapping_mul(0x1E35_A7BD) >> hash_shift) as usize;
        let across = blocks(self.width, 1, self.group_bits).0;
        let map = self.group_map.get((self.y >> self.group_bits) * across..);
        let group_mask = if self.group_map.is_empty() {
            usize::MAX
        } else {
            (1 << self.group_bits) - 1
        };
        let mut group = 0;
        let mut known = usize::MAX;
        let mut x = 0;
        while x < self.width {
            if self.copy.0 > 0 {
                let (length, distance) = self.copy;
                let n = length.min(self.width - x);
                for out in &mut out[x..x + n] {
                    let p = self.window[self.at.wrapping_sub(distance) & mask];
                    self.window[self.at & mask] = p;
                    self.at += 1;
                    if !self.cache.is_empty() {
                        self.cache[slot(p)] = p;
                    }
                    *out = p;
                }
                self.copy.0 -= n;
                x += n;
                continue;
            }
            if x & !group_mask != known {
                known = x & !group_mask;
                if group_mask != usize::MAX {
                    let map = map.expect("the map covers the picture");
                    group = usize::from(map[x >> self.group_bits]);
                }
            }
            let [green, red, blue, alpha, distances] = &self.groups[group];
            reader.fill();
            let symbol = green.read(reader);
            let p = if symbol < 256 {
                let r = red.read(reader) as u32;
                let b = blue.read(reader) as u32;
                reader.fill();
                let a = alpha.read(reader) as u32;
                a << 24 | r << 16 | (symbol as u32) << 8 | b
            } else if symbol < 280 {
                let length = read_number(reader, symbol - 256);
                let class = distances.read(reader);
                reader.fill();
                let distance = distance(read_number(reader, class), self.width);
                if distance > self.at || length > self.left - x {
                    return Err(damaged("a copy from outside the picture"));
                }
                self.copy = (length, distance);
                continue;
            } else {
                self.cache[symbol - 280]
            };
            if !self.cache.is_empty() {
                self.cache[slot(p)] = p;
            }
            self.window[self.at & mask] = p;
            self.at += 1;
            out[x] = p;
            x += 1;
        }
        self.left -= self.width;
        self.y += 1;
        reader.check()
    }
}

/// How many squares of a size cover a picture.
pub(super) fn blocks(width: usize, height: usize, bits: u32) -> (usize, usize) {
    (width.div_ceil(1 << bits), height.div_ceil(1 << bits))
}

/// One of the small images that say how to decode the large one.
fn read_image(
    reader: &mut BitReader,
    size: (usize, usize),
    budget: &mut Budget,
) -> Result<Vec<u32>> {
    budget.claim(&[size.0, size.1, 4])?;
    let mut stored = Stored::new(reader, size, false, budget)?;
    let mut out = vec![0; size.0 * size.1];
    for row in out.chunks_exact_mut(size.0) {
        stored.next_row(reader, row)?;
    }
    Ok(out)
}

enum Transform {
    /// Adds a guess from the pixels before, chosen for each square.
    Predict {
        bits: u32,
        modes: Vec<u32>,
        /// The row above, with one more pixel.
        above: Vec<u32>,
    },
    /// Adds a part of green to red and blue, and of red to blue.
    Colour {
        bits: u32,
        parts: Vec<u32>,
    },
    AddGreen,
    /// Looks up colours. Small tables pack several pixels into one.
    Palette {
        bits: u32,
        colours: Vec<u32>,
    },
}

/// Decodes a VP8L image.
pub(super) struct LosslessDecoder {
    reader: BitReader,
    /// In the order to undo them.
    transforms: Vec<Transform>,
    stored: Stored,
    y: usize,
    row: Vec<u32>,
}

/// Adds the channels, each on its own.
#[inline(always)]
fn add(a: u32, b: u32) -> u32 {
    let odd = (a & 0xFF00_FF00).wrapping_add(b & 0xFF00_FF00) & 0xFF00_FF00;
    let even = ((a & 0x00FF_00FF) + (b & 0x00FF_00FF)) & 0x00FF_00FF;
    odd | even
}

/// The mean of each channel, rounded down.
#[inline(always)]
fn mean(a: u32, b: u32) -> u32 {
    (((a ^ b) & 0xFEFE_FEFE) >> 1) + (a & b)
}

#[inline(always)]
fn each(f: impl Fn(usize) -> i32) -> u32 {
    let v: [u8; 4] = std::array::from_fn(|i| f(i).clamp(0, 255) as u8);
    u32::from_le_bytes(v)
}

#[inline(always)]
pub(super) fn guess(mode: u32, l: u32, t: u32, tr: u32, tl: u32) -> u32 {
    let channels = |p: u32| p.to_le_bytes().map(i32::from);
    match mode {
        1 => l,
        2 => t,
        3 => tr,
        4 => tl,
        5 => mean(mean(l, tr), t),
        6 => mean(l, tl),
        7 => mean(l, t),
        8 => mean(tl, t),
        9 => mean(t, tr),
        10 => mean(mean(l, tl), mean(t, tr)),
        11 => {
            let (l4, t4, tl4) = (channels(l), channels(t), channels(tl));
            let far = |a: [i32; 4]| (0..4).map(|i| (a[i] - tl4[i]).abs()).sum::<i32>();
            if far(l4) <= far(t4) {
                t
            } else {
                l
            }
        }
        12 => {
            let (l, t, tl) = (channels(l), channels(t), channels(tl));
            each(|i| l[i] + t[i] - tl[i])
        }
        13 => {
            let (m, tl) = (channels(mean(l, t)), channels(tl));
            each(|i| m[i] + (m[i] - tl[i]) / 2)
        }
        _ => 0xFF00_0000,
    }
}

/// Undoes one mode for `row[from..to]`.
#[inline(always)]
fn add_guesses(mode: u32, row: &mut [u32], above: &[u32], (from, to): (usize, usize)) {
    let mut left = row[from - 1];
    for x in from..to {
        left = add(
            row[x],
            guess(mode, left, above[x], above[x + 1], above[x - 1]),
        );
        row[x] = left;
    }
}

impl Transform {
    /// Changes a row in place. Its length is that of the final picture.
    fn undo(&mut self, y: usize, row: &mut [u32]) {
        match self {
            Transform::Predict { bits, modes, above } => {
                let width = row.len();
                if y == 0 {
                    row[0] = add(row[0], 0xFF00_0000);
                    for x in 1..width {
                        row[x] = add(row[x], row[x - 1]);
                    }
                } else {
                    row[0] = add(row[0], above[0]);
                    // The last pixel has none to its upper right and uses this.
                    above[width] = row[0];
                    let across = blocks(width, 1, *bits).0;
                    let modes = &modes[(y >> *bits) * across..][..across];
                    for (i, mode) in modes.iter().enumerate() {
                        let range = ((i << *bits).max(1), ((i + 1) << *bits).min(width));
                        if range.0 >= range.1 {
                            continue;
                        }
                        // A loop for each, so that none has to choose inside.
                        macro_rules! run {
                            ($($n:literal)*) => {
                                match mode >> 8 & 15 {
                                    $($n => add_guesses($n, row, above, range),)*
                                    _ => add_guesses(0, row, above, range),
                                }
                            };
                        }
                        run!(1 2 3 4 5 6 7 8 9 10 11 12 13);
                    }
                }
                above[..width].copy_from_slice(row);
            }
            Transform::Colour { bits, parts } => {
                let across = blocks(row.len(), 1, *bits).0;
                let parts = &parts[(y >> *bits) * across..];
                for (row, &part) in row.chunks_mut(1 << *bits).zip(parts) {
                    let part = part.to_le_bytes().map(|v| i32::from(v as i8));
                    for p in row {
                        let [b, g, r, a] = p.to_le_bytes();
                        let green = i32::from(g as i8);
                        let r = r.wrapping_add(((part[0] * green) >> 5) as u8);
                        let b = b
                            .wrapping_add(((part[1] * green) >> 5) as u8)
                            .wrapping_add(((part[2] * i32::from(r as i8)) >> 5) as u8);
                        *p = u32::from_le_bytes([b, g, r, a]);
                    }
                }
            }
            Transform::AddGreen => {
                for p in row {
                    let green = *p >> 8 & 0xFF;
                    *p = add(*p, green << 16 | green);
                }
            }
            Transform::Palette { bits, colours } => {
                let size = 8 >> *bits;
                let mask = (1 << size) - 1;
                // From the end, so that packed pixels are read before they are
                // replaced.
                for x in (0..row.len()).rev() {
                    let within = x & ((1 << *bits) - 1);
                    let packed = row[x >> *bits] >> 8 & 0xFF;
                    let i = packed >> (within * size) & mask;
                    row[x] = colours.get(i as usize).copied().unwrap_or(0);
                }
            }
        }
    }
}

impl LosslessDecoder {
    /// Bytes per column that a decoder needs, beside what it claims itself.
    pub(super) const MEMORY: usize = 16;

    /// `data` starts after the header with the size.
    pub(super) fn new(
        data: Vec<u8>,
        (width, height): (usize, usize),
        budget: &mut Budget,
    ) -> Result<Self> {
        let mut reader = BitReader {
            data,
            pos: 0,
            value: 0,
            bits: 0,
        };
        let mut transforms = Vec::new();
        let mut seen = [false; 4];
        let mut stored_width = width;
        while reader.read(1) == 1 {
            let kind = reader.take(2);
            if std::mem::replace(&mut seen[kind], true) {
                return Err(damaged("a transform is repeated"));
            }
            transforms.push(match kind {
                0 | 1 => {
                    let bits = 2 + reader.take(3) as u32;
                    let size = blocks(stored_width, height, bits);
                    let image = read_image(&mut reader, size, budget)?;
                    if kind == 0 {
                        Transform::Predict {
                            bits,
                            modes: image,
                            above: vec![0; stored_width + 1],
                        }
                    } else {
                        Transform::Colour { bits, parts: image }
                    }
                }
                2 => Transform::AddGreen,
                _ => {
                    let count = reader.take(8) + 1;
                    let mut colours = read_image(&mut reader, (count, 1), budget)?;
                    for i in 1..count {
                        colours[i] = add(colours[i], colours[i - 1]);
                    }
                    let bits = match count {
                        ..=2 => 3,
                        3..=4 => 2,
                        5..=16 => 1,
                        _ => 0,
                    };
                    stored_width = blocks(stored_width, 1, bits).0;
                    Transform::Palette { bits, colours }
                }
            });
        }
        transforms.reverse();
        let stored = Stored::new(&mut reader, (stored_width, height), true, budget)?;
        Ok(Self {
            reader,
            transforms,
            stored,
            y: 0,
            row: vec![0; width],
        })
    }

    /// The next row, as packed pixels.
    pub(super) fn next_row(&mut self) -> Result<&[u32]> {
        // Those after a palette work on fewer, packed pixels.
        let mut width = self.stored.width;
        self.stored
            .next_row(&mut self.reader, &mut self.row[..width])?;
        for transform in &mut self.transforms {
            if matches!(transform, Transform::Palette { .. }) {
                width = self.row.len();
            }
            transform.undo(self.y, &mut self.row[..width]);
        }
        self.y += 1;
        Ok(&self.row)
    }
}
