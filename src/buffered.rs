//! A decoder for JPEGs that need several scans to complete a row: progressive
//! files, and those with one scan per colour.
//!
//! The scans have to be combined in memory. To keep that small, only the
//! coefficients that the output size needs are stored. The rest matter only to
//! make sense of later scans, for which one bit each is enough: whether it is
//! zero. Scans that cannot make a difference are not read at all.

use std::io::{BufRead, Seek};
use std::ops::Range;

use crate::baseline::{
    decode_block, invalid_code, value, Bits, Header, Huffman, Reader, Request, ScanHeader, NATURAL,
};
use crate::idct::idct;
use crate::limits::Budget;
use crate::Result;

/// One component.
struct Plane {
    /// Blocks per MCU.
    h: usize,
    v: usize,
    quant: [u16; 64],
    /// Side of a decoded block: 8, 4, 2 or 1. `size * size` coefficients are kept.
    size: usize,
    /// Blocks per row including padding, and the part that is in the image. Scans
    /// with several components include the padding, others do not.
    stride: usize,
    inside: (usize, usize),
    /// Blocks that are wanted.
    columns: Range<usize>,
    rows: Range<usize>,
    /// The kept coefficients of each block, row by row.
    coefficients: Vec<i16>,
    /// Bit `i` is set if the coefficient at zigzag position `i` is not zero.
    nonzero: Vec<u64>,
    /// Bit `i` is set if the lowest bit of the coefficient at zigzag position `i`
    /// is left out. Zero if all that are kept are complete.
    approximate: u64,
}

pub(crate) struct Decoder<R> {
    /// Until the scans are read.
    source: Option<(Reader<R>, Vec<ScanHeader>)>,
    progressive: bool,
    planes: Vec<Plane>,
    mcus: (usize, usize),
    row: usize,
}

/// Zigzag position by row and column, for the reduced sizes.
const ZIGZAG: [[u8; 4]; 4] = [[0, 1, 5, 6], [2, 4, 7, 13], [3, 8, 12, 17], [9, 11, 18, 24]];

/// The coefficients from `first` to `last`.
fn band(first: u8, last: u8) -> u64 {
    u64::MAX << first & u64::MAX >> (63 - last)
}

/// Where to store each zigzag position when keeping the lowest `size` by `size`
/// coefficients. Those that are not kept get an index that is out of range.
fn slots(size: usize) -> [u8; 64] {
    std::array::from_fn(|i| {
        let (y, x) = (usize::from(NATURAL[i]) / 8, usize::from(NATURAL[i]) % 8);
        if x < size && y < size {
            (y * size + x) as u8
        } else {
            u8::MAX
        }
    })
}

/// The zigzag positions that have a slot.
fn kept_positions(size: usize) -> u64 {
    let slots = slots(size);
    (0..64)
        .filter(|&i| slots[i] != u8::MAX)
        .fold(0, |n, i| n | 1 << i)
}

/// Drops the scans that the wanted sizes do not need. With `approximate`, a
/// plane also goes without the scan that adds the lowest bit.
fn drop_scans(scans: &mut Vec<ScanHeader>, planes: &[Plane]) {
    let mut needed: Vec<u64> = planes.iter().map(|p| kept_positions(p.size)).collect();
    let mut keep: Vec<bool> = scans
        .iter()
        .rev()
        .map(|scan| {
            let band = band(scan.band.0, scan.band.1);
            let last_bit = scan.adds_last_ac_bit();
            let mut keep = false;
            for c in &scan.components {
                if band & needed[c.index] == 0 || last_bit && planes[c.index].approximate != 0 {
                    continue;
                }
                keep = true;
                // To read it, the earlier scans of the whole band are needed.
                if scan.high > 0 && scan.band.0 > 0 {
                    needed[c.index] |= band;
                }
            }
            keep
        })
        .collect();
    scans.retain(|_| keep.pop() == Some(true));
}

impl<R: BufRead + Seek> Decoder<R> {
    /// With `fast`, reduced sizes do not use the last bit of precision. What that
    /// costs is less than what storing the result as JPEG does.
    pub(crate) fn new(
        input: R,
        header: Header,
        requests: Vec<Request>,
        fast: bool,
        budget: &mut Budget,
    ) -> Result<Self> {
        let mcus = (header.mcu_columns(), header.mcu_rows());
        let max = |f: fn(&(usize, usize)) -> usize| {
            let factors = header.components.iter().map(|c| f(&(c.h, c.v)));
            factors.max().unwrap_or(1)
        };
        let (h_max, v_max) = (max(|f| f.0), max(|f| f.1));
        let mut planes = Vec::new();
        for (c, request) in header.components.iter().zip(requests) {
            let blocks = [mcus.0 * c.h, mcus.1 * c.v];
            let kept = request.size * request.size;
            budget.claim(&[blocks[0], blocks[1], kept * 2 + 8])?;
            let (columns, rows) = request.blocks();
            // The last bit has to come in a scan of its own to leave it out.
            let index = planes.len();
            let last_bits = header
                .scans
                .iter()
                .filter(|s| s.adds_last_ac_bit() && s.components.iter().any(|c| c.index == index))
                .fold(0, |n, s| n | band(s.band.0, s.band.1));
            let approximate = if fast && matches!(request.size, 2 | 4) {
                last_bits & kept_positions(request.size)
            } else {
                0
            };
            planes.push(Plane {
                h: c.h,
                v: c.v,
                quant: c.quant,
                size: request.size,
                stride: blocks[0],
                inside: (
                    (header.width * c.h).div_ceil(h_max * 8),
                    (header.height * c.v).div_ceil(v_max * 8),
                ),
                columns,
                rows,
                coefficients: vec![0; blocks[0] * blocks[1] * kept],
                nonzero: vec![0; blocks[0] * blocks[1]],
                approximate,
            });
        }
        let mut scans = header.scans;
        drop_scans(&mut scans, &planes);
        Ok(Self {
            source: Some((Reader::new(input), scans)),
            progressive: header.progressive,
            planes,
            mcus,
            row: 0,
        })
    }

    /// Decodes the next MCU row into one buffer per component, each `size`
    /// samples per block. The first call reads the whole file.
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
        if let Some((mut reader, scans)) = self.source.take() {
            for scan in &scans {
                reader.start(scan)?;
                self.read_scan(&mut reader, scan)?;
            }
        }
        for (plane, output) in self.planes.iter().zip(outputs) {
            let size = plane.size;
            for y in 0..plane.v {
                let row = self.row * plane.v + y;
                if !plane.rows.contains(&row) {
                    continue;
                }
                for x in plane.columns.clone() {
                    let (block, last) = plane.block(row * plane.stride + x);
                    // Approximate blocks are already multiplied out.
                    let quant = if plane.approximate != 0 {
                        &[1; 64]
                    } else {
                        &plane.quant
                    };
                    let stride = plane.stride * size;
                    let out = &mut output[(y * stride) * size + x * size..];
                    idct::<V3>(&block, quant, last, size, out, stride);
                }
            }
        }
        self.row += 1;
        Ok(())
    }

    #[inline(always)]
    fn read_scan(&mut self, reader: &mut Reader<R>, scan: &ScanHeader) -> Result<()> {
        if !self.progressive {
            self.read_sequential(reader, scan)
        } else if scan.band.0 == 0 {
            self.read_dc(reader, scan)
        } else {
            let plane = &mut self.planes[scan.components[0].index];
            let band = Band::new(scan, plane.size)?;
            // Known sizes make for better code.
            match (plane.size, scan.high) {
                (8, 0) => read_blocks::<64, R>(plane, reader, First(band)),
                (4, 0) => read_blocks::<16, R>(plane, reader, First(band)),
                (_, 0) => read_blocks::<4, R>(plane, reader, First(band)),
                (8, _) => read_blocks::<64, R>(plane, reader, Again::new(band)),
                (4, _) => read_blocks::<16, R>(plane, reader, Again::new(band)),
                (_, _) => read_blocks::<4, R>(plane, reader, Again::new(band)),
            }
        }
    }

    /// Calls `f` for each block of a scan in order, with its component's place in
    /// the scan and the index of the block. The last argument is set for the
    /// first block after a restart.
    #[inline(always)]
    fn for_each_block(
        &mut self,
        reader: &mut Reader<R>,
        scan: &ScanHeader,
        mut f: impl FnMut(&mut Bits, &[u8], &mut Plane, usize, usize, bool) -> Option<()>,
    ) -> Result<()> {
        let mut bits = Bits::default();
        if let [c] = &scan.components[..] {
            let plane = &mut self.planes[c.index];
            for y in 0..plane.inside.1 {
                for x in 0..plane.inside.0 {
                    let restarted = reader.next_mcu(&mut bits)?;
                    let index = y * plane.stride + x;
                    f(&mut bits, reader.data(), plane, 0, index, restarted)
                        .ok_or_else(invalid_code)?;
                }
                reader.check(&bits)?;
            }
            return Ok(());
        }
        for mcu_y in 0..self.mcus.1 {
            for mcu_x in 0..self.mcus.0 {
                let mut restarted = reader.next_mcu(&mut bits)?;
                for (i, c) in scan.components.iter().enumerate() {
                    let plane = &mut self.planes[c.index];
                    for y in 0..plane.v {
                        for x in 0..plane.h {
                            let row = mcu_y * plane.v + y;
                            let index = row * plane.stride + mcu_x * plane.h + x;
                            f(&mut bits, reader.data(), plane, i, index, restarted)
                                .ok_or_else(invalid_code)?;
                            restarted = false;
                        }
                    }
                }
            }
            reader.check(&bits)?;
        }
        Ok(())
    }

    /// The average colour of each block, or one more bit of it.
    #[inline(always)]
    fn read_dc(&mut self, reader: &mut Reader<R>, scan: &ScanHeader) -> Result<()> {
        let low = scan.low;
        if scan.high > 0 {
            return self.for_each_block(reader, scan, |bits, data, plane, _, index, _| {
                if bits.count == 0 {
                    bits.refill(data)?;
                }
                let bit = (bits.buffer >> 63) as i16;
                bits.skip(1);
                plane.coefficients[index * plane.size * plane.size] |= bit << low;
                Some(())
            });
        }
        let mut tables = Vec::new();
        for c in &scan.components {
            tables.push(Huffman::new(&c.dc, false).ok_or_else(invalid_code)?);
        }
        let mut predictions = [0i32; 3];
        self.for_each_block(reader, scan, |bits, data, plane, i, index, restarted| {
            if restarted {
                predictions = [0; 3];
            }
            bits.refill(data)?;
            let entry = tables[i].lookup(bits.buffer)?;
            predictions[i] = predictions[i].wrapping_add(value(bits.buffer, entry));
            bits.skip(entry & 255);
            plane.coefficients[index * plane.size * plane.size] = (predictions[i] << low) as i16;
            Some(())
        })
    }

    /// Complete blocks, as in a baseline file.
    #[inline(always)]
    fn read_sequential(&mut self, reader: &mut Reader<R>, scan: &ScanHeader) -> Result<()> {
        let mut tables = Vec::new();
        for c in &scan.components {
            let table = |t, pairs| Huffman::new(t, pairs).ok_or_else(invalid_code);
            tables.push((table(&c.dc, false)?, table(&c.ac, true)?));
        }
        let mut predictions = [0i32; 3];
        let mut block = [0i16; 128];
        self.for_each_block(reader, scan, |bits, data, plane, i, index, restarted| {
            if restarted {
                predictions = [0; 3];
            }
            block[..64].fill(0);
            let (dc, ac) = &tables[i];
            let last = decode_block(bits, data, (dc, ac), &mut predictions[i], &mut block)?;
            let size = plane.size;
            let kept = &mut plane.coefficients[index * size * size..][..size * size];
            for (kept, row) in kept.chunks_exact_mut(size).zip(block.chunks_exact(8)) {
                kept.copy_from_slice(&row[..size]);
            }
            // Enough for `Plane::block`, and no scan adds to it.
            plane.nonzero[index] = 1 << last.min(63);
            Some(())
        })
    }
}

impl Plane {
    /// The coefficients of a block in natural order, and the position of the last
    /// one or later.
    #[inline(always)]
    fn block(&self, index: usize) -> ([i16; 64], usize) {
        let size = self.size;
        let mut block = [0; 64];
        let kept = &self.coefficients[index * size * size..][..size * size];
        for (row, kept) in block.chunks_exact_mut(8).zip(kept.chunks_exact(size)) {
            row[..size].copy_from_slice(kept);
        }
        if self.approximate != 0 {
            let quants = self.quant.chunks_exact(8).zip(&ZIGZAG);
            for (row, (quants, positions)) in block.chunks_exact_mut(8).zip(quants).take(size) {
                let values = row[..size].iter_mut().zip(quants).zip(positions);
                for ((v, &quant), &position) in values {
                    let (value, quant) = (i32::from(*v), i32::from(quant));
                    // A missing bit would make the value larger, or not. Assume
                    // half.
                    let missing = (self.approximate >> position & 1) as i32;
                    *v = (value * quant + value.signum() * quant / 2 * missing) as i16;
                }
            }
        }
        let last = 63 - (self.nonzero[index] | 1).leading_zeros() as usize;
        (block, last)
    }
}

/// The next `n` bits, up to 32 of them. They have to be loaded.
#[inline(always)]
fn take(bits: &mut Bits, n: u32) -> u64 {
    let v = (bits.buffer >> 1) >> (63 - n);
    bits.skip(n);
    v
}

/// Makes sure of 32 bits.
#[inline(always)]
fn load(bits: &mut Bits, data: &[u8]) -> Option<()> {
    if bits.count < 32 {
        bits.refill(data)?;
    }
    Some(())
}

/// How to read a block of a scan of one component.
///
/// A trait rather than closures, as those cannot be forced inline. Left on their
/// own they are compiled without the CPU features of the caller, and are far
/// slower.
trait ReadBlock<const N: usize> {
    /// Forgets everything carried over from the previous block.
    fn restart(&mut self);

    /// Gets the kept coefficients of the block and its non-zero bits. `None` for
    /// an invalid code.
    fn read(
        &mut self,
        bits: &mut Bits,
        data: &[u8],
        block: &mut [i16; N],
        nonzero: &mut u64,
    ) -> Option<()>;
}

#[inline(always)]
fn read_blocks<const N: usize, R: BufRead + Seek>(
    plane: &mut Plane,
    reader: &mut Reader<R>,
    mut f: impl ReadBlock<N>,
) -> Result<()> {
    let mut bits = Bits::default();
    let coefficients = plane.coefficients.as_chunks_mut::<N>().0;
    let rows = coefficients
        .chunks_exact_mut(plane.stride)
        .zip(plane.nonzero.chunks_exact_mut(plane.stride));
    for (coefficients, nonzero) in rows.take(plane.inside.1) {
        let blocks = coefficients.iter_mut().zip(nonzero).take(plane.inside.0);
        for (block, nonzero) in blocks {
            if reader.next_mcu(&mut bits)? {
                f.restart();
            }
            f.read(&mut bits, reader.data(), block, nonzero)
                .ok_or_else(invalid_code)?;
        }
        reader.check(&bits)?;
    }
    Ok(())
}

/// How many further blocks an end-of-block code covers. Its extra bits have to be
/// loaded.
#[inline(always)]
fn read_run(bits: &mut Bits, run: u32) -> u32 {
    (1 << run) - 1 + take(bits, run) as u32
}

/// What a scan of AC coefficients needs to know.
struct Band {
    table: Huffman,
    slots: [u8; 64],
    first: u32,
    last: u32,
    low: u8,
    /// Blocks that are left without codes.
    empty: u32,
}

impl Band {
    fn new(scan: &ScanHeader, size: usize) -> Result<Self> {
        Ok(Self {
            table: Huffman::new(&scan.components[0].ac, false).ok_or_else(invalid_code)?,
            slots: slots(size),
            first: scan.band.0.into(),
            last: scan.band.1.into(),
            low: scan.low,
            empty: 0,
        })
    }
}

/// The first scan of a band of coefficients.
struct First(Band);

impl<const N: usize> ReadBlock<N> for First {
    #[inline(always)]
    fn restart(&mut self) {
        self.0.empty = 0;
    }

    #[inline(always)]
    fn read(
        &mut self,
        bits: &mut Bits,
        data: &[u8],
        block: &mut [i16; N],
        nonzero: &mut u64,
    ) -> Option<()> {
        let band = &mut self.0;
        if band.empty > 0 {
            band.empty -= 1;
            return Some(());
        }
        let mut position = band.first;
        while position <= band.last {
            // A code and its value take at most 31 bits.
            load(bits, data)?;
            let entry = band.table.lookup(bits.buffer)?;
            let (size, run) = (entry >> 13 & 15, entry >> 24);
            if size == 0 {
                bits.skip(entry & 255);
                if run < 15 {
                    band.empty = read_run(bits, run);
                    break;
                }
                position += 16;
                continue;
            }
            position += run;
            if position > band.last {
                return None;
            }
            *nonzero |= 1 << position;
            if let Some(v) = block.get_mut(usize::from(band.slots[position as usize & 63])) {
                *v = (value(bits.buffer, entry) << band.low) as i16;
            }
            bits.skip(entry & 255);
            position += 1;
        }
        Some(())
    }
}

/// One more bit for a band of coefficients. Those that are not zero get a bit
/// each. Codes in between make others non-zero.
///
/// Knowing which are zero lets it read the bits for many coefficients at once.
struct Again {
    band: Band,
    /// All positions of the band, and those with a slot.
    all: u64,
    kept: u64,
}

impl Again {
    fn new(band: Band) -> Self {
        let kept = (0..64).filter(|&i| band.slots[i] != u8::MAX);
        Self {
            all: self::band(band.first as u8, band.last as u8),
            kept: kept.fold(0, |n, i| n | 1 << i),
            band,
        }
    }

    /// Reads a bit for each coefficient in `which`, lowest first.
    #[inline(always)]
    fn correct<const N: usize>(
        &self,
        bits: &mut Bits,
        data: &[u8],
        block: &mut [i16; N],
        which: u64,
    ) -> Option<()> {
        let count = which.count_ones();
        load(bits, data)?;
        let mut read = 0;
        if count > 32 {
            read = take(bits, count - 32) << 32;
            bits.refill(data)?;
        }
        read |= take(bits, count.min(32));
        let one = 1i16 << self.band.low;
        let mut left = which & self.kept;
        while left != 0 {
            let lowest = left & left.wrapping_neg();
            let before = (which & (lowest - 1)).count_ones();
            let bit = (read >> (count - 1 - before) & 1) as i16;
            let slot = usize::from(self.band.slots[left.trailing_zeros() as usize & 63]);
            if let Some(v) = block.get_mut(slot) {
                // Away from zero.
                let sign = *v >> 15;
                *v = v.wrapping_add(((one ^ sign) - sign) & -bit);
            }
            left ^= lowest;
        }
        Some(())
    }
}

impl<const N: usize> ReadBlock<N> for Again {
    #[inline(always)]
    fn restart(&mut self) {
        self.band.empty = 0;
    }

    #[inline(always)]
    fn read(
        &mut self,
        bits: &mut Bits,
        data: &[u8],
        block: &mut [i16; N],
        nonzero: &mut u64,
    ) -> Option<()> {
        let old = *nonzero & self.all;
        if self.band.empty > 0 {
            self.band.empty -= 1;
            return self.correct(bits, data, block, old);
        }
        let one = 1i16 << self.band.low;
        // Positions that are still to come.
        let mut ahead = self.all;
        loop {
            load(bits, data)?;
            let entry = self.band.table.lookup(bits.buffer)?;
            let (size, run) = (entry >> 13 & 15, entry >> 24);
            bits.skip(entry >> 8 & 31);
            if size == 0 && run < 15 {
                self.band.empty = read_run(bits, run);
                return self.correct(bits, data, block, old & ahead);
            }
            if size > 1 {
                return None;
            }
            let new = if take(bits, size) == 1 { one } else { -one };
            // Skip as many zeros as the run says, and stop at the next.
            let mut zeros = ahead & !old;
            for _ in 0..run {
                zeros &= zeros.wrapping_sub(1);
            }
            let target = zeros & zeros.wrapping_neg();
            // All that are left, if there is no such zero.
            self.correct(bits, data, block, old & ahead & target.wrapping_sub(1))?;
            if size == 1 {
                if target == 0 {
                    return None;
                }
                *nonzero |= target;
                let slot = self.band.slots[target.trailing_zeros() as usize & 63];
                if let Some(v) = block.get_mut(usize::from(slot)) {
                    *v = new;
                }
            }
            if target == 0 || target >> self.band.last != 0 {
                return Some(());
            }
            ahead &= !(target | (target - 1));
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::limits::Limits;
    use std::io::Cursor;

    /// Progressive files from libjpeg-turbo and mozjpeg.
    pub(crate) fn files() -> Vec<Vec<u8>> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");
        let mut files = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "jpg") {
                files.push(std::fs::read(path).unwrap());
            }
        }
        assert!(files.len() >= 10);
        files
    }

    /// A decoder that has read its scans, and how many of them there were.
    fn read(data: &[u8], size: usize, fast: bool) -> Result<(Decoder<Cursor<&[u8]>>, usize)> {
        let mut input = Cursor::new(data);
        let header = Header::read(&mut input)?.expect("a file for this decoder");
        let requests = header.components.iter().map(|_| Request {
            size,
            columns: 0..usize::MAX / 2,
            rows: 0..0,
        });
        let requests = requests.collect();
        let mut budget = Budget::new(Limits::default());
        let mut decoder = Decoder::new(input, header, requests, fast, &mut budget)?;
        let scans = decoder.source.as_ref().map_or(0, |(_, scans)| scans.len());
        // No rows are wanted, so none are written.
        let mut nothing: [&mut [u8]; 3] = [&mut [], &mut [], &mut []];
        decoder.next_row(&mut nothing)?;
        Ok((decoder, scans))
    }

    #[test]
    fn leaving_things_out_does_not_change_the_rest() {
        for data in files() {
            let (full, all) = read(&data, 8, false).unwrap();
            for size in [1, 2, 4] {
                let (small, scans) = read(&data, size, false).unwrap();
                assert!(scans <= all);
                if size == 1 {
                    // Only the scans of average colours.
                    assert!(scans <= 2 && scans < all);
                }
                for (full, small) in full.planes.iter().zip(&small.planes) {
                    for i in 0..full.nonzero.len() {
                        let (mut want, _) = full.block(i);
                        for (j, v) in want.iter_mut().enumerate() {
                            if j / 8 >= size || j % 8 >= size {
                                *v = 0;
                            }
                        }
                        assert_eq!(small.block(i).0, want);
                    }
                }
            }
        }
    }

    #[test]
    fn without_the_last_bit_values_are_close() {
        let mut tried = 0;
        for data in files() {
            let (exact, all) = read(&data, 2, false).unwrap();
            let (fast, scans) = read(&data, 2, true).unwrap();
            // The mozjpeg file has complete values from the start.
            if scans == all {
                continue;
            }
            tried += 1;
            for (exact, fast) in exact.planes.iter().zip(&fast.planes) {
                assert!(fast.approximate != 0);
                for i in 0..exact.nonzero.len() {
                    let (want, got) = (exact.block(i).0, fast.block(i).0);
                    for j in 0..64 {
                        let quant = i32::from(exact.quant[j]);
                        let error = i32::from(got[j]) - i32::from(want[j]) * quant;
                        assert!(error.abs() <= quant, "{j}: {} vs {}", got[j], want[j]);
                    }
                }
            }
        }
        assert!(tried >= 9);
    }

    #[test]
    fn only_values_that_lack_a_bit_are_estimated() {
        // Zigzag 1 and 2 are the neighbours of the average, 4 is diagonal to it.
        let plane = Plane {
            h: 1,
            v: 1,
            quant: [10; 64],
            size: 2,
            stride: 1,
            inside: (1, 1),
            columns: 0..1,
            rows: 0..1,
            coefficients: vec![3, 4, -4, 6],
            nonzero: vec![0b10110],
            approximate: band(2, 63),
        };
        let block = plane.block(0).0;
        assert_eq!([block[0], block[1], block[8], block[9]], [30, 40, -45, 65]);
    }

    #[test]
    fn damage_is_never_a_panic() {
        let mut state = 7u32;
        let mut random = |n: usize| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as usize % n
        };
        let mut read_some = 0;
        for data in files() {
            for _ in 0..200 {
                let mut bad = data.clone();
                for _ in 0..3 {
                    let i = bad.len() / 4 + random(bad.len() * 3 / 4);
                    bad[i] = random(256) as u8;
                }
                if matches!(Header::read(&mut Cursor::new(&bad[..])), Ok(Some(_))) {
                    for size in [1, 2, 4, 8] {
                        read_some += usize::from(read(&bad, size, size == 2).is_ok());
                    }
                }
            }
        }
        assert!(read_some > 100);
    }
}
