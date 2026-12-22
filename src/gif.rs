//! Reading and writing GIF, with all frames or just the first.

use std::io::{self, BufRead, Read, Seek, SeekFrom, Write};

use crate::animation::{Canvas, CanvasSource, Frames, Rect};
use crate::limits::Budget;
use crate::palette::{Histogram, Mapper};
use crate::row::PixelFormat;
use crate::{Error, Result};

fn damaged(what: &str) -> Error {
    Error::Decode(format!("damaged GIF: {what}"))
}

/// Codes have at most 12 bits.
const MAX_CODES: usize = 1 << 12;

fn read<const N: usize>(input: &mut impl Read) -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn number(low: u8, high: u8) -> usize {
    usize::from(u16::from_le_bytes([low, high]))
}

/// Skips blocks of data up to the empty one at the end.
fn skip_blocks(input: &mut (impl Read + Seek)) -> io::Result<()> {
    loop {
        let [len] = read(input)?;
        if len == 0 {
            return Ok(());
        }
        input.seek(SeekFrom::Current(len.into()))?;
    }
}

fn read_colours(input: &mut impl Read, flags: u8) -> io::Result<Option<Vec<[u8; 3]>>> {
    if flags & 0x80 == 0 {
        return Ok(None);
    }
    let mut colours = vec![[0; 3]; 2 << (flags & 7)];
    input.read_exact(colours.as_flattened_mut())?;
    Ok(Some(colours))
}

/// What comes before the pixels of a frame.
#[derive(Clone, Copy, Debug, Default)]
struct Control {
    /// What to do with the frame when it is over.
    disposal: u8,
    /// In hundredths of a second.
    delay: u16,
    transparent: Option<u8>,
}

#[derive(Clone, Copy, Debug)]
struct Frame {
    control: Control,
    rect: Rect,
    flags: u8,
}

/// The parts that matter here.
enum Block {
    Frame(Frame),
    /// How often to repeat, 0 for always.
    Loops(u16),
}

/// Goes through the file up to the next frame. It is then at its colours.
/// `None` at the end, or where no more blocks can be made out after a frame.
fn next_block(
    input: &mut (impl BufRead + Seek),
    control: &mut Control,
) -> io::Result<Option<Block>> {
    loop {
        match read(input)? {
            [0x21] => match read(input)? {
                [0xF9] => {
                    let [len] = read(input)?;
                    if len == 4 {
                        let [flags, a, b, index] = read(input)?;
                        *control = Control {
                            disposal: flags >> 2 & 7,
                            delay: u16::from_le_bytes([a, b]),
                            transparent: (flags & 1 == 1).then_some(index),
                        };
                    } else {
                        input.seek(SeekFrom::Current(len.into()))?;
                    }
                    if len > 0 {
                        skip_blocks(input)?;
                    }
                }
                [0xFF] => {
                    let [len] = read(input)?;
                    let mut name = Vec::new();
                    input.by_ref().take(len.into()).read_to_end(&mut name)?;
                    if len == 0 {
                        continue;
                    }
                    if name == b"NETSCAPE2.0" || name == b"ANIMEXTS1.0" {
                        let [len] = read(input)?;
                        if len == 3 {
                            let [kind, a, b] = read(input)?;
                            skip_blocks(input)?;
                            if kind & 7 == 1 {
                                return Ok(Some(Block::Loops(u16::from_le_bytes([a, b]))));
                            }
                            continue;
                        }
                        input.seek(SeekFrom::Current(len.into()))?;
                        if len == 0 {
                            continue;
                        }
                    }
                    skip_blocks(input)?;
                }
                _ => skip_blocks(input)?,
            },
            [0x2C] => {
                let [x0, x1, y0, y1, w0, w1, h0, h1, flags] = read(input)?;
                let frame = Frame {
                    control: std::mem::take(control),
                    rect: Rect {
                        x: number(x0, x1),
                        y: number(y0, y1),
                        width: number(w0, w1),
                        height: number(h0, h1),
                    },
                    flags,
                };
                return Ok(Some(Block::Frame(frame)));
            }
            // Some programs leave a few empty bytes between the blocks.
            [0] => {}
            _ => return Ok(None),
        }
    }
}

/// What a file says before any pixels are decoded.
#[derive(Clone, Debug)]
pub(crate) struct Header {
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    /// How many pixels have to be decoded for the first frame, and for all. Frames can
    /// be larger than the picture.
    pub pixels: (u64, u64),
    /// Whether the first frame leaves something empty.
    pub transparent: bool,
    /// How often it is shown in all, 0 for always.
    pub plays: u32,
    colours: Option<Vec<[u8; 3]>>,
    /// Where the blocks start.
    start: u64,
}

impl Header {
    pub(crate) fn read(input: &mut (impl BufRead + Seek)) -> Result<Self> {
        input.seek(SeekFrom::Start(6))?;
        let cut_off = |_| damaged("the header is cut off");
        let [w0, w1, h0, h1, flags, _, _] = read(input).map_err(cut_off)?;
        let colours = read_colours(input, flags).map_err(cut_off)?;
        let mut header = Self {
            width: number(w0, w1),
            height: number(h0, h1),
            frames: 0,
            pixels: (0, 0),
            transparent: false,
            plays: 1,
            colours,
            start: input.stream_position()?,
        };
        if header.width == 0 || header.height == 0 {
            return Err(Error::Decode("image has a zero dimension".into()));
        }
        let mut control = Control::default();
        loop {
            match next_block(input, &mut control) {
                Ok(Some(Block::Loops(0))) => header.plays = 0,
                Ok(Some(Block::Loops(n))) => header.plays = u32::from(n) + 1,
                Ok(Some(Block::Frame(frame))) => {
                    let area = |w: usize, h: usize| w as u64 * h as u64;
                    let pixels = area(header.width, header.height)
                        .max(area(frame.rect.width, frame.rect.height));
                    header.pixels.1 += pixels;
                    if header.frames == 0 {
                        header.pixels.0 = pixels;
                        let whole = Rect {
                            x: 0,
                            y: 0,
                            width: header.width,
                            height: header.height,
                        };
                        header.transparent = frame.control.transparent.is_some()
                            || frame.rect.within(whole.width, whole.height) != whole;
                    }
                    header.frames += 1;
                    if skip_frame(input, frame.flags).is_err() {
                        break;
                    }
                }
                Ok(None) => break,
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e.into()),
            }
        }
        if header.frames == 0 {
            return Err(damaged("there is no picture in it"));
        }
        Ok(header)
    }
}

fn skip_frame(input: &mut (impl BufRead + Seek), flags: u8) -> io::Result<()> {
    read_colours(input, flags)?;
    let [_] = read(input)?;
    skip_blocks(input)
}

/// Decodes the frames one after the other.
pub(crate) struct GifFrames<R> {
    input: R,
    header: Header,
    canvas: Canvas,
    control: Control,
    /// What has to happen before the next frame.
    dispose: Option<(Rect, Disposal)>,
    codes: Box<Codes>,
}

enum Disposal {
    Clear,
    /// Put these pixels back.
    Restore(Vec<u8>),
}

/// Bytes per pixel of the canvas: the canvas, and what a frame can cover.
pub(crate) const MEMORY: usize = 8;

impl<R: BufRead + Seek> GifFrames<R> {
    /// `all` is whether more than the first frame will be needed.
    pub(crate) fn new(mut input: R, all: bool, budget: &mut Budget) -> Result<Self> {
        let header = Header::read(&mut input)?;
        budget.check_size(header.width, header.height)?;
        budget.check_pixels(if all {
            header.pixels.1
        } else {
            header.pixels.0
        })?;
        budget.claim(&[header.width, header.height, MEMORY])?;
        input.seek(SeekFrom::Start(header.start))?;
        Ok(Self {
            input,
            canvas: Canvas::new(header.width, header.height),
            header,
            control: Control::default(),
            dispose: None,
            codes: Codes::new(),
        })
    }

    /// The first frame, whole.
    pub(crate) fn first(mut self) -> Result<CanvasSource> {
        if self.next_frame()?.is_none() {
            return Err(damaged("there is no picture in it"));
        }
        Ok(CanvasSource::new(self.canvas, self.header.transparent))
    }

    pub(crate) fn header(&self) -> &Header {
        &self.header
    }

    fn draw(&mut self, frame: Frame) -> Result<()> {
        let own = read_colours(&mut self.input, frame.flags)?;
        let colours = own.as_ref().or(self.header.colours.as_ref());
        let colours = colours.ok_or_else(|| damaged("a frame has no colours"))?;
        let Rect {
            x,
            y,
            width,
            height,
        } = frame.rect;
        let seen = frame.rect.within(self.header.width, self.header.height);
        let transparent = frame.control.transparent;
        // Every eighth row first, then those between.
        let order: &[(usize, usize)] = if frame.flags & 0x40 != 0 {
            &[(0, 8), (4, 8), (2, 4), (1, 2)]
        } else {
            &[(0, 1)]
        };
        let mut rows = order
            .iter()
            .flat_map(|&(start, step)| (start..height).step_by(step));
        let canvas = &mut self.canvas;
        let mut row = vec![0; width];
        let mut filled = 0;
        let mut finish_row = |row: &[u8]| {
            let y = y + rows.next().unwrap_or(usize::MAX - y);
            if y >= seen.y + seen.height {
                return;
            }
            let to = canvas.row_mut(y)[seen.x * 4..][..seen.width * 4]
                .as_chunks_mut::<4>()
                .0;
            for (to, &index) in to.iter_mut().zip(&row[seen.x - x.min(seen.x)..]) {
                if transparent == Some(index) {
                    continue;
                }
                // Numbers past the end of the table are left out.
                if let Some(&[r, g, b]) = colours.get(usize::from(index)) {
                    *to = [r, g, b, 255];
                }
            }
        };
        let mut left = width * height;
        self.codes.decode(&mut self.input, |mut pixels| {
            pixels = &pixels[..pixels.len().min(left)];
            left -= pixels.len();
            while !pixels.is_empty() {
                let n = pixels.len().min(width - filled);
                row[filled..filled + n].copy_from_slice(&pixels[..n]);
                pixels = &pixels[n..];
                filled += n;
                if filled == width {
                    finish_row(&row);
                    filled = 0;
                }
            }
            left > 0
        })?;
        if left > 0 {
            return Err(damaged("the image data is cut off"));
        }
        Ok(())
    }
}

impl<R: BufRead + Seek> Frames for GifFrames<R> {
    fn next_frame(&mut self) -> Result<Option<u32>> {
        match self.dispose.take() {
            Some((rect, Disposal::Clear)) => self.canvas.clear(rect),
            Some((rect, Disposal::Restore(pixels))) => self.canvas.put(rect, &pixels),
            None => {}
        }
        let frame = loop {
            match next_block(&mut self.input, &mut self.control) {
                Ok(Some(Block::Frame(frame))) => break frame,
                Ok(Some(Block::Loops(_))) => {}
                Ok(None) => return Ok(None),
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
                Err(e) => return Err(e.into()),
            }
        };
        let seen = frame.rect.within(self.header.width, self.header.height);
        self.dispose = match frame.control.disposal {
            2 => Some((seen, Disposal::Clear)),
            3 => Some((seen, Disposal::Restore(self.canvas.copy(seen)))),
            _ => None,
        };
        self.draw(frame)?;
        Ok(Some(u32::from(frame.control.delay) * 10))
    }

    fn canvas(&self) -> &Canvas {
        &self.canvas
    }
}

/// The LZW decoder. Each code stands for that of a shorter text and one more byte.
struct Codes {
    before: [u16; MAX_CODES],
    last: [u8; MAX_CODES],
    len: [u16; MAX_CODES],
    text: [u8; MAX_CODES],
}

impl Codes {
    fn new() -> Box<Self> {
        Box::new(Self {
            before: [0; MAX_CODES],
            last: [0; MAX_CODES],
            len: [0; MAX_CODES],
            text: [0; MAX_CODES],
        })
    }

    /// Calls `out` with the pixels until it returns `false` or there are no more, and
    /// moves on to the end of the data.
    fn decode(
        &mut self,
        input: &mut impl BufRead,
        mut out: impl FnMut(&[u8]) -> bool,
    ) -> Result<()> {
        let [bits] = read(input)?;
        if !(1..=8).contains(&bits) {
            return Err(damaged("invalid code size"));
        }
        let clear = 1u16 << bits;
        let end = clear + 1;
        for i in 0..clear {
            self.last[usize::from(i)] = i as u8;
            self.len[usize::from(i)] = 1;
        }
        let first_size = u32::from(bits) + 1;
        let mut size = first_size;
        // The next code to define, and the one before.
        let mut next = end + 1;
        let mut previous: Option<u16> = None;
        let (mut bits, mut available) = (0u32, 0);
        let mut going = true;
        let mut block = [0; 255];
        loop {
            // Files that stop early are fine if there are enough pixels.
            let len = match read(input) {
                Ok([0]) => return Ok(()),
                Ok([len]) => usize::from(len),
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
                Err(e) => return Err(e.into()),
            };
            match input.read_exact(&mut block[..len]) {
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
                other => other?,
            }
            for &byte in &block[..len] {
                if !going {
                    break;
                }
                bits |= u32::from(byte) << available;
                available += 8;
                while available >= size && going {
                    let code = (bits & ((1 << size) - 1)) as u16;
                    bits >>= size;
                    available -= size;
                    if code == clear {
                        size = first_size;
                        next = end + 1;
                        previous = None;
                        continue;
                    }
                    if code == end {
                        going = false;
                        break;
                    }
                    let known = if code < next && code != end {
                        code
                    } else {
                        // This can only be the one that is about to be defined.
                        match previous {
                            Some(p) if code == next && usize::from(next) < MAX_CODES => p,
                            _ => return Err(damaged("invalid code")),
                        }
                    };
                    let mut len = usize::from(self.len[usize::from(known)]);
                    let mut at = known;
                    for i in (0..len).rev() {
                        self.text[i] = self.last[usize::from(at)];
                        at = self.before[usize::from(at)];
                    }
                    let first = self.text[0];
                    if known != code {
                        self.text[len] = first;
                        len += 1;
                    }
                    if let Some(p) = previous {
                        let slot = usize::from(next);
                        if slot < MAX_CODES {
                            self.before[slot] = p;
                            self.last[slot] = first;
                            self.len[slot] = self.len[usize::from(p)] + 1;
                            next += 1;
                            if u32::from(next) == 1 << size && size < 12 {
                                size += 1;
                            }
                        }
                    }
                    previous = Some(code);
                    going = out(&self.text[..len]);
                }
            }
        }
    }
}

/// Collects codes in blocks of 255 bytes.
struct BlockWriter {
    out: Vec<u8>,
    /// Where the length of the current block goes.
    start: usize,
    bits: u32,
    count: u32,
}

impl BlockWriter {
    fn new() -> Self {
        Self {
            out: vec![0],
            start: 0,
            bits: 0,
            count: 0,
        }
    }

    fn byte(&mut self, byte: u8) {
        if self.out.len() - self.start == 256 {
            self.out[self.start] = 255;
            self.start = self.out.len();
            self.out.push(0);
        }
        self.out.push(byte);
    }

    fn put(&mut self, code: u16, size: u32) {
        self.bits |= u32::from(code) << self.count;
        self.count += size;
        while self.count >= 8 {
            self.byte(self.bits as u8);
            self.bits >>= 8;
            self.count -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.count > 0 {
            self.byte(self.bits as u8);
        }
        self.out[self.start] = (self.out.len() - self.start - 1) as u8;
        // The empty block that ends the data. There is always at least one code.
        self.out.push(0);
        self.out
    }
}

/// Compresses indices of up to `bits` bits, which must be 2 to 8.
fn compress(indices: &[u8], bits: u32) -> Vec<u8> {
    const SLOTS: usize = 1 << 13;
    // Each holds a text and a byte, and the code for both together.
    let mut slots = vec![(u32::MAX, 0u16); SLOTS];
    let mut out = BlockWriter::new();
    let clear = 1u16 << bits;
    let first_size = bits + 1;
    let (mut size, mut next) = (first_size, clear + 2);
    out.put(clear, size);
    let mut indices = indices.iter();
    let Some(&first) = indices.next() else {
        out.put(clear + 1, size);
        return out.finish();
    };
    let mut current = u16::from(first);
    for &index in indices {
        let key = u32::from(current) << 8 | u32::from(index);
        let mut slot = key.wrapping_mul(0x9E37_79B1) as usize >> (32 - 13);
        let found = loop {
            match slots[slot] {
                (k, code) if k == key => break Some(code),
                (u32::MAX, _) => break None,
                _ => slot = (slot + 1) % SLOTS,
            }
        };
        if let Some(code) = found {
            current = code;
            continue;
        }
        out.put(current, size);
        current = index.into();
        if usize::from(next) < MAX_CODES {
            slots[slot] = (key, next);
            if u32::from(next) == 1 << size {
                size += 1;
            }
            next += 1;
        } else {
            out.put(clear, size);
            slots.fill((u32::MAX, 0));
            (size, next) = (first_size, clear + 2);
        }
    }
    out.put(current, size);
    // The reader defines one more code at this point.
    if u32::from(next) == 1 << size && size < 12 {
        size += 1;
    }
    out.put(clear + 1, size);
    out.finish()
}

/// Writes frames as they come. Each is kept until the next one shows what has to
/// become transparent again.
pub(crate) struct GifEncoder<W> {
    writer: W,
    dither: bool,
    /// How often to show it, 0 for always.
    plays: u32,
    /// What can be seen before the waiting frame.
    shown: Canvas,
    waiting: Option<(Canvas, u32)>,
    /// How long the frames before should have taken and what is written, in
    /// milliseconds.
    time: (u64, u64),
    started: bool,
}

/// Bytes per pixel that writing needs: what was shown, the waiting frame, the next
/// one, its indices and the result.
pub(crate) const ENCODER_MEMORY: usize = 14 + 2;

impl<W: Write> GifEncoder<W> {
    pub(crate) fn new(
        writer: W,
        (width, height): (usize, usize),
        plays: u32,
        dither: bool,
    ) -> Result<Self> {
        if width.max(height) > 65535 {
            return Err(Error::InvalidArgument(format!(
                "{width}x{height} px is too large for GIF"
            )));
        }
        Ok(Self {
            writer,
            dither,
            plays,
            shown: Canvas::new(width, height),
            waiting: None,
            time: (0, 0),
            started: false,
        })
    }

    /// Takes the next frame and how long to show it, in milliseconds.
    pub(crate) fn add(&mut self, mut frame: Canvas, delay: u32) -> Result<()> {
        // There is no half transparency.
        for p in frame.pixels.as_chunks_mut::<4>().0 {
            *p = if p[3] < 128 {
                [0; 4]
            } else {
                [p[0], p[1], p[2], 255]
            };
        }
        if let Some((waiting, waited)) = self.waiting.take() {
            if waiting.pixels == frame.pixels {
                self.waiting = Some((waiting, waited.saturating_add(delay)));
                return Ok(());
            }
            self.write(waiting, waited, Some(&frame))?;
        }
        self.waiting = Some((frame, delay));
        Ok(())
    }

    fn write(&mut self, frame: Canvas, delay: u32, next: Option<&Canvas>) -> Result<()> {
        let (width, height) = (frame.width, frame.height);
        if !self.started {
            self.started = true;
            let side = |n: usize| (n as u16).to_le_bytes();
            let ([w0, w1], [h0, h1]) = (side(width), side(height));
            // 8 bits per colour, and no colours for the whole file.
            self.writer
                .write_all(&[b"GIF89a".as_slice(), &[w0, w1, h0, h1, 0x70, 0, 0]].concat())?;
            if next.is_some() && self.plays != 1 {
                let repeats = self.plays.saturating_sub(1).min(65535) as u16;
                let [a, b] = repeats.to_le_bytes();
                self.writer.write_all(b"\x21\xFF\x0BNETSCAPE2.0")?;
                self.writer.write_all(&[3, 1, a, b, 0])?;
            }
        }
        // Only a whole rectangle can become transparent, so it has to reach over
        // everything that is to vanish.
        let vanishes = next.and_then(|next| {
            Rect::around(width, height, |i| {
                frame.pixels[i * 4 + 3] != 0 && next.pixels[i * 4 + 3] == 0
            })
        });
        let changes = Rect::around(width, height, |i| {
            frame.pixels[i * 4..][..4] != self.shown.pixels[i * 4..][..4]
        });
        let one = Rect {
            x: 0,
            y: 0,
            width: 1,
            height: 1,
        };
        let rect = match (changes, vanishes) {
            (Some(a), Some(b)) => a.union(b),
            (a, b) => a.or(b).unwrap_or(one),
        };
        // What stays the same is left transparent, which compresses well.
        let mut part = frame.copy(rect);
        let before = self.shown.copy(rect);
        let pairs = part.as_chunks_mut::<4>().0.iter_mut();
        for (p, before) in pairs.zip(before.as_chunks::<4>().0) {
            if p == before {
                *p = [0; 4];
            }
        }
        drop(before);

        let mut histogram = Histogram::new(true);
        for row in part.chunks_exact(rect.width * 4) {
            histogram.add_row(row, PixelFormat::Rgba);
        }
        let palette = histogram.into_palette(256);
        let mut mapper = Mapper::new(&palette, rect.width, self.dither);
        let mut indices = Vec::with_capacity(rect.width * rect.height);
        let mut out = Vec::new();
        for row in part.chunks_exact(rect.width * 4) {
            mapper.map_row(row, PixelFormat::Rgba, &mut out);
            indices.extend_from_slice(&out);
        }
        drop(part);
        // The table has a power of two of entries, and codes at least 2 bits.
        let bits = palette
            .colours
            .len()
            .next_power_of_two()
            .trailing_zeros()
            .max(1);
        let data = compress(&indices, bits.max(2));

        let transparent = palette.transparent();
        let disposal = if vanishes.is_some() { 2 } else { 1 };
        self.time.0 += u64::from(delay);
        // Rounding errors do not add up this way.
        let hundredths = ((self.time.0.saturating_sub(self.time.1) + 5) / 10).min(65535) as u16;
        self.time.1 += u64::from(hundredths) * 10;
        let [d0, d1] = hundredths.to_le_bytes();
        let mut head = vec![0x21, 0xF9, 4];
        head.push(disposal << 2 | u8::from(transparent.is_some()));
        head.extend([d0, d1, transparent.unwrap_or(0), 0, 0x2C]);
        for n in [rect.x, rect.y, rect.width, rect.height] {
            head.extend((n as u16).to_le_bytes());
        }
        head.push(0x80 | (bits as u8 - 1));
        for i in 0..1 << bits {
            let colour = palette.colours.get(i).copied().unwrap_or_default();
            head.extend(&colour[..3]);
        }
        head.push(bits.max(2) as u8);
        self.writer.write_all(&head)?;
        self.writer.write_all(&data)?;

        self.shown = frame;
        if vanishes.is_some() {
            self.shown.clear(rect);
        }
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<()> {
        if let Some((frame, delay)) = self.waiting.take() {
            self.write(frame, delay, None)?;
        }
        self.writer.write_all(&[0x3B])?;
        Ok(self.writer.flush()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::limits::Limits;
    use std::io::Cursor;

    fn noise(mut seed: u32) -> impl FnMut() -> u32 {
        move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 16
        }
    }

    #[test]
    fn compression_round_trips() {
        let mut random = noise(1);
        for bits in 2..=8 {
            for len in [1, 2, 3, 100, 5000, 100_000] {
                for spread in [1, 2, 256] {
                    let max = spread.min(1 << bits);
                    let data: Vec<u8> = (0..len).map(|_| (random() % max) as u8).collect();
                    let mut packed = vec![bits as u8];
                    packed.extend(compress(&data, bits));
                    let mut input = Cursor::new(&packed);
                    let mut out = Vec::new();
                    Codes::new()
                        .decode(&mut input, |p| {
                            out.extend_from_slice(p);
                            true
                        })
                        .unwrap();
                    assert!(out == data, "{bits} bits, {len} long, {spread} values");
                    assert_eq!(input.position() as usize, packed.len());
                }
            }
        }
    }

    /// Few colours, so that nothing is lost. Parts vanish and come back.
    fn frames(count: usize) -> Vec<Canvas> {
        let mut random = noise(7);
        let mut canvas = Canvas::new(37, 21);
        (0..count)
            .map(|_| {
                for _ in 0..4 {
                    let (x, y) = (random() as usize % 37, random() as usize % 21);
                    let colour = match random() % 4 {
                        0 => [0; 4],
                        n => [n as u8 * 80, 255 - n as u8, 9, 255],
                    };
                    for y in y..(y + 6).min(21) {
                        for x in x..(x + 9).min(37) {
                            canvas.row_mut(y)[x * 4..][..4].copy_from_slice(&colour);
                        }
                    }
                }
                canvas.clone()
            })
            .collect()
    }

    #[test]
    fn frames_round_trip() {
        for plays in [0, 1, 5] {
            let frames = frames(30);
            let mut out = Vec::new();
            let mut encoder = GifEncoder::new(&mut out, (37, 21), plays, true).unwrap();
            for (i, frame) in frames.iter().enumerate() {
                encoder.add(frame.clone(), 33 + i as u32).unwrap();
            }
            encoder.finish().unwrap();
            let mut budget = Budget::new(Limits::default());
            let mut decoder = GifFrames::new(Cursor::new(&out), true, &mut budget).unwrap();
            assert_eq!(
                (decoder.header().frames, decoder.header().plays),
                (30, plays)
            );
            let mut time = 0;
            for frame in &frames {
                time += decoder.next_frame().unwrap().unwrap();
                assert!(decoder.canvas().pixels == frame.pixels);
            }
            assert!(decoder.next_frame().unwrap().is_none());
            let expected: u32 = (33..63).sum();
            assert!(time.abs_diff(expected) <= 5);
        }
    }

    #[test]
    fn damage_is_an_error_or_harmless() {
        let mut out = Vec::new();
        let mut encoder = GifEncoder::new(&mut out, (37, 21), 0, true).unwrap();
        for frame in frames(3) {
            encoder.add(frame, 50).unwrap();
        }
        encoder.finish().unwrap();
        let run = |data: &[u8]| {
            let mut budget = Budget::new(Limits::default());
            if let Ok(mut frames) = GifFrames::new(Cursor::new(data), true, &mut budget) {
                while let Ok(Some(_)) = frames.next_frame() {}
            }
        };
        for len in 0..out.len() {
            run(&out[..len]);
        }
        let mut random = noise(3);
        for _ in 0..20_000 {
            let mut data = out.clone();
            let at = random() as usize % data.len();
            data[at] = random() as u8;
            // Large canvases only take time here.
            if data[7] == 0 && data[9] == 0 {
                run(&data);
            }
        }
    }
}
