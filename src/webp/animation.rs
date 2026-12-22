//! Reading and writing WebP with several frames.

use std::io::{BufRead, Seek, SeekFrom, Write};

use super::read::{damaged, number, Chunk, File, Frame, Picture};
use super::{check_side, lossless_picture, lossy_picture, write_chunks, write_file, Chunks};
use crate::animation::{Canvas, CanvasSource, Frames, Rect};
use crate::limits::Budget;
use crate::metadata::Metadata;
use crate::orient::Orientation;
use crate::{Error, Result};

struct Step {
    frame: Frame,
    /// In milliseconds.
    delay: u32,
    /// Whether it goes on top of what is there, or replaces it.
    blend: bool,
    /// Whether it is cleared away afterwards.
    clear: bool,
}

/// How many frames there are, and how often they are shown, 0 for always.
pub(crate) fn count(input: &mut (impl BufRead + Seek)) -> Result<(usize, u32)> {
    let (mut frames, mut plays) = (0, 1);
    each_chunk(input, |chunk, input| {
        match &chunk.name {
            b"ANMF" => frames += 1,
            b"ANIM" => {
                if let Some(&[_, _, _, _, a, b]) = chunk.read(input, 6)?.first_chunk::<6>() {
                    plays = u16::from_le_bytes([a, b]).into();
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    Ok((frames, plays))
}

fn each_chunk<R: BufRead + Seek>(
    input: &mut R,
    mut f: impl FnMut(Chunk, &mut R) -> Result<()>,
) -> Result<()> {
    input.seek(SeekFrom::Start(12))?;
    while let Some(chunk) = Chunk::next(input)? {
        f(chunk, input)?;
        input.seek(SeekFrom::Start(chunk.end()))?;
    }
    Ok(())
}

/// Decodes the frames one after the other.
pub(crate) struct WebpFrames<R> {
    input: R,
    steps: std::vec::IntoIter<Step>,
    canvas: Canvas,
    clear: Option<Rect>,
    /// What a single frame may use.
    budget: Budget,
    pub orientation: Orientation,
    pub metadata: Metadata,
}

impl<R: BufRead + Seek> WebpFrames<R> {
    pub(crate) fn new(mut input: R, want_xmp: bool, budget: &mut Budget) -> Result<Self> {
        let mut file = File::read(&mut input, want_xmp)?;
        let (width, height) = (file.info.width, file.info.height);
        budget.check_size(width, height)?;
        let mut steps = Vec::new();
        each_chunk(&mut input, |chunk, input| {
            if chunk.name != *b"ANMF" {
                return Ok(());
            }
            let frame = Frame::from_animation(chunk, input)?;
            if frame.x + frame.width > width || frame.y + frame.height > height {
                return Err(damaged("a frame reaches out of the picture"));
            }
            let start = chunk.read(input, 16)?;
            steps.push(Step {
                frame,
                delay: number(&start[12..15]) as u32,
                blend: start[15] & 2 == 0,
                clear: start[15] & 1 != 0,
            });
            Ok(())
        })?;
        budget.check_pixels((width as u64 * height as u64).saturating_mul(steps.len() as u64))?;
        budget.claim(&[width, height, 4])?;
        Ok(Self {
            input,
            steps: steps.into_iter(),
            canvas: Canvas::new(width, height),
            clear: None,
            budget: budget.clone(),
            orientation: file.orientation,
            metadata: file.take_metadata(),
        })
    }
}

/// Puts one pixel on top of another.
fn blend(below: &mut [u8; 4], top: [u8; 4]) {
    let a = u32::from(top[3]);
    if a == 255 || below[3] == 0 {
        *below = top;
    } else if a > 0 {
        // The share of the one below, and the sum, times 255.
        let rest = u32::from(below[3]) * (255 - a);
        let sum = a * 255 + rest;
        for (b, t) in below[..3].iter_mut().zip(top) {
            *b = ((u32::from(t) * a * 255 + u32::from(*b) * rest + sum / 2) / sum) as u8;
        }
        below[3] = ((sum + 127) / 255) as u8;
    }
}

impl<R: BufRead + Seek> Frames for WebpFrames<R> {
    fn next_frame(&mut self) -> Result<Option<u32>> {
        if let Some(rect) = self.clear.take() {
            self.canvas.clear(rect);
        }
        let Some(step) = self.steps.next() else {
            return Ok(None);
        };
        let frame = step.frame;
        let mut picture = Picture::open(&frame, &mut self.input, &mut self.budget.clone())?;
        let mut row = vec![0; frame.width * 4];
        for y in 0..frame.height {
            picture.next_row(&frame, &mut row, 4)?;
            let to = &mut self.canvas.row_mut(frame.y + y)[frame.x * 4..][..frame.width * 4];
            if step.blend {
                let to = to.as_chunks_mut::<4>().0.iter_mut();
                to.zip(row.as_chunks::<4>().0)
                    .for_each(|(below, &top)| blend(below, top));
            } else {
                to.copy_from_slice(&row);
            }
        }
        if step.clear {
            self.clear = Some(Rect {
                x: frame.x,
                y: frame.y,
                width: frame.width,
                height: frame.height,
            });
        }
        Ok(Some(step.delay))
    }

    fn canvas(&self) -> &Canvas {
        &self.canvas
    }
}

/// Bytes per pixel that writing needs beside the usual: what is shown, the next
/// frame, and the part of it that is new.
pub(crate) const ENCODER_MEMORY: usize = 12;

struct Written {
    rect: Rect,
    delay: u32,
    chunks: Chunks,
}

/// Writes frames once all are there, as the file starts with its length.
pub(crate) struct WebpEncoder<W> {
    writer: W,
    /// `None` for no loss.
    quality: Option<u8>,
    plays: u32,
    metadata: Metadata,
    shown: Canvas,
    see_through: bool,
    frames: Vec<Written>,
}

impl<W: Write> WebpEncoder<W> {
    pub(crate) fn new(
        writer: W,
        (width, height): (usize, usize),
        plays: u32,
        quality: Option<u8>,
        metadata: Metadata,
    ) -> Result<Self> {
        check_side(width, height)?;
        Ok(Self {
            writer,
            quality,
            plays,
            metadata,
            shown: Canvas::new(width, height),
            see_through: false,
            frames: Vec::new(),
        })
    }

    /// Takes the next frame and how long to show it, in milliseconds.
    pub(crate) fn add(&mut self, frame: Canvas, delay: u32) -> Result<()> {
        const MAX_DELAY: u32 = (1 << 24) - 1;
        let changes = if self.frames.is_empty() {
            Some(Rect {
                x: 0,
                y: 0,
                width: frame.width,
                height: frame.height,
            })
        } else {
            Rect::around(frame.width, frame.height, |i| {
                frame.pixels[i * 4..][..4] != self.shown.pixels[i * 4..][..4]
            })
        };
        let rect = match (changes, self.frames.last_mut()) {
            (Some(rect), _) => rect,
            (None, Some(last)) => {
                last.delay = last.delay.saturating_add(delay).min(MAX_DELAY);
                return Ok(());
            }
            (None, None) => unreachable!("the first frame is always whole"),
        };
        // Positions are stored as half of what they are.
        let rect = Rect {
            x: rect.x / 2 * 2,
            y: rect.y / 2 * 2,
            width: rect.width + rect.x % 2,
            height: rect.height + rect.y % 2,
        };
        let part = Canvas {
            width: rect.width,
            height: rect.height,
            pixels: frame.copy(rect),
        };
        let transparent = !part.is_opaque();
        let part = CanvasSource::new(part, transparent);
        let (chunks, see_through) = match self.quality {
            Some(quality) => lossy_picture(part, quality)?,
            None => lossless_picture(part)?,
        };
        self.see_through |= see_through;
        self.frames.push(Written {
            rect,
            delay: delay.min(MAX_DELAY),
            chunks,
        });
        self.shown = frame;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<()> {
        let size = (self.shown.width, self.shown.height);
        if self.frames.len() == 1 {
            let chunks = self.frames.remove(0).chunks;
            return write_file(size, self.see_through, self.metadata, chunks, self.writer);
        }
        let mut start = vec![0; 4];
        start.extend((self.plays.min(65535) as u16).to_le_bytes());
        let mut all: Chunks = vec![(*b"ANIM", start)];
        for frame in self.frames {
            let mut content = Vec::new();
            for n in [
                frame.rect.x / 2,
                frame.rect.y / 2,
                frame.rect.width - 1,
                frame.rect.height - 1,
                frame.delay as usize,
            ] {
                content.extend(&(n as u32).to_le_bytes()[..3]);
            }
            // It replaces what was there and stays.
            content.push(2);
            write_chunks(frame.chunks, &mut content)?;
            all.push((*b"ANMF", content));
        }
        // They start with the header that says there are several.
        write_file(size, self.see_through, self.metadata, all, self.writer).map_err(|e| match e {
            Error::Encode(_) => Error::Encode("the animation is too large for WebP".into()),
            e => e,
        })
    }
}
