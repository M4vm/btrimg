//! What a file says about its picture beside the pixels: the colour profile,
//! EXIF and XMP.
//!
//! All of it is optional, and damaged metadata is common, so whatever cannot be
//! read is dropped rather than an error.

use std::io::{self, BufRead, Read, Seek, SeekFrom};

use crate::orient::Orientation;
use crate::profile::{self, PngColours, MAX_LEN};

/// What to write along with the pixels.
#[derive(Clone, Debug, Default)]
pub(crate) struct Metadata {
    pub profile: Option<Vec<u8>>,
    /// The TIFF structure, without the prefix that JPEG files put before it.
    pub exif: Option<Vec<u8>>,
    pub xmp: Option<Vec<u8>>,
    /// How the picture still has to be turned, for formats that do not go by EXIF.
    pub orientation: Orientation,
}

impl Metadata {
    pub(crate) fn len(&self) -> usize {
        [&self.profile, &self.exif, &self.xmp]
            .into_iter()
            .flatten()
            .map(Vec::len)
            .sum()
    }
}

/// What has changed about a picture that its metadata may still describe.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Changes {
    /// How it still has to be turned.
    pub orientation: Orientation,
    pub to_srgb: bool,
    /// The new width and height.
    pub size: (usize, usize),
}

/// The numbers in a TIFF structure.
struct Tiff {
    data: Vec<u8>,
    little: bool,
}

impl Tiff {
    fn new(data: Vec<u8>) -> Option<Self> {
        let little = match data.get(..4)? {
            b"II*\0" => true,
            b"MM\0*" => false,
            _ => return None,
        };
        Some(Self { data, little })
    }

    fn u16(&self, at: usize) -> Option<u16> {
        let b = *self.data.get(at..)?.first_chunk()?;
        Some(if self.little {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    }

    fn u32(&self, at: usize) -> Option<usize> {
        let b = *self.data.get(at..)?.first_chunk()?;
        let n = if self.little {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        };
        usize::try_from(n).ok()
    }

    fn put(&mut self, at: usize, bytes: &[u8]) {
        if let Some(to) = self.data.get_mut(at..at.saturating_add(bytes.len())) {
            to.copy_from_slice(bytes);
        }
    }

    /// Where the entries of a directory start, and how many there are.
    fn directory(&self, at: usize) -> Option<(usize, usize)> {
        let count = usize::from(self.u16(at)?);
        let start = at.checked_add(2)?;
        // All of them and the link to the next one.
        let end = start.checked_add(count * 12)?;
        (end <= self.data.len()).then_some((start, count))
    }

    /// Where the entry for a tag is.
    fn find(&self, directory: usize, tag: u16) -> Option<usize> {
        let (start, count) = self.directory(directory)?;
        (0..count)
            .map(|i| start + i * 12)
            .find(|&at| self.u16(at) == Some(tag))
    }

    /// The value of a tag that is a single whole number.
    fn number(&self, directory: usize, tag: u16) -> Option<usize> {
        let at = self.find(directory, tag)?;
        match self.u16(at + 2)? {
            3 => self.u16(at + 8).map(usize::from),
            4 => self.u32(at + 8),
            _ => None,
        }
    }

    /// Replaces the value of such a tag, if it is there.
    fn set_number(&mut self, directory: usize, tag: u16, value: usize) {
        let Some(at) = self.find(directory, tag) else {
            return;
        };
        match self.u16(at + 2) {
            Some(3) => {
                let n = u16::try_from(value).unwrap_or(u16::MAX);
                let bytes = if self.little {
                    n.to_le_bytes()
                } else {
                    n.to_be_bytes()
                };
                self.put(at + 8, &bytes);
            }
            Some(4) => {
                let n = u32::try_from(value).unwrap_or(u32::MAX);
                let bytes = if self.little {
                    n.to_le_bytes()
                } else {
                    n.to_be_bytes()
                };
                self.put(at + 8, &bytes);
            }
            _ => {}
        }
    }

    /// Takes out the small copy of the picture, which would show what was cropped
    /// away.
    fn drop_thumbnail(&mut self, first: usize) -> Option<()> {
        let (start, count) = self.directory(first)?;
        let link = start + count * 12;
        let second = self.u32(link)?;
        if second == 0 {
            return Some(());
        }
        // As JPEG, or as plain pixels in one or more strips.
        let jpeg = self.number(second, 0x0201).zip(self.number(second, 0x0202));
        let strip = self.number(second, 0x0111).zip(self.number(second, 0x0117));
        let mut keep = self.data.len();
        for (at, len) in [jpeg, strip].into_iter().flatten() {
            let end = at.saturating_add(len).min(self.data.len());
            // Not over the header, whatever the file says.
            let Some(pixels) = self.data.get_mut(at.max(8)..end) else {
                continue;
            };
            pixels.fill(0);
            if end == keep {
                keep = at.max(8);
            }
        }
        self.put(link, &[0; 4]);
        // Everything that has a place in the first directory comes before the
        // thumbnail in practice. If not, reading it finds nothing there.
        self.data.truncate(keep.max(link + 4));
        Some(())
    }
}

/// Corrects EXIF data for a changed picture. It is edited in place, so that notes
/// from camera makers, which hold positions, stay readable. `None` if it cannot
/// be read.
pub(crate) fn update_exif(exif: &[u8], changes: Changes) -> Option<Vec<u8>> {
    let exif = exif.strip_prefix(b"Exif\0\0").unwrap_or(exif);
    if exif.len() > MAX_LEN {
        return None;
    }
    let mut tiff = Tiff::new(exif.to_vec())?;
    let main = tiff.u32(4)?;
    tiff.directory(main)?;
    let (width, height) = changes.size;
    let orientation = changes.orientation.exif_value();
    tiff.set_number(main, 0x0112, orientation.into());
    tiff.set_number(main, 0x0100, width);
    tiff.set_number(main, 0x0101, height);
    if let Some(photo) = tiff.number(main, 0x8769) {
        tiff.set_number(photo, 0xA002, width);
        tiff.set_number(photo, 0xA003, height);
        if changes.to_srgb {
            tiff.set_number(photo, 0xA001, 1);
        }
    }
    // Without a readable link there is no thumbnail that others could find.
    tiff.drop_thumbnail(main);
    Some(tiff.data)
}

/// The same for XMP. One with a small copy of the picture is dropped.
pub(crate) fn update_xmp(xmp: &[u8], changes: Changes) -> Option<Vec<u8>> {
    let has = |what: &[u8]| memchr::memmem::find(xmp, what).is_some();
    if xmp.len() > MAX_LEN || has(b"xmpGImg:image") || std::str::from_utf8(xmp).is_err() {
        return None;
    }
    let mut xmp = xmp.to_vec();
    const NAME: &[u8] = b"tiff:Orientation";
    let found: Vec<usize> = memchr::memmem::find_iter(&xmp, NAME).collect();
    for at in found {
        // The end of an element.
        if at > 0 && xmp[at - 1] == b'/' {
            continue;
        }
        // An attribute, name="6", or an element, <name>6</name>.
        let value = &mut xmp[at + NAME.len()..];
        let skip = value
            .iter()
            .take_while(|c| matches!(c, b'=' | b'"' | b'\'' | b'>' | b' ' | b'\n' | b'\r'))
            .count();
        if let (1.., Some(digit @ b'1'..=b'8')) = (skip, value.get_mut(skip)) {
            *digit = b'0' + changes.orientation.exif_value();
        }
    }
    Some(xmp)
}

/// Reads what the PNG decoder does not handle, or not within limits.
#[derive(Default)]
pub(crate) struct PngChunks {
    pub colours: PngColours,
    pub xmp: Option<Vec<u8>>,
}

impl PngChunks {
    /// From the start of the file. Leaves `input` anywhere. XMP is often at the
    /// end, so asking for it goes through the whole file.
    pub(crate) fn read(input: &mut (impl BufRead + Seek), want_xmp: bool) -> Self {
        let mut chunks = Self::default();
        // What was found before the damage still counts.
        let _ = chunks.collect(input, want_xmp);
        chunks
    }

    fn collect(&mut self, input: &mut (impl BufRead + Seek), want_xmp: bool) -> io::Result<()> {
        input.seek(SeekFrom::Start(8))?;
        let mut in_header = true;
        loop {
            let mut header = [0; 8];
            input.read_exact(&mut header)?;
            let [a, b, c, d, kind @ ..] = header;
            let len = u32::from_be_bytes([a, b, c, d]);
            let start = input.stream_position()?;
            match &kind {
                b"IEND" => return Ok(()),
                b"IDAT" if !want_xmp => return Ok(()),
                b"PLTE" | b"IDAT" => in_header = false,
                b"iTXt" if want_xmp && self.xmp.is_none() => {
                    self.xmp = read_xmp(&mut input.take(len.into())).ok().flatten();
                }
                // These have to come before the palette and the pixels.
                _ if in_header => self.colours.read(&kind, &mut input.take(len.into())),
                _ => {}
            }
            if want_xmp && self.xmp.is_some() && !in_header {
                return Ok(());
            }
            // The data and its checksum.
            input.seek(SeekFrom::Start(start + u64::from(len) + 4))?;
        }
    }
}

/// The content of a text chunk, if it is XMP.
fn read_xmp(chunk: &mut impl BufRead) -> io::Result<Option<Vec<u8>>> {
    const NAME: &[u8] = b"XML:com.adobe.xmp\0";
    let mut name = [0; NAME.len()];
    chunk.read_exact(&mut name)?;
    if name != NAME {
        return Ok(None);
    }
    let mut compression = [0; 2];
    chunk.read_exact(&mut compression)?;
    // The language and the translated name, which are empty here.
    for _ in 0..2 {
        chunk.by_ref().take(1024).skip_until(0)?;
    }
    let mut xmp = Vec::new();
    let limit = profile::MAX_LEN as u64 + 1;
    match compression {
        [0, _] => chunk.take(limit).read_to_end(&mut xmp)?,
        [1, 0] => flate2::bufread::ZlibDecoder::new(chunk)
            .take(limit)
            .read_to_end(&mut xmp)?,
        _ => return Ok(None),
    };
    Ok(Some(xmp).filter(|x| x.len() <= MAX_LEN))
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHANGES: Changes = Changes {
        orientation: Orientation::UPRIGHT,
        to_srgb: false,
        size: (30, 20),
    };

    /// Orientation, a size in the photo directory, and a thumbnail at the end.
    fn sample(little: bool) -> Vec<u8> {
        let u16 = |n: u16| {
            if little {
                n.to_le_bytes()
            } else {
                n.to_be_bytes()
            }
        };
        let u32 = |n: u32| {
            if little {
                n.to_le_bytes()
            } else {
                n.to_be_bytes()
            }
        };
        let mut out = Vec::from(if little { *b"II*\0" } else { *b"MM\0*" });
        out.extend(u32(8));
        let mut directory = |entries: &[(u16, u16, u32)], next: u32| {
            out.extend(u16(entries.len() as u16));
            for &(tag, kind, value) in entries {
                out.extend(u16(tag));
                out.extend(u16(kind));
                out.extend(u32(1));
                if kind == 3 {
                    out.extend(u16(value as u16));
                    out.extend([0; 2]);
                } else {
                    out.extend(u32(value));
                }
            }
            out.extend(u32(next));
        };
        directory(&[(0x0112, 3, 6), (0x8769, 4, 38)], 68);
        directory(&[(0xA002, 4, 6000), (0xA003, 3, 4000)], 0);
        directory(&[(0x0201, 4, 98), (0x0202, 4, 5)], 0);
        assert_eq!(out.len(), 98);
        out.extend(b"THUMB");
        out
    }

    #[test]
    fn exif_follows_the_picture() {
        for little in [true, false] {
            let out = update_exif(&sample(little), CHANGES).unwrap();
            assert_eq!(out.len(), 98);
            let tiff = Tiff::new(out).unwrap();
            assert_eq!(tiff.number(8, 0x0112), Some(1));
            assert_eq!(tiff.number(38, 0xA002), Some(30));
            assert_eq!(tiff.number(38, 0xA003), Some(20));
            assert_eq!(tiff.u32(34), Some(0));
            let mut kept = CHANGES;
            kept.orientation = Orientation::from_exif_value(8);
            let tiff = Tiff::new(update_exif(&sample(little), kept).unwrap()).unwrap();
            assert_eq!(tiff.number(8, 0x0112), Some(8));
        }
        // A thumbnail in front of other data leaves zeros.
        let mut more = sample(true);
        more.extend(b"notes");
        let out = update_exif(&more, CHANGES).unwrap();
        assert!(out.ends_with(b"\0\0\0\0\0notes"));
    }

    #[test]
    fn damaged_exif_is_no_problem() {
        let sample = sample(true);
        for len in 0..sample.len() {
            update_exif(&sample[..len], CHANGES);
        }
        for at in 0..sample.len() {
            for value in [0, 1, 7, 8, 97, 255] {
                let mut damaged = sample.clone();
                damaged[at] = value;
                update_exif(&damaged, CHANGES);
            }
        }
    }

    #[test]
    fn xmp_orientation_becomes_upright() {
        let update =
            |s: &str| update_xmp(s.as_bytes(), CHANGES).map(|x| String::from_utf8(x).unwrap());
        assert_eq!(
            update("<a tiff:Orientation=\"6\"/>").unwrap(),
            "<a tiff:Orientation=\"1\"/>"
        );
        assert_eq!(
            update("<tiff:Orientation>8</tiff:Orientation>7").unwrap(),
            "<tiff:Orientation>1</tiff:Orientation>7"
        );
        assert_eq!(update("tiff:Orientation"), Some("tiff:Orientation".into()));
        assert_eq!(update("<xmpGImg:image>"), None);
    }
}
