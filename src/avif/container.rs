//! The boxes around the AV1 data in an AVIF file.

use std::collections::BTreeMap;
use std::io::{BufRead, Read, Seek, SeekFrom, Write};
use std::rc::Rc;

use crate::crop::Rect;
use crate::limits::Budget;
use crate::metadata::Metadata;
use crate::orient::Orientation;
use crate::profile;
use crate::{Error, Result};

/// The boxes that describe the file are held in memory. The largest thing in them
/// is a colour profile.
const MAX_META: u64 = 3 * profile::MAX_LEN as u64;

/// The most that the headers of an AV1 stream can take. Far more than they need.
const MAX_HEADERS: usize = 4096;

const XMP_TYPE: &[u8] = b"application/rdf+xml";

/// How the type of an alpha picture is written.
const ALPHA: [&[u8]; 2] = [
    b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0",
    b"urn:mpeg:hevc:2015:auxid:1\0",
];

pub(super) fn damaged(what: &str) -> Error {
    Error::Decode(format!("damaged AVIF: {what}"))
}

pub(super) fn unsupported(what: &str) -> Error {
    Error::Decode(format!("AVIF with {what} is not supported"))
}

/// Whether the start of a file says that it is an AVIF. The types it lists can be
/// anywhere in the first box, so pass more than a few bytes.
pub(crate) fn is_avif(start: &[u8]) -> bool {
    let Some((len, rest)) = start.split_first_chunk() else {
        return false;
    };
    let Some(brands) = rest.strip_prefix(b"ftyp") else {
        return false;
    };
    let len = (u32::from_be_bytes(*len) as usize).saturating_sub(8);
    let brands = &brands[..len.min(brands.len())];
    let (major, others) = brands.split_at(brands.len().min(8));
    // A version comes after the first one.
    let all = major.chunks_exact(4).take(1).chain(others.chunks_exact(4));
    all.into_iter().any(|b| b == b"avif" || b == b"avis")
}

/// Reads big-endian numbers from a box.
struct Bytes<'a>(&'a [u8]);

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (taken, rest) = self
            .0
            .split_at_checked(n)
            .ok_or_else(|| damaged("a box is cut off"))?;
        self.0 = rest;
        Ok(taken)
    }

    /// A number of up to 8 bytes.
    fn number(&mut self, bytes: usize) -> Result<u64> {
        let bytes = self.take(bytes)?;
        Ok(bytes.iter().fold(0, |n, &b| n << 8 | u64::from(b)))
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.number(1)? as u8)
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(self.number(2)? as u16)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(self.number(4)? as u32)
    }

    /// The version and flags that many boxes start with.
    fn version(&mut self) -> Result<(u8, u32)> {
        let n = self.u32()?;
        Ok(((n >> 24) as u8, n & 0xFF_FFFF))
    }

    /// The name and content of the next box in here.
    fn next_box(&mut self) -> Result<Option<([u8; 4], Bytes<'a>)>> {
        if self.0.is_empty() {
            return Ok(None);
        }
        let len = self.u32()?;
        let kind = self.take(4)?.try_into().expect("four bytes were taken");
        let len = match len {
            0 => self.0.len(),
            1 => usize::try_from(self.number(8)?)
                .unwrap_or(usize::MAX)
                .checked_sub(16)
                .ok_or_else(|| damaged("a box is too short"))?,
            n => (n as usize)
                .checked_sub(8)
                .ok_or_else(|| damaged("a box is too short"))?,
        };
        Ok(Some((kind, Bytes(self.take(len)?))))
    }
}

/// How the numbers in a picture stand for colours, as in ITU-T H.273.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Colour {
    pub primaries: u16,
    pub transfer: u16,
    pub matrix: u16,
    pub full_range: bool,
}

/// Something that is said about an item.
#[derive(Clone, Debug)]
enum Property {
    Size(u32, u32),
    /// The headers of the AV1 data, and whether it is gray.
    Config {
        obus: Rc<[u8]>,
        gray: bool,
    },
    Colour(Colour),
    Profile(Vec<u8>),
    Alpha,
    /// Width, height and offset of the part to show, all as fractions.
    Crop([u32; 8]),
    Turn(Orientation),
    /// Which of several qualities or views to use.
    Layer(u16),
    View(u8),
    /// Does not matter for decoding.
    Ignored,
    Unknown,
}

impl Property {
    fn read(kind: [u8; 4], mut data: Bytes) -> Result<Self> {
        Ok(match &kind {
            b"ispe" => {
                data.version()?;
                Property::Size(data.u32()?, data.u32()?)
            }
            b"av1C" => {
                let start = data.take(4)?;
                if start[0] != 0x81 {
                    return Err(unsupported("an unknown version of AV1"));
                }
                if data.0.len() > MAX_HEADERS {
                    return Err(damaged("its AV1 header is too long"));
                }
                Property::Config {
                    gray: start[2] & 0x10 != 0,
                    obus: data.0.into(),
                }
            }
            b"colr" => match data.take(4)? {
                b"nclx" => Property::Colour(Colour {
                    primaries: data.u16()?,
                    transfer: data.u16()?,
                    matrix: data.u16()?,
                    full_range: data.u8()? & 0x80 != 0,
                }),
                b"prof" | b"rICC" if data.0.len() <= profile::MAX_LEN => {
                    Property::Profile(data.0.to_vec())
                }
                _ => Property::Ignored,
            },
            b"auxC" => {
                data.version()?;
                if ALPHA.iter().any(|name| data.0.starts_with(name)) {
                    Property::Alpha
                } else {
                    Property::Ignored
                }
            }
            b"clap" => {
                let mut numbers = [0; 8];
                for n in &mut numbers {
                    *n = data.u32()?;
                }
                Property::Crop(numbers)
            }
            // Quarter turns to the left.
            b"irot" => Property::Turn(Orientation::from_exif_value(
                [1, 8, 3, 6][usize::from(data.u8()? & 3)],
            )),
            // Swaps top and bottom, or left and right.
            b"imir" => Property::Turn(Orientation::from_exif_value(
                [4, 2][usize::from(data.u8()? & 1)],
            )),
            b"lsel" => Property::Layer(data.u16()?),
            b"a1op" => Property::View(data.u8()?),
            b"pixi" | b"pasp" | b"clli" | b"mdcv" | b"a1lx" => Property::Ignored,
            _ => Property::Unknown,
        })
    }
}

/// Where the content of an item is: offsets and lengths, either in the file or in
/// the box for small items.
#[derive(Clone, Debug, Default)]
struct Place {
    in_meta: bool,
    parts: Vec<(u64, u64)>,
}

#[derive(Debug, Default)]
struct Item {
    kind: [u8; 4],
    is_xmp: bool,
    /// It is encrypted, or needs something that is not known here.
    unusable: bool,
    place: Rc<Place>,
    /// Positions in the list of properties.
    properties: Vec<usize>,
}

/// All that the file says about its items.
#[derive(Default)]
struct Meta {
    primary: Option<u32>,
    items: BTreeMap<u32, Item>,
    /// What kind, from which item, and to which ones.
    references: Vec<([u8; 4], u32, Vec<u32>)>,
    properties: Vec<Property>,
    small: Vec<u8>,
}

impl Meta {
    fn read(mut data: Bytes) -> Result<Self> {
        let mut meta = Self::default();
        data.version()?;
        while let Some((kind, mut data)) = data.next_box()? {
            match &kind {
                b"hdlr" => {
                    data.take(8)?;
                    if data.take(4)? != b"pict" {
                        return Err(damaged("it does not hold pictures"));
                    }
                }
                b"pitm" => {
                    let (version, _) = data.version()?;
                    meta.primary = Some(id(&mut data, version != 0)?);
                }
                b"iinf" => {
                    let (version, _) = data.version()?;
                    data.take(if version == 0 { 2 } else { 4 })?;
                    while let Some((kind, data)) = data.next_box()? {
                        if kind == *b"infe" {
                            meta.add_item(data)?;
                        }
                    }
                }
                b"iloc" => meta.read_places(data)?,
                b"iref" => {
                    let (version, _) = data.version()?;
                    while let Some((kind, mut data)) = data.next_box()? {
                        let from = id(&mut data, version != 0)?;
                        let count = data.u16()?;
                        let to: Result<_> =
                            (0..count).map(|_| id(&mut data, version != 0)).collect();
                        meta.references.push((kind, from, to?));
                    }
                }
                b"iprp" => meta.read_properties(data)?,
                b"idat" => meta.small = data.0.to_vec(),
                _ => {}
            }
        }
        Ok(meta)
    }

    fn add_item(&mut self, mut data: Bytes) -> Result<()> {
        let (version, _) = data.version()?;
        // Older ones have no type.
        if version < 2 {
            return Ok(());
        }
        let id = id(&mut data, version > 2)?;
        let protected = data.u16()? != 0;
        let kind = data.take(4)?.try_into().expect("four bytes were taken");
        let item = self.items.entry(id).or_default();
        item.kind = kind;
        // A name, then the type.
        let mut texts = data.0.split(|&b| b == 0);
        item.is_xmp = kind == *b"mime" && texts.nth(1) == Some(XMP_TYPE);
        item.unusable |= protected;
        Ok(())
    }

    fn read_places(&mut self, mut data: Bytes) -> Result<()> {
        let (version, _) = data.version()?;
        let sizes = data.u16()?;
        let [offset, len, base, index] = [12, 8, 4, 0].map(|n| usize::from(sizes >> n & 15));
        let index = if version == 0 { 0 } else { index };
        // Without lengths, a list of any size would take no room.
        if version > 2
            || len == 0
            || [offset, len, base, index]
                .iter()
                .any(|n| ![0, 4, 8].contains(n))
        {
            return Err(damaged("invalid positions of items"));
        }
        let count = if version < 2 {
            data.u16()?.into()
        } else {
            data.u32()?
        };
        for _ in 0..count {
            let id = id(&mut data, version == 2)?;
            let method = if version == 0 { 0 } else { data.u16()? & 15 };
            let elsewhere = data.u16()? != 0;
            let base = data.number(base)?;
            let mut place = Place {
                in_meta: method == 1,
                parts: Vec::new(),
            };
            for _ in 0..data.u16()? {
                data.take(index)?;
                let start = base.checked_add(data.number(offset)?);
                let start = start.ok_or_else(|| damaged("invalid positions of items"))?;
                let len = data.number(len)?;
                if len > 0 {
                    place.parts.push((start, len));
                }
            }
            if !elsewhere && method < 2 {
                self.items.entry(id).or_default().place = Rc::new(place);
            }
        }
        Ok(())
    }

    fn read_properties(&mut self, mut data: Bytes) -> Result<()> {
        while let Some((kind, mut data)) = data.next_box()? {
            if kind == *b"ipco" {
                while let Some((kind, data)) = data.next_box()? {
                    self.properties.push(Property::read(kind, data)?);
                }
            } else if kind == *b"ipma" {
                let (version, flags) = data.version()?;
                for _ in 0..data.u32()? {
                    let id = id(&mut data, version != 0)?;
                    for _ in 0..data.u8()? {
                        let n = if flags & 1 == 0 {
                            let n = data.u8()?;
                            u16::from(n & 0x80) << 8 | u16::from(n & 0x7F)
                        } else {
                            data.u16()?
                        };
                        let (essential, n) = (n & 0x8000 != 0, usize::from(n & 0x7FFF));
                        let Some(n) = n.checked_sub(1) else {
                            continue;
                        };
                        let property = self.properties.get(n);
                        let property = property.ok_or_else(|| damaged("a property is missing"))?;
                        let item = self.items.entry(id).or_default();
                        if matches!(property, Property::Unknown) {
                            // The picture would come out wrong.
                            if essential {
                                item.unusable = true;
                            }
                            continue;
                        }
                        item.properties.push(n);
                    }
                }
            }
        }
        Ok(())
    }

    fn item(&self, id: u32) -> Result<&Item> {
        let item = self.items.get(&id);
        let item = item.ok_or_else(|| damaged("an item is missing"))?;
        if item.unusable {
            return Err(unsupported("something unknown in it"));
        }
        Ok(item)
    }

    fn properties<'a>(&'a self, item: &'a Item) -> impl Iterator<Item = &'a Property> {
        item.properties.iter().map(|&n| &self.properties[n])
    }

    fn size(&self, item: &Item) -> Result<(usize, usize)> {
        let size = self.properties(item).find_map(|p| match p {
            Property::Size(w, h) => Some((*w as usize, *h as usize)),
            _ => None,
        });
        match size {
            Some((0, _) | (_, 0)) => Err(Error::Decode("image has a zero dimension".into())),
            Some(size) => Ok(size),
            None => Err(damaged("the size is missing")),
        }
    }

    /// What items the item with this number refers to.
    fn references(&self, kind: &[u8; 4], from: u32) -> impl Iterator<Item = u32> + '_ {
        let kind = *kind;
        let matching = move |r: &&([u8; 4], u32, Vec<u32>)| r.0 == kind && r.1 == from;
        self.references
            .iter()
            .filter(matching)
            .flat_map(|r| r.2.iter().copied())
    }

    /// What there is to say about a picture. Leaves out what cannot be read.
    fn exif_and_xmp(
        &self,
        id: u32,
        input: &mut (impl BufRead + Seek),
    ) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
        let mut read = |wanted: fn(&Item) -> bool| {
            let links = self.references.iter().filter(|r| r.0 == *b"cdsc");
            let items = links.filter(|r| r.2.contains(&id));
            let mut items = items.filter_map(|r| self.items.get(&r.1));
            let item = items.find(|i| wanted(i) && !i.unusable)?;
            if item.place.len() > profile::MAX_LEN as u64 {
                return None;
            }
            item.place.read(input, &self.small, u64::MAX).ok()
        };
        let exif = read(|i| i.kind == *b"Exif").and_then(|data| {
            // It starts with how much to skip.
            let (skip, rest) = data.split_first_chunk()?;
            Some(rest.get(u32::from_be_bytes(*skip) as usize..)?.to_vec())
        });
        (exif, read(|i| i.is_xmp))
    }

    /// A picture that is stored whole, or as a grid.
    fn picture(&self, id: u32, input: &mut (impl BufRead + Seek)) -> Result<Picture> {
        let item = self.item(id)?;
        let (width, height) = self.size(item)?;
        let (ids, columns, tile) = match &item.kind {
            b"av01" => (vec![id], 1, (width, height)),
            b"grid" => {
                let data = item.place.read(input, &self.small, 12)?;
                let mut data = Bytes(&data);
                data.u8()?;
                let wide = data.u8()? & 1 != 0;
                let (rows, columns) = (usize::from(data.u8()?) + 1, usize::from(data.u8()?) + 1);
                let bytes = if wide { 4 } else { 2 };
                let size = (data.number(bytes)?, data.number(bytes)?);
                let ids: Vec<u32> = self.references(b"dimg", id).collect();
                if size != (width as u64, height as u64) || ids.len() != rows * columns {
                    return Err(damaged("invalid grid"));
                }
                let (w, h) = self.size(self.item(ids[0])?)?;
                // They have to cover the picture, and all be needed.
                let covers = |n: usize, side: usize, all: usize| {
                    let end = n.saturating_mul(side);
                    end >= all && end - side < all
                };
                if !covers(columns, w, width) || !covers(rows, h, height) {
                    return Err(damaged("the grid and the picture differ in size"));
                }
                (ids, columns, (w, h))
            }
            _ => return Err(unsupported("this kind of picture")),
        };
        let mut gray = None;
        let mut tiles = Vec::with_capacity(ids.len());
        for id in ids {
            let item = self.item(id)?;
            if item.kind != *b"av01" || self.size(item)? != tile {
                return Err(damaged("the tiles differ"));
            }
            let (mut config, mut layer) = (None, None);
            for property in self.properties(item) {
                match property {
                    Property::Config { gray, obus } => config = Some((*gray, obus)),
                    // This one means the last layer.
                    Property::Layer(0xFFFF) => {}
                    Property::Layer(n) => layer = Some(*n),
                    Property::View(n) if *n != 0 => return Err(unsupported("several views")),
                    _ => {}
                }
            }
            let (is_gray, config) = config.ok_or_else(|| damaged("the AV1 header is missing"))?;
            if *gray.get_or_insert(is_gray) != is_gray {
                return Err(damaged("the tiles differ"));
            }
            tiles.push(Tile {
                place: Rc::clone(&item.place),
                config: Rc::clone(config),
                layer,
            });
        }
        Ok(Picture {
            width,
            height,
            gray: gray.unwrap_or(false),
            columns,
            tile,
            tiles,
        })
    }
}

fn id(data: &mut Bytes, wide: bool) -> Result<u32> {
    if wide {
        data.u32()
    } else {
        Ok(data.u16()?.into())
    }
}

impl Place {
    fn len(&self) -> u64 {
        self.parts.iter().fold(0, |n, p| n.saturating_add(p.1))
    }

    /// Reads up to `max` bytes.
    fn read(&self, input: &mut (impl BufRead + Seek), small: &[u8], max: u64) -> Result<Vec<u8>> {
        let cut_off = || damaged("the file is cut off");
        // The lengths may be a lie, so look before making room. Parts could
        // repeat, so their sum counts too.
        let end = if self.in_meta {
            small.len() as u64
        } else {
            input.seek(SeekFrom::End(0))?
        };
        if self.len() > end {
            return Err(cut_off());
        }
        let mut data = Vec::new();
        for &(start, len) in &self.parts {
            let len = len.min(max - data.len() as u64);
            if start.checked_add(len).is_none_or(|n| n > end) {
                return Err(cut_off());
            }
            if self.in_meta {
                data.extend(&small[start as usize..][..len as usize]);
            } else {
                input.seek(SeekFrom::Start(start))?;
                let before = data.len() as u64;
                input.by_ref().take(len).read_to_end(&mut data)?;
                if data.len() as u64 != before + len {
                    return Err(cut_off());
                }
            }
        }
        Ok(data)
    }
}

/// One AV1 image.
pub(super) struct Tile {
    place: Rc<Place>,
    /// Headers that may be left out of the image data.
    pub config: Rc<[u8]>,
    /// The layer to use, if it is not the last.
    pub layer: Option<u16>,
}

/// A picture made of one or more tiles, all of the same size.
pub(super) struct Picture {
    pub width: usize,
    pub height: usize,
    pub gray: bool,
    pub columns: usize,
    pub tile: (usize, usize),
    pub tiles: Vec<Tile>,
}

/// What a file says about its picture, before decoding.
pub(crate) struct File {
    pub(super) colour: Picture,
    pub(super) alpha: Option<Picture>,
    /// The colours were multiplied by the alpha.
    pub(super) premultiplied: bool,
    /// The part of the picture to show.
    pub(super) rect: Rect,
    pub(super) stated: Option<Colour>,
    /// Not checked. EXIF and XMP are only there if they were asked for.
    pub(super) metadata: Metadata,
    pub(super) orientation: Orientation,
    small: Vec<u8>,
}

impl File {
    pub(crate) fn read(input: &mut (impl BufRead + Seek), want_metadata: bool) -> Result<Self> {
        let meta = find_meta(input)?;
        let meta = Meta::read(Bytes(&meta))?;
        let id = meta
            .primary
            .ok_or_else(|| damaged("there is no picture in it"))?;
        let colour = meta.picture(id, input)?;

        let mut alpha = None;
        for (kind, from, to) in &meta.references {
            if kind == b"auxl" && to.contains(&id) {
                let item = meta.item(*from)?;
                if meta.properties(item).any(|p| matches!(p, Property::Alpha)) {
                    alpha = Some(*from);
                    break;
                }
            }
        }
        let premultiplied = alpha.is_some_and(|a| meta.references(b"prem", id).any(|to| to == a));
        let alpha = alpha.map(|a| meta.picture(a, input)).transpose()?;
        let size = (colour.width, colour.height);
        if alpha.as_ref().is_some_and(|a| (a.width, a.height) != size) {
            return Err(unsupported("transparency of another size"));
        }

        let mut file = Self {
            rect: Rect {
                x: 0,
                y: 0,
                width: size.0,
                height: size.1,
            },
            colour,
            alpha,
            premultiplied,
            stated: None,
            metadata: Metadata::default(),
            orientation: Orientation::default(),
            small: Vec::new(),
        };
        // They apply in the order they are listed.
        for property in meta.properties(meta.item(id)?) {
            match property {
                Property::Colour(c) => file.stated = Some(*c),
                Property::Profile(p) => file.metadata.profile = Some(p.clone()),
                Property::Turn(turn) => file.orientation = file.orientation.then(*turn),
                Property::Crop(numbers) => file.rect = crop(numbers, size)?,
                _ => {}
            }
        }
        if want_metadata {
            (file.metadata.exif, file.metadata.xmp) = meta.exif_and_xmp(id, input);
        }
        file.small = meta.small;
        // Tiles can share their data, so a small file could keep us reading forever.
        // No real one needs this much.
        for picture in [Some(&file.colour), file.alpha.as_ref()]
            .into_iter()
            .flatten()
        {
            let pixels = picture.tile.0.saturating_mul(picture.tile.1) as u64;
            let most = pixels.saturating_mul(8).saturating_add(MAX_HEADERS as u64);
            if picture.tiles.iter().any(|t| t.place.len() > most) {
                return Err(damaged("too much data for its size"));
            }
        }
        Ok(file)
    }

    /// The bytes that [`read_tile`](Self::read_tile) needs at most.
    pub(super) fn largest_tile(&self) -> usize {
        let pictures = [Some(&self.colour), self.alpha.as_ref()];
        let tiles = pictures.into_iter().flatten().flat_map(|p| &p.tiles);
        let len = tiles.map(|t| t.place.len()).max().unwrap_or(0);
        usize::try_from(len).unwrap_or(usize::MAX)
    }

    pub(super) fn read_tile(
        &self,
        tile: &Tile,
        input: &mut (impl BufRead + Seek),
    ) -> Result<Vec<u8>> {
        tile.place.read(input, &self.small, u64::MAX)
    }
}

/// The content of the box that describes the file.
fn find_meta(input: &mut (impl BufRead + Seek)) -> Result<Vec<u8>> {
    let end = input.seek(SeekFrom::End(0))?;
    let mut start = 0u64;
    loop {
        if start >= end {
            return Err(damaged("there is no still picture in it"));
        }
        input.seek(SeekFrom::Start(start))?;
        let mut header = Vec::new();
        input.by_ref().take(16).read_to_end(&mut header)?;
        let mut data = Bytes(&header);
        let (Ok(len), Ok(kind)) = (data.u32(), data.take(4)) else {
            return Err(damaged("there is no still picture in it"));
        };
        let (header, len) = match len {
            0 => (8, u64::MAX),
            1 => (16, data.number(8)?),
            n => (8, n.into()),
        };
        if len < header {
            return Err(damaged("a box is too short"));
        }
        if kind == b"meta" {
            let len = len - header;
            input.seek(SeekFrom::Start(start + header))?;
            let mut meta = Vec::new();
            input.take(len.min(MAX_META + 1)).read_to_end(&mut meta)?;
            if meta.len() as u64 > MAX_META {
                return Err(Error::LimitExceeded(
                    "the AVIF metadata is too large".into(),
                ));
            }
            return Ok(meta);
        }
        start = start
            .checked_add(len)
            .ok_or_else(|| damaged("there is no picture in it"))?;
    }
}

/// The part that a file asks to show.
fn crop(numbers: &[u32; 8], (width, height): (usize, usize)) -> Result<Rect> {
    let side = |n: &[u32], offset: &[u32], all: usize| {
        let len = f64::from(n[0]) / f64::from(n[1]);
        // Counted from the middle.
        let offset = f64::from(offset[0] as i32) / f64::from(offset[1]);
        let start = (all as f64 - len) / 2.0 + offset;
        // Also refuses what is not a number.
        (len >= 1.0 && start >= 0.0 && start.floor() + len.floor() <= all as f64)
            .then_some((start as usize, len as usize))
    };
    let x = side(&numbers[0..2], &numbers[4..6], width);
    let y = side(&numbers[2..4], &numbers[6..8], height);
    let ((x, width), (y, height)) = x.zip(y).ok_or_else(|| damaged("invalid crop"))?;
    Ok(Rect {
        x,
        y,
        width,
        height,
    })
}

/// An AV1 image to write.
pub(super) struct Stream {
    /// The content of its `av1C` box.
    pub config: Vec<u8>,
    pub data: Vec<u8>,
    pub channels: u8,
}

fn make(kind: &[u8; 4], parts: &[&[u8]]) -> Result<Vec<u8>> {
    let len = 8 + parts.iter().map(|p| p.len()).sum::<usize>();
    let len = u32::try_from(len).map_err(|_| too_large())?;
    let mut out = len.to_be_bytes().to_vec();
    out.extend(kind);
    parts.iter().for_each(|p| out.extend(*p));
    Ok(out)
}

/// The properties that turn a picture this way.
fn turn(orientation: Orientation) -> Result<Vec<Vec<u8>>> {
    for angle in 0..4 {
        for mirror in [None, Some(0), Some(1)] {
            let boxes = [(b"irot", Some(angle).filter(|&a| a > 0)), (b"imir", mirror)];
            let boxes = boxes.iter().filter_map(|&(kind, n)| Some((kind, n?)));
            let mut all = Orientation::default();
            let mut out = Vec::new();
            for (kind, n) in boxes {
                if let Property::Turn(turn) = Property::read(*kind, Bytes(&[n]))? {
                    all = all.then(turn);
                }
                out.push(make(kind, &[&[n]])?);
            }
            if all == orientation {
                return Ok(out);
            }
        }
    }
    unreachable!("these make all eight orientations")
}

fn too_large() -> Error {
    Error::Encode("the result is too large for AVIF".into())
}

/// Writes a file with one picture.
pub(super) fn write(
    mut writer: impl Write,
    (width, height): (usize, usize),
    colour: &Stream,
    alpha: Option<&Stream>,
    meaning: Colour,
    metadata: &Metadata,
) -> Result<()> {
    const PLAIN: &[u8] = &[0; 4];
    let ftyp = make(b"ftyp", &[b"avif", PLAIN, b"avifmif1miaf"])?;

    let mut properties = Vec::new();
    let mut count = 0;
    let mut add = |property: Vec<u8>| {
        properties.extend(property);
        count += 1;
        count
    };
    let size = [width as u32, height as u32].map(u32::to_be_bytes).concat();
    let size = add(make(b"ispe", &[PLAIN, &size])?);
    // The high bit says that a reader has to know this one.
    let mut streams = vec![vec![size]];
    for (i, stream) in [Some(colour), alpha].into_iter().flatten().enumerate() {
        if i > 0 {
            streams.push(vec![size]);
        }
        let depths = vec![8; stream.channels.into()];
        streams[i].push(add(make(b"pixi", &[PLAIN, &[stream.channels], &depths])?));
        streams[i].push(add(make(b"av1C", &[&stream.config])?) | 0x80);
    }
    let codes = [meaning.primaries, meaning.transfer, meaning.matrix];
    let codes = codes.map(u16::to_be_bytes).concat();
    let range = [u8::from(meaning.full_range) << 7];
    streams[0].push(add(make(b"colr", &[b"nclx", &codes, &range])?));
    if let Some(profile) = &metadata.profile {
        streams[0].push(add(make(b"colr", &[b"prof", profile])?));
    }
    // Both parts have to be turned.
    for property in turn(metadata.orientation)? {
        let n = add(property) | 0x80;
        streams.iter_mut().for_each(|s| s.push(n));
    }
    if alpha.is_some() {
        streams[1].push(add(make(b"auxC", &[PLAIN, ALPHA[0]])?));
    }

    let number = |n: usize| [0, n as u8];
    let mut items = Vec::new();
    let mut links = Vec::new();
    for (i, list) in streams.iter().enumerate() {
        let start = [2, 0, 0, i as u8, 0, i as u8 + 1, 0, 0];
        items.extend(make(b"infe", &[&start, b"av01\0"])?);
        links.extend(number(i + 1));
        links.push(list.len() as u8);
        links.extend(list);
    }
    // All that goes behind the boxes, in the order of the numbers.
    let pictures = number(streams.len());
    let mut contents = vec![&colour.data];
    contents.extend(alpha.map(|a| &a.data));
    let exif = metadata.exif.as_ref().map(|e| [PLAIN, e].concat());
    let mut described = Vec::new();
    for (content, kind) in [
        (&exif, &b"Exif\0"[..]),
        (&metadata.xmp, b"mime\0application/rdf+xml\0"),
    ] {
        let Some(content) = content else { continue };
        contents.push(content);
        let id = number(contents.len());
        items.extend(make(b"infe", &[&[2, 0, 0, 1], &id, &[0, 0], kind])?);
        described.extend(make(b"cdsc", &[&id, &number(1), &number(1)])?);
    }
    let count = number(contents.len());
    let meta = |mut start: usize| -> Result<Vec<u8>> {
        let mut places = [0x44, 0].to_vec();
        places.extend(count);
        for (i, content) in contents.iter().enumerate() {
            places.extend(number(i + 1));
            places.extend([0, 0, 0, 1]);
            for n in [start, content.len()] {
                let n = u32::try_from(n).map_err(|_| too_large())?;
                places.extend(n.to_be_bytes());
            }
            start += content.len();
        }
        let mut boxes = vec![
            make(b"hdlr", &[PLAIN, PLAIN, b"pict", &[0; 13]])?,
            make(b"pitm", &[PLAIN, &number(1)])?,
            make(b"iloc", &[PLAIN, &places])?,
            make(b"iinf", &[PLAIN, &count, &items])?,
        ];
        let mut references = described.clone();
        if alpha.is_some() {
            // From the second to one, the first.
            references.extend(make(b"auxl", &[&number(2), &number(1), &number(1)])?);
        }
        if !references.is_empty() {
            boxes.push(make(b"iref", &[PLAIN, &references])?);
        }
        let links = make(b"ipma", &[PLAIN, &[0, 0], &pictures, &links])?;
        boxes.push(make(b"iprp", &[&make(b"ipco", &[&properties])?, &links])?);
        make(b"meta", &[PLAIN, &boxes.concat()])
    };
    // The positions do not change the length.
    let start = ftyp.len() + meta(0)?.len() + 8;
    writer.write_all(&ftyp)?;
    writer.write_all(&meta(start)?)?;
    let len = 8 + contents.iter().map(|c| c.len()).sum::<usize>();
    let len = u32::try_from(len).map_err(|_| too_large())?;
    writer.write_all(&len.to_be_bytes())?;
    writer.write_all(b"mdat")?;
    for content in contents {
        writer.write_all(content)?;
    }
    Ok(())
}

/// Makes room for what the file holds outside the pictures.
pub(super) fn claim(file: &File, budget: &mut Budget) -> Result<()> {
    budget.claim(&[file.small.len()])?;
    budget.claim(&[file.largest_tile()])
}
