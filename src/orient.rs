use crate::crop::Rect;
use crate::limits::Budget;
use crate::row::{ImageInfo, RowSource};
use crate::Result;

/// How stored pixels map to the upright picture: output `(x, y)` comes from
/// stored `(x, y)`, or `(y, x)` when transposed, then mirrored on either
/// stored axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Orientation {
    pub transpose: bool,
    flip_x: bool,
    flip_y: bool,
}

impl Orientation {
    #[cfg(test)]
    pub(crate) const UPRIGHT: Self = Self {
        transpose: false,
        flip_x: false,
        flip_y: false,
    };

    /// From an EXIF orientation value. Unknown values mean upright.
    pub(crate) fn from_exif_value(value: u16) -> Self {
        let (transpose, flip_x, flip_y) = match value {
            2 => (false, true, false),
            3 => (false, true, true),
            4 => (false, false, true),
            5 => (true, false, false),
            6 => (true, false, true),
            7 => (true, true, true),
            8 => (true, true, false),
            _ => (false, false, false),
        };
        Self {
            transpose,
            flip_x,
            flip_y,
        }
    }

    /// The EXIF value, from 1 to 8.
    pub(crate) fn exif_value(self) -> u8 {
        (1..=8)
            .find(|&v| Self::from_exif_value(v.into()) == self)
            .unwrap_or(1)
    }

    /// Reads the orientation tag from an EXIF block. Damaged EXIF data is
    /// common, so anything unreadable means upright.
    pub(crate) fn from_exif(exif: &[u8]) -> Self {
        orientation_tag(exif).map_or(Self::default(), Self::from_exif_value)
    }

    /// Swaps a pair of sides between stored and upright space.
    pub(crate) fn swap<T>(self, (w, h): (T, T)) -> (T, T) {
        if self.transpose {
            (h, w)
        } else {
            (w, h)
        }
    }

    /// This, followed by another one.
    pub(crate) fn then(self, next: Self) -> Self {
        // The axes of the second one are those of the turned picture.
        let (flip_x, flip_y) = self.swap((next.flip_x, next.flip_y));
        Self {
            transpose: self.transpose != next.transpose,
            flip_x: self.flip_x != flip_x,
            flip_y: self.flip_y != flip_y,
        }
    }

    /// Converts a rectangle in the upright picture to stored coordinates.
    pub(crate) fn to_stored(self, rect: Rect, (width, height): (usize, usize)) -> Rect {
        let (mut x, mut y) = self.swap((rect.x, rect.y));
        let (w, h) = self.swap((rect.width, rect.height));
        if self.flip_x {
            x = width - x - w;
        }
        if self.flip_y {
            y = height - y - h;
        }
        Rect {
            x,
            y,
            width: w,
            height: h,
        }
    }
}

fn orientation_tag(exif: &[u8]) -> Option<u16> {
    let tiff = exif.strip_prefix(b"Exif\0\0").unwrap_or(exif);
    let little = match tiff.get(..4)? {
        b"II*\0" => true,
        b"MM\0*" => false,
        _ => return None,
    };
    let u16_at = |i: usize| {
        let b = tiff.get(i..i.checked_add(2)?)?.try_into().ok()?;
        Some(if little {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    };
    let b = tiff.get(4..8)?.try_into().ok()?;
    let ifd = if little {
        u32::from_le_bytes(b)
    } else {
        u32::from_be_bytes(b)
    } as usize;
    let entries = ifd.checked_add(2)?;
    (0..usize::from(u16_at(ifd)?))
        .map_while(|i| entries.checked_add(i * 12))
        .find(|&entry| u16_at(entry) == Some(0x0112))
        .and_then(|entry| u16_at(entry.checked_add(8)?))
}

/// Turns the stored picture upright. Only a left-right mirror can stream;
/// everything else needs the last row or column first, so it holds the image.
pub(crate) struct Orient<S> {
    source: S,
    stored: ImageInfo,
    orientation: Orientation,
    image: Vec<u8>,
    row: Vec<u8>,
    y: usize,
}

impl<S: RowSource> Orient<S> {
    pub(crate) fn new(source: S, orientation: Orientation, budget: &mut Budget) -> Result<Self> {
        let stored = source.info();
        if orientation.transpose || orientation.flip_y {
            budget.claim(&[stored.row_len(), stored.height])?;
        }
        Ok(Self {
            source,
            stored,
            orientation,
            image: Vec::new(),
            row: Vec::new(),
            y: 0,
        })
    }
}

impl<S: RowSource> RowSource for Orient<S> {
    fn info(&self) -> ImageInfo {
        let (width, height) = self
            .orientation
            .swap((self.stored.width, self.stored.height));
        ImageInfo {
            width,
            height,
            ..self.stored
        }
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        let Orientation {
            transpose,
            flip_x,
            flip_y,
        } = self.orientation;
        let (len, bytes) = (self.stored.row_len(), self.stored.format.bytes());
        let y = self.y;
        self.y += 1;
        self.row.clear();

        if !transpose && !flip_y {
            let row = self.source.next_row()?;
            self.row.extend(row.chunks_exact(bytes).rev().flatten());
            return Ok(&self.row);
        }
        if self.image.is_empty() {
            self.image.reserve_exact(len * self.stored.height);
            for _ in 0..self.stored.height {
                self.image.extend_from_slice(self.source.next_row()?);
            }
        }
        if transpose {
            let x = if flip_x { self.stored.width - 1 - y } else { y };
            let column = self
                .image
                .chunks_exact(len)
                .map(|row| &row[x * bytes..][..bytes]);
            if flip_y {
                self.row.extend(column.rev().flatten());
            } else {
                self.row.extend(column.flatten());
            }
        } else {
            let row = &self.image[(self.stored.height - 1 - y) * len..][..len];
            if flip_x {
                self.row.extend(row.chunks_exact(bytes).rev().flatten());
            } else {
                self.row.extend_from_slice(row);
            }
        }
        Ok(&self.row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::limits::Limits;
    use crate::row::{PixelFormat, Pixels};

    fn oriented(value: u16) -> (usize, Vec<u8>) {
        // Stored as  1 2 3
        //            4 5 6
        let info = ImageInfo {
            width: 3,
            height: 2,
            format: PixelFormat::Luma,
        };
        let source = Pixels {
            info,
            data: vec![1, 2, 3, 4, 5, 6],
            y: 0,
        };
        let mut budget = Budget::new(Limits::default());
        let mut o = Orient::new(source, Orientation::from_exif_value(value), &mut budget).unwrap();
        let info = o.info();
        (
            info.width,
            (0..info.height)
                .flat_map(|_| o.next_row().unwrap().to_vec())
                .collect(),
        )
    }

    #[test]
    fn follows_the_exif_definitions() {
        assert_eq!(oriented(2), (3, vec![3, 2, 1, 6, 5, 4]));
        assert_eq!(oriented(3), (3, vec![6, 5, 4, 3, 2, 1]));
        assert_eq!(oriented(4), (3, vec![4, 5, 6, 1, 2, 3]));
        assert_eq!(oriented(5), (2, vec![1, 4, 2, 5, 3, 6]));
        // 6 needs a clockwise quarter turn, 8 a counter-clockwise one.
        assert_eq!(oriented(6), (2, vec![4, 1, 5, 2, 6, 3]));
        assert_eq!(oriented(7), (2, vec![6, 3, 5, 2, 4, 1]));
        assert_eq!(oriented(8), (2, vec![3, 6, 2, 5, 1, 4]));
    }

    #[test]
    fn maps_rectangles_like_pixels() {
        for value in 1..=8 {
            let o = Orientation::from_exif_value(value);
            let (width, pixels) = if value == 1 {
                (3, vec![1, 2, 3, 4, 5, 6])
            } else {
                oriented(value)
            };
            for (i, p) in pixels.iter().enumerate() {
                let r = o.to_stored(
                    Rect {
                        x: i % width,
                        y: i / width,
                        width: 1,
                        height: 1,
                    },
                    (3, 2),
                );
                assert_eq!(r.y * 3 + r.x + 1, usize::from(*p), "orientation {value}");
            }
        }
    }

    #[test]
    fn reads_the_tag_and_survives_garbage() {
        let le = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0";
        let be = b"Exif\0\0MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x08\0\0";
        assert_eq!(orientation_tag(le), Some(6));
        assert_eq!(orientation_tag(be), Some(8));
        for i in 0..le.len() {
            orientation_tag(&le[..i]);
        }
        assert_eq!(orientation_tag(b"II*\0\xff\xff\xff\xff"), None);
    }
}
