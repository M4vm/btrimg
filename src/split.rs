//! Makes several images from one source of rows.
//!
//! The first to ask for a row makes the source move on, and that feeds all of
//! them. So one image streams, and the finished rows of the others wait in
//! memory until they are collected.

use std::cell::RefCell;
use std::rc::Rc;

use crate::alpha::{flat_format, flatten, premultiply, Unpremultiply};
use crate::deep::AnyScaler;
use crate::limits::Budget;
use crate::resize::{Queue, Window};
use crate::row::{ImageInfo, PixelFormat, RowSource};
use crate::Result;

/// One of the images to make.
pub(crate) struct Want {
    /// Put images with alpha on this colour.
    pub background: Option<[u8; 3]>,
    /// The windows to use and the size to give them. `None` keeps the rows.
    pub resize: Option<((Window, Window), usize, usize)>,
}

/// What happens to a row before it is resized. Doing it once is enough for all
/// images that need the same.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Prepare {
    Nothing,
    Premultiply,
    Flatten([u8; 3]),
}

struct Branch {
    prepare: Prepare,
    scaler: Option<AnyScaler>,
    rows: Queue,
}

struct Shared {
    source: Box<dyn RowSource>,
    format: PixelFormat,
    branches: Vec<Branch>,
    prepared: Vec<u8>,
}

impl Shared {
    fn feed_all(&mut self) -> Result<()> {
        let row = self.source.next_row()?;
        for i in 0..self.branches.len() {
            let prepare = self.branches[i].prepare;
            if self.branches[..i].iter().any(|b| b.prepare == prepare) {
                continue;
            }
            let row = match prepare {
                Prepare::Nothing => row,
                Prepare::Premultiply => {
                    self.prepared.clear();
                    self.prepared.extend_from_slice(row);
                    premultiply(&mut self.prepared, self.format);
                    &self.prepared[..]
                }
                Prepare::Flatten(background) => {
                    flatten(row, self.format, background, &mut self.prepared);
                    &self.prepared[..]
                }
            };
            for branch in self.branches[i..]
                .iter_mut()
                .filter(|b| b.prepare == prepare)
            {
                match &mut branch.scaler {
                    Some(scaler) => scaler.feed(row, &mut branch.rows),
                    None => branch.rows.add().copy_from_slice(row),
                }
            }
        }
        Ok(())
    }
}

struct Output {
    shared: Rc<RefCell<Shared>>,
    index: usize,
    info: ImageInfo,
    row: Vec<u8>,
}

impl RowSource for Output {
    fn info(&self) -> ImageInfo {
        self.info
    }

    fn next_row(&mut self) -> Result<&[u8]> {
        let shared = &mut *self.shared.borrow_mut();
        while shared.branches[self.index].rows.is_empty() {
            shared.feed_all()?;
        }
        self.row
            .copy_from_slice(shared.branches[self.index].rows.take());
        Ok(&self.row)
    }
}

/// `first` is the image that will be read first. The others are kept in memory.
pub(crate) fn split(
    source: Box<dyn RowSource>,
    wants: &[Want],
    first: usize,
    budget: &mut Budget,
) -> Result<Vec<Box<dyn RowSource>>> {
    let from = source.info();
    let mut branches = Vec::new();
    let mut infos = Vec::new();
    for (i, want) in wants.iter().enumerate() {
        let (prepare, format) = match (want.background, want.resize) {
            _ if !from.format.has_alpha() => (Prepare::Nothing, from.format),
            (Some(bg), _) => (Prepare::Flatten(bg), flat_format(from.format, bg)),
            (None, Some(_)) => (Prepare::Premultiply, from.format),
            (None, None) => (Prepare::Nothing, from.format),
        };
        let (scaler, width, height) = match want.resize {
            Some((windows, width, height)) => {
                let from = ImageInfo { format, ..from };
                let scaler = AnyScaler::new(from, windows, width, height, budget)?;
                (Some(scaler), width, height)
            }
            None => (None, from.width, from.height),
        };
        let info = ImageInfo {
            width,
            height,
            format,
        };
        let mut rows = Queue::new(info.row_len());
        if i != first {
            rows.reserve(height, budget)?;
        }
        branches.push(Branch {
            prepare,
            scaler,
            rows,
        });
        infos.push(info);
    }
    let premultiplied: Vec<bool> = branches
        .iter()
        .map(|b| b.prepare == Prepare::Premultiply)
        .collect();
    let shared = Rc::new(RefCell::new(Shared {
        source,
        format: from.format,
        branches,
        prepared: Vec::new(),
    }));
    let outputs = infos.into_iter().zip(premultiplied).enumerate();
    Ok(outputs
        .map(|(index, (info, premultiplied))| {
            let output = Output {
                shared: Rc::clone(&shared),
                index,
                info,
                row: vec![0; info.row_len()],
            };
            if premultiplied {
                Box::new(Unpremultiply::new(output)) as Box<dyn RowSource>
            } else {
                Box::new(output)
            }
        })
        .collect())
}
