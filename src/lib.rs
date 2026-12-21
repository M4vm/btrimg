//! Row-by-row image processing with low, predictable memory use.
//!
//! Instead of decoding a whole picture, each stage pulls a few rows at a time
//! from the one before it:
//!
//! ```no_run
//! use btrimg::Fit;
//!
//! btrimg::open("in.jpg")
//!     .resize(800, 800, Fit::Inside)
//!     .jpeg(80)
//!     .save("out.jpg")?;
//! # Ok::<(), btrimg::Error>(())
//! ```
//!
//! It reads and writes JPEG and PNG, and can crop, resize with a Lanczos3
//! filter, and turn photos upright from their EXIF orientation. Colour profiles
//! are copied to the output, so wide-gamut photos keep their look.
//!
//! # On a server
//!
//! Images over a pixel or memory limit are refused before they are decoded, so
//! uploads can be passed in as they are. The error says whose fault a failure is:
//!
//! ```
//! use btrimg::{Error, Fit};
//!
//! fn thumbnail(upload: Vec<u8>) -> Result<Vec<u8>, (u16, String)> {
//!     btrimg::from_bytes(upload)
//!         .resize(400, 400, Fit::Cover)
//!         .max_memory(64 << 20)
//!         .jpeg(80)
//!         .to_bytes()
//!         .map_err(|e| match e {
//!             Error::Decode(_) => (415, e.to_string()),
//!             Error::LimitExceeded(_) => (413, e.to_string()),
//!             _ => (500, e.to_string()),
//!         })
//! }
//!
//! assert_eq!(thumbnail(b"not an image".to_vec()).unwrap_err().0, 415);
//! ```
//!
//! A pipeline runs on the thread that calls it and does not start others. Run
//! several at once to use more cores. In async code, use something like
//! `spawn_blocking`, as an image can take a tenth of a second or more.
//!
//! # Memory
//!
//! Most work needs only a few dozen rows. These cases need more, and count
//! towards [`Pipeline::max_memory`]:
//!
//! - Progressive JPEGs, and those with a scan per colour, are held in memory
//!   whole. When the output is much smaller, only a small part of the data is
//!   kept.
//! - Interlaced PNGs are held in memory whole.
//! - Photos stored rotated or upside down need the whole *output* in memory.
//!
//! # Not supported yet
//!
//! Colours are never converted, and metadata other than the colour profile is
//! dropped. So are profiles that do not match the output, such as CMYK ones. PNG
//! output is always 8 bits per channel without a palette. Only the first frame of
//! an animated PNG is used.

#![warn(missing_docs)]

mod alpha;
mod baseline;
mod buffered;
mod crop;
mod error;
mod idct;
mod jpeg;
mod limits;
mod orient;
mod png;
mod profile;
mod reader;
mod resize;
mod row;

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use zune_core::bytestream::ZCursor;

use alpha::{Flatten, Premultiply, Unpremultiply};
use crop::{Crop, Rect};
pub use error::{Error, Result};
use jpeg::{JpegSource, ToRgb};
use limits::{Budget, Limits};
use orient::{Orient, Orientation};
use png::PngSource;
use reader::SeekBuffer;
use resize::{Resize, Window};
use row::{ImageInfo, PixelFormat, RowSource};

/// How [`Pipeline::resize`] treats the requested box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Fit {
    /// Keep the aspect ratio and fit within the box, enlarging if needed.
    Inside,
    /// Keep the aspect ratio, fill the box and trim what sticks out equally on
    /// both sides.
    Cover,
    /// Stretch to exactly the requested size.
    Fill,
}

enum Input {
    Path(PathBuf),
    Bytes(Vec<u8>),
}

/// An image file format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Format {
    /// JPEG, baseline or progressive.
    Jpeg,
    /// PNG.
    Png,
}

/// What the header of an image says. See [`Pipeline::info`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Info {
    /// The format, from the content and not the file name.
    pub format: Format,
    /// Width in pixels, once upright. As stored if
    /// [`auto_orient`](Pipeline::auto_orient) is off.
    pub width: u32,
    /// Height in pixels, in the same way.
    pub height: u32,
    /// How the picture is stored, as an EXIF orientation from 1 to 8. It is 1 for
    /// upright pictures and those that do not say.
    pub orientation: u8,
    /// Whether it can have transparent parts.
    pub has_alpha: bool,
}

/// All that is left is to encode.
struct Job {
    source: Box<dyn RowSource>,
    format: Format,
    /// The colour profile to write.
    profile: Option<Vec<u8>>,
}

/// Start from a JPEG or PNG file. It is opened when the output is written.
pub fn open(path: impl AsRef<Path>) -> Pipeline {
    Pipeline::new(Input::Path(path.as_ref().to_owned()))
}

/// Start from an encoded JPEG or PNG in memory.
pub fn from_bytes(bytes: impl Into<Vec<u8>>) -> Pipeline {
    Pipeline::new(Input::Bytes(bytes.into()))
}

/// Steps to run once an output method is called.
///
/// The steps always run in the same order, however they are called: turn
/// upright, crop, resize, encode.
#[must_use = "nothing happens until the pipeline is written out"]
pub struct Pipeline {
    input: Input,
    auto_orient: bool,
    fast_shrink: bool,
    crop: Option<(u32, u32, u32, u32)>,
    resize: Option<(u32, u32, Fit)>,
    enlarge: bool,
    background: [u8; 3],
    format: Option<Format>,
    quality: u8,
    limits: Limits,
}

impl fmt::Debug for Pipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The bytes of an image are of no use in a log.
        let input = match &self.input {
            Input::Path(p) => format!("{p:?}"),
            Input::Bytes(b) => format!("{} bytes", b.len()),
        };
        f.debug_struct("Pipeline")
            .field("input", &format_args!("{input}"))
            .field("crop", &self.crop)
            .field("resize", &self.resize)
            .field("enlarge", &self.enlarge)
            .field("format", &self.format)
            .finish_non_exhaustive()
    }
}

impl Pipeline {
    fn new(input: Input) -> Self {
        Self {
            input,
            auto_orient: true,
            fast_shrink: true,
            crop: None,
            resize: None,
            enlarge: true,
            background: [255; 3],
            format: None,
            quality: 80,
            limits: Limits::default(),
        }
    }

    /// Keep only a rectangle of the original, measured in pixels from the top
    /// left of the upright picture. It must lie inside the image.
    pub fn crop(mut self, x: u32, y: u32, width: u32, height: u32) -> Self {
        self.crop = Some((x, y, width, height));
        self
    }

    /// Resize with a Lanczos3 filter. A second call replaces the first.
    pub fn resize(mut self, width: u32, height: u32, fit: Fit) -> Self {
        self.resize = Some((width, height, fit));
        self
    }

    /// Whether [`resize`](Self::resize) may make a small picture larger. On by
    /// default.
    ///
    /// With this off, a box that is too large for the picture is first made
    /// smaller, in the same shape, until nothing has to be enlarged:
    ///
    /// | 300x200 picture | on | off |
    /// |---|---|---|
    /// | `resize(800, 800, Fit::Inside)` | 800x533 | 300x200 |
    /// | `resize(800, 800, Fit::Cover)` | 800x800 | 200x200 |
    /// | `resize(800, 800, Fit::Fill)` | 800x800 | 200x200 |
    pub fn enlarge(mut self, on: bool) -> Self {
        self.enlarge = on;
        self
    }

    /// Whether to turn the picture upright from its EXIF orientation. On by
    /// default. EXIF data is not copied to the output, so with this off a
    /// rotated photo stays rotated.
    pub fn auto_orient(mut self, on: bool) -> Self {
        self.auto_orient = on;
        self
    }

    /// Whether JPEGs may be partly shrunk while decoding, when the output is much
    /// smaller. On by default. It is a good deal faster, and the difference is
    /// far smaller than what saving as JPEG loses. Turn it off for the most exact
    /// resize.
    pub fn fast_shrink(mut self, on: bool) -> Self {
        self.fast_shrink = on;
        self
    }

    /// The colour put behind transparent images when writing JPEG, as red,
    /// green, blue. The default is white. It is in the image's own colour space,
    /// if it has a colour profile.
    pub fn background(mut self, rgb: [u8; 3]) -> Self {
        self.background = rgb;
        self
    }

    /// Write JPEG with the given quality, from 1 to 100.
    ///
    /// Without a call to this or [`png`](Self::png), [`save`](Self::save) goes
    /// by the file extension, and [`to_bytes`](Self::to_bytes) and
    /// [`write_to`](Self::write_to) keep the input format. JPEG quality is then 80.
    pub fn jpeg(mut self, quality: u8) -> Self {
        self.format = Some(Format::Jpeg);
        self.quality = quality;
        self
    }

    /// Write PNG.
    pub fn png(mut self) -> Self {
        self.format = Some(Format::Png);
        self
    }

    /// Refuse images with more pixels than this. The default is 2^28, or about
    /// 268 megapixels.
    pub fn max_pixels(mut self, pixels: u64) -> Self {
        self.limits.max_pixels = pixels;
        self
    }

    /// Refuse images that would need more working memory than this many bytes.
    /// The default is 512 MiB.
    ///
    /// Checked before the image data is decoded. It covers every buffer that
    /// grows with the image, but not the encoded input and output, or a few
    /// hundred kilobytes of fixed overhead.
    pub fn max_memory(mut self, bytes: u64) -> Self {
        self.limits.max_memory = bytes;
        self
    }

    /// Read the size and format of the input, without decoding it.
    ///
    /// Only the headers are read, so the image data can still turn out to be
    /// damaged. Crop, resize and the limits play no part, so this also tells the
    /// size of an image that is over them. Only a PNG that could not fit in the
    /// address space is an error.
    ///
    /// ```no_run
    /// let upload = btrimg::open("upload");
    /// let info = upload.info()?;
    /// if info.width < 200 || info.height < 200 {
    ///     println!("{}x{} is too small", info.width, info.height);
    /// } else {
    ///     upload.jpeg(80).save("photo.jpg")?;
    /// }
    /// # Ok::<(), btrimg::Error>(())
    /// ```
    pub fn info(&self) -> Result<Info> {
        match &self.input {
            Input::Path(p) => self.read_info(SeekBuffer::new(File::open(p)?)),
            Input::Bytes(b) => self.read_info(ZCursor::new(&b[..])),
        }
    }

    fn read_info(&self, mut input: impl BufRead + Seek) -> Result<Info> {
        let format = sniff(&mut input)?;
        let (width, height, orientation, has_alpha) = match format {
            Format::Jpeg => {
                let (width, height, orientation) = jpeg::read_info(input)?;
                (width, height, orientation, false)
            }
            Format::Png => {
                // Nothing is decoded, so there is nothing to limit.
                let mut unlimited = Budget::new(Limits {
                    max_pixels: u64::MAX,
                    max_memory: u64::MAX,
                });
                let png = PngSource::new(input, &mut unlimited)?;
                let info = png.info();
                let has_alpha = info.format.has_alpha();
                (info.width, info.height, png.orientation(), has_alpha)
            }
        };
        let (width, height) = self.wanted_orientation(orientation).swap((width, height));
        Ok(Info {
            format,
            // Both formats store at most 32 bits.
            width: width as u32,
            height: height as u32,
            orientation: orientation.exif_value(),
            has_alpha,
        })
    }

    /// Run the pipeline and write the result to `path`.
    ///
    /// Unless [`jpeg`](Self::jpeg) or [`png`](Self::png) was called, the extension
    /// decides the format: `jpg`, `jpeg` or `png`. Any other is an error. Without
    /// an extension the input format is kept.
    ///
    /// The file is written under a temporary name and renamed at the end, so a
    /// failure never leaves a broken file or damages an existing one.
    pub fn save(mut self, path: impl AsRef<Path>) -> Result<()> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let path = path.as_ref();
        if self.format.is_none() {
            self.format = match path.extension() {
                Some(e) if e.eq_ignore_ascii_case("png") => Some(Format::Png),
                Some(e) if e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg") => {
                    Some(Format::Jpeg)
                }
                Some(e) => {
                    return Err(Error::InvalidArgument(format!(
                        "cannot tell the output format from the extension {e:?}; \
                         use .jpg, .jpeg or .png, or call jpeg() or png()"
                    )))
                }
                None => None,
            };
        }
        let mut name = path
            .file_name()
            .ok_or_else(|| Error::InvalidArgument("output path has no file name".into()))?
            .to_owned();
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        name.push(format!(".{}-{id}.tmp", std::process::id()));
        let temp = path.with_file_name(name);

        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;
        let result = self
            .write_to(BufWriter::new(file))
            .and_then(|()| Ok(fs::rename(&temp, path)?));
        if result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        result
    }

    /// Run the pipeline and return the encoded image.
    pub fn to_bytes(self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.write_to(&mut out)?;
        Ok(out)
    }

    /// Run the pipeline and write the encoded image to `writer`.
    ///
    /// Rows are written as they are finished, so `writer` may already have
    /// received part of the image when an error is returned.
    pub fn write_to(mut self, mut writer: impl Write) -> Result<()> {
        if !(1..=100).contains(&self.quality) {
            return Err(Error::InvalidArgument(
                "JPEG quality must be 1 to 100".into(),
            ));
        }
        let input = std::mem::replace(&mut self.input, Input::Bytes(Vec::new()));
        let Job {
            source,
            format,
            profile,
        } = match input {
            Input::Path(p) => self.build(SeekBuffer::new(File::open(p)?))?,
            Input::Bytes(b) => self.build(ZCursor::new(b))?,
        };
        match format {
            Format::Jpeg => jpeg::encode(source, self.quality, profile, &mut writer)?,
            Format::Png => png::encode(source, profile, &mut writer)?,
        }
        Ok(writer.flush()?)
    }

    /// Chains the stages up to, but not including, the encoder.
    fn build<R: BufRead + Seek + 'static>(&self, mut input: R) -> Result<Job> {
        let mut budget = Budget::new(self.limits);
        let from = sniff(&mut input)?;
        let to = self.format.unwrap_or(from);
        let (source, orientation, profile) = match from {
            Format::Jpeg => {
                let mut jpeg = JpegSource::new(input, to == Format::Jpeg, &mut budget)?;
                let orientation = self.wanted_orientation(jpeg.orientation());
                let profile = jpeg.profile();
                let (rect, plan) = self.plan(jpeg.info(), orientation)?;
                // Turning could split the repeated colour samples.
                let half_chroma = to == Format::Jpeg
                    && jpeg::halves_chroma(self.quality)
                    && orientation == Orientation::default();
                let source = match plan {
                    Some(plan) if jpeg.is_planar() => {
                        let ResizePlan {
                            windows,
                            width,
                            height,
                        } = plan.offset(rect);
                        let resized = jpeg.into_resized(
                            windows,
                            width,
                            height,
                            half_chroma,
                            self.fast_shrink,
                            &mut budget,
                        )?;
                        if to == Format::Png && resized.info().format == PixelFormat::YCbCr {
                            Box::new(ToRgb::new(resized)) as Box<dyn RowSource>
                        } else {
                            Box::new(resized)
                        }
                    }
                    plan => self.crop_and_resize(
                        jpeg.into_rows(&mut budget)?,
                        rect,
                        plan,
                        to,
                        &mut budget,
                    )?,
                };
                (source, orientation, profile)
            }
            Format::Png => {
                let mut png = PngSource::new(input, &mut budget)?;
                let orientation = self.wanted_orientation(png.orientation());
                let profile = png.take_profile();
                let (rect, plan) = self.plan(png.info(), orientation)?;
                (
                    self.crop_and_resize(png, rect, plan, to, &mut budget)?,
                    orientation,
                    profile,
                )
            }
        };
        let mut source = source;
        if orientation != Orientation::default() {
            source = Box::new(Orient::new(source, orientation, &mut budget)?);
        }
        debug_assert!(to == Format::Jpeg || source.info().format != PixelFormat::YCbCr);
        let profile = profile.filter(|p| profile::fits(p, source.info().format));
        // The input, ours and the encoder's copy.
        budget.claim(&[profile.as_ref().map_or(0, Vec::len), 3])?;
        Ok(Job {
            source,
            format: to,
            profile,
        })
    }
}

impl Pipeline {
    fn wanted_orientation(&self, stored: Orientation) -> Orientation {
        if self.auto_orient {
            stored
        } else {
            Orientation::default()
        }
    }

    /// The part of the stored image to use, and how to resize it if needed.
    ///
    /// The crop and target sizes describe the upright picture. Turning it is
    /// cheapest at the end, so they are converted to the stored layout.
    fn plan(
        &self,
        info: ImageInfo,
        orientation: Orientation,
    ) -> Result<(Rect, Option<ResizePlan>)> {
        let stored = (info.width, info.height);
        let rect = match self.crop {
            Some(crop) => orientation.to_stored(crop_rect(crop, orientation.swap(stored))?, stored),
            None => Rect {
                x: 0,
                y: 0,
                width: info.width,
                height: info.height,
            },
        };
        let size = (rect.width, rect.height);
        let plan = match self.resize {
            Some((w, h, fit)) => {
                let (w, h) = orientation.swap((w, h));
                Some(plan_resize(size, (w, h, fit), self.enlarge)?).filter(|p| !p.is_identity(size))
            }
            None => None,
        };
        Ok((rect, plan))
    }

    fn crop_and_resize(
        &self,
        source: impl RowSource + 'static,
        rect: Rect,
        plan: Option<ResizePlan>,
        to: Format,
        budget: &mut Budget,
    ) -> Result<Box<dyn RowSource>> {
        let info = source.info();
        let mut source: Box<dyn RowSource> = Box::new(source);
        if (rect.width, rect.height) != (info.width, info.height) {
            source = Box::new(Crop::new(source, rect));
        }
        if to == Format::Jpeg && info.format.has_alpha() {
            source = Box::new(Flatten::new(source, self.background));
        }
        match plan {
            Some(plan) => resize(source, plan, budget),
            None => Ok(source),
        }
    }
}

fn sniff<R: Read + Seek>(input: &mut R) -> Result<Format> {
    let mut magic = Vec::new();
    input.by_ref().take(8).read_to_end(&mut magic)?;
    input.seek(SeekFrom::Start(0))?;
    if magic.starts_with(&[0xFF, 0xD8]) {
        Ok(Format::Jpeg)
    } else if magic == *b"\x89PNG\r\n\x1a\n" {
        Ok(Format::Png)
    } else {
        Err(Error::Decode("not a JPEG or PNG file".into()))
    }
}

fn crop_rect((x, y, w, h): (u32, u32, u32, u32), (width, height): (usize, usize)) -> Result<Rect> {
    let inside = |start: u32, len: u32, max: usize| {
        len > 0 && u64::from(start) + u64::from(len) <= max as u64
    };
    if !inside(x, w, width) || !inside(y, h, height) {
        return Err(Error::InvalidArgument(format!(
            "a {w}x{h} crop at {x},{y} does not fit in a {width}x{height} image"
        )));
    }
    Ok(Rect {
        x: x as usize,
        y: y as usize,
        width: w as usize,
        height: h as usize,
    })
}

fn resize(
    source: Box<dyn RowSource>,
    plan: ResizePlan,
    budget: &mut Budget,
) -> Result<Box<dyn RowSource>> {
    let ResizePlan {
        windows,
        width,
        height,
    } = plan;
    Ok(if source.info().format.has_alpha() {
        let resized = Resize::new(Premultiply::new(source), windows, width, height, budget)?;
        Box::new(Unpremultiply::new(resized))
    } else {
        Box::new(Resize::new(source, windows, width, height, budget)?)
    })
}

struct ResizePlan {
    /// The columns and rows of the source to use.
    windows: (Window, Window),
    width: usize,
    height: usize,
}

impl ResizePlan {
    /// Moves a plan made for a cropped image onto the whole one.
    fn offset(mut self, rect: Rect) -> Self {
        for (window, by) in [(&mut self.windows.0, rect.x), (&mut self.windows.1, rect.y)] {
            window.start += by as f64;
            window.from += by;
            window.to += by;
        }
        self
    }

    fn is_identity(&self, (sw, sh): (usize, usize)) -> bool {
        // With `Cover` an equal size also means nothing is trimmed.
        (self.width, self.height) == (sw, sh)
    }
}

fn plan_resize(
    (sw, sh): (usize, usize),
    (w, h, fit): (u32, u32, Fit),
    enlarge: bool,
) -> Result<ResizePlan> {
    if w == 0 || h == 0 || w > 65535 || h > 65535 {
        return Err(Error::InvalidArgument(
            "output size must be 1 to 65535 px per side".into(),
        ));
    }
    let (mut w, mut h) = (w as usize, h as usize);
    if !enlarge {
        let (scale_x, scale_y) = (w as f64 / sw as f64, h as f64 / sh as f64);
        // `Inside` leaves room on one side, which does not count.
        let scale = match fit {
            Fit::Inside => scale_x.min(scale_y),
            Fit::Cover | Fit::Fill => scale_x.max(scale_y),
        };
        if scale > 1.0 {
            let side = |n: usize, max: usize| ((n as f64 / scale).round() as usize).clamp(1, max);
            (w, h) = match fit {
                Fit::Inside => (sw, sh),
                Fit::Cover | Fit::Fill => (side(w, sw), side(h, sh)),
            };
        }
    }
    let (scale_x, scale_y) = (w as f64 / sw as f64, h as f64 / sh as f64);
    let whole = (Window::whole(sw), Window::whole(sh));
    Ok(match fit {
        Fit::Fill => ResizePlan {
            windows: whole,
            width: w,
            height: h,
        },
        Fit::Inside => {
            let scale = scale_x.min(scale_y);
            let side = |n: usize, max: usize| ((n as f64 * scale).round() as usize).clamp(1, max);
            ResizePlan {
                windows: whole,
                width: side(sw, w),
                height: side(sh, h),
            }
        }
        Fit::Cover => {
            let scale = scale_x.max(scale_y);
            let middle = |n: usize, target: usize| {
                let len = (target as f64 / scale).min(n as f64);
                let start = (n as f64 - len) / 2.0;
                Window {
                    // At the original size this only trims. Half a pixel of offset
                    // would blur it.
                    start: if scale == 1.0 { start.floor() } else { start },
                    len,
                    ..Window::whole(n)
                }
            };
            ResizePlan {
                windows: (middle(sw, w), middle(sh, h)),
                width: w,
                height: h,
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipelines_can_be_logged_and_sent_to_threads() {
        fn check<T: Send + Sync + 'static>() {}
        check::<Pipeline>();
        check::<Error>();
        let text = format!("{:?}", from_bytes(vec![7; 1000]).resize(8, 9, Fit::Fill));
        assert!(text.contains("1000 bytes") && text.contains("8, 9, Fill"));
        assert!(text.len() < 200);
    }

    #[test]
    fn plans_each_fit() {
        let plan = |w, h, fit| {
            let p = plan_resize((6000, 4000), (w, h, fit), true).unwrap();
            let (x, y) = p.windows;
            ((p.width, p.height), (x.start, x.len), (y.start, y.len))
        };
        let whole = ((0.0, 6000.0), (0.0, 4000.0));
        assert_eq!(plan(800, 800, Fit::Inside), ((800, 533), whole.0, whole.1));
        assert_eq!(plan(800, 100, Fit::Inside), ((150, 100), whole.0, whole.1));
        assert_eq!(plan(1, 1, Fit::Inside), ((1, 1), whole.0, whole.1));
        assert_eq!(plan(800, 800, Fit::Fill), ((800, 800), whole.0, whole.1));
        assert_eq!(
            plan(400, 400, Fit::Cover),
            ((400, 400), (1000.0, 4000.0), whole.1)
        );
        assert_eq!(
            plan(600, 100, Fit::Cover),
            ((600, 100), whole.0, (1500.0, 1000.0))
        );
        assert!(plan_resize((10, 10), (0, 5, Fit::Fill), true).is_err());
        assert!(plan_resize((10, 10), (5, 70000, Fit::Fill), true).is_err());
    }

    #[test]
    fn without_enlarging_the_box_shrinks_in_shape() {
        let size = |source, w, h, fit| {
            let p = plan_resize(source, (w, h, fit), false).unwrap();
            (p.width, p.height)
        };
        let small = (300, 200);
        assert_eq!(size(small, 800, 800, Fit::Inside), (300, 200));
        assert_eq!(size(small, 800, 800, Fit::Cover), (200, 200));
        assert_eq!(size(small, 800, 800, Fit::Fill), (200, 200));
        assert_eq!(size(small, 1600, 400, Fit::Cover), (300, 75));
        // Too large on one side only.
        assert_eq!(size(small, 800, 100, Fit::Inside), (150, 100));
        assert_eq!(size(small, 600, 100, Fit::Fill), (300, 50));
        // Never a zero, and nothing changes when it is made smaller.
        assert_eq!(size((3, 2), 65535, 1, Fit::Cover), (3, 1));
        for fit in [Fit::Inside, Fit::Cover, Fit::Fill] {
            let large = plan_resize((6000, 4000), (640, 480, fit), true).unwrap();
            assert_eq!(
                size((6000, 4000), 640, 480, fit),
                (large.width, large.height)
            );
        }
    }
}
