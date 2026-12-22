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
//! It reads and writes JPEG, PNG, WebP and GIF, and AVIF with the feature `avif`.
//! It can crop, resize with a Lanczos3 filter, rotate, flip, blur, sharpen, add
//! borders, put other pictures on top (see [`Overlay`]), and turn photos upright
//! from their EXIF orientation. Moving pictures keep all frames with
//! [`Pipeline::animated`]. Colour profiles are copied to the output, so wide-gamut
//! photos keep their look, or used to convert to sRGB (see [`Pipeline::to_srgb`]).
//! Other metadata is only kept with [`Pipeline::keep_metadata`].
//!
//! The steps always happen in the same order, however they are called: turn, crop,
//! resize, grayscale, blur, sharpen, borders, overlays.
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
//! - WebP files are read into memory, though not decoded, at once. Lossless and
//!   transparent ones also need 4 MB for what later pixels can refer to.
//! - Writing WebP keeps notes on the whole output, which are about as large as the
//!   file, and transparency. Room for the worst case is counted.
//! - Photos that are rotated or turned upside down, on request or because they
//!   are stored that way, need the whole *output* in memory.
//! - AVIF and GIF output, and AVIF input, need the whole picture in memory.
//! - Moving pictures need a few whole frames, and writing them as WebP the finished
//!   file.
//! - Overlays are held in memory at the size they are put on.

#![warn(missing_docs)]

mod alpha;
mod animation;
#[cfg(feature = "avif")]
mod avif;
mod baseline;
mod buffered;
mod crop;
mod deep;
mod error;
mod filter;
mod gif;
mod idct;
mod jpeg;
mod jpeg_out;
mod limits;
mod metadata;
mod orient;
mod overlay;
mod pad;
mod palette;
mod png;
mod profile;
mod reader;
mod resize;
mod row;
mod split;
mod srgb;
mod webp;

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use zune_core::bytestream::ZCursor;

use alpha::{Flatten, Premultiply, Unpremultiply};
use animation::{Canvas, CanvasSource, Frames};
#[cfg(feature = "avif")]
use avif::AvifSource;
#[cfg(feature = "avif")]
pub use avif::Speed as AvifSpeed;
use crop::{Crop, Rect};
use deep::Narrow;
pub use error::{Error, Result};
use filter::{Blur, Gray, Sharpen};
use gif::{GifEncoder, GifFrames};
use jpeg::{JpegSource, Target, ToRgb};
use limits::{Budget, Limits};
use metadata::{Changes, Metadata};
use orient::{Orient, Orientation};
use overlay::Compose;
pub use overlay::{Overlay, Position};
use pad::{Pad, Sides};
use png::PngSource;
use reader::SeekBuffer;
use resize::{Resize, Window};
use row::{ImageInfo, PixelFormat, RowSource};
use split::Want;
use srgb::{Conversion, ToSrgb};
use webp::{WebpEncoder, WebpFrames, WebpSource};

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
    /// Like `Inside`, then add borders on two sides to get exactly the requested
    /// size. They are transparent if the image can be and the output format
    /// allows it, and have the [`background`](Pipeline::background) colour
    /// otherwise.
    Pad,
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
    /// WebP, with or without loss.
    WebP,
    /// GIF. It has at most 256 colours, or that many per frame.
    Gif,
    /// AVIF. Needs the `avif` feature of this crate.
    #[cfg(feature = "avif")]
    Avif,
}

impl Format {
    fn default_quality(self) -> u8 {
        match self {
            #[cfg(feature = "avif")]
            Format::Avif => 55,
            _ => 80,
        }
    }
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
    /// How many frames it has. More than 1 for moving GIF and WebP pictures.
    pub frames: u32,
}

/// How to use a format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Kind {
    #[default]
    Plain,
    /// 16 bits per sample.
    Deep,
    /// At most this many colours.
    Palette(u16),
    /// WebP that keeps every pixel.
    Lossless,
}

impl Kind {
    fn for_png(self, dither: bool) -> png::Kind {
        match self {
            Kind::Plain | Kind::Lossless => png::Kind::Plain,
            Kind::Deep => png::Kind::Deep,
            Kind::Palette(colours) => png::Kind::Palette(colours, dither),
        }
    }
}

/// One of several images to make from the same input. See
/// [`Pipeline::to_bytes_many`].
///
/// It starts with the settings of the pipeline. What is set here replaces them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[must_use]
pub struct Output {
    resize: Option<(u32, u32, Fit)>,
    format: Option<Format>,
    /// Goes with the format.
    kind: Kind,
    quality: Option<u8>,
}

impl Output {
    /// An image with the settings of the pipeline.
    pub fn new() -> Self {
        Self::default()
    }

    /// Resize to this instead. See [`Pipeline::resize`].
    pub fn resize(mut self, width: u32, height: u32, fit: Fit) -> Self {
        self.resize = Some((width, height, fit));
        self
    }

    /// Write JPEG with the given quality, from 1 to 100.
    pub fn jpeg(mut self, quality: u8) -> Self {
        self.format = Some(Format::Jpeg);
        self.kind = Kind::Plain;
        self.quality = Some(quality);
        self
    }

    /// Write PNG.
    pub fn png(mut self) -> Self {
        self.format = Some(Format::Png);
        self.kind = Kind::Plain;
        self
    }

    /// Write PNG with 16 bits per channel. See [`Pipeline::png16`].
    pub fn png16(mut self) -> Self {
        self.format = Some(Format::Png);
        self.kind = Kind::Deep;
        self
    }

    /// Write PNG with a palette. See [`Pipeline::png_palette`].
    pub fn png_palette(mut self, colours: u16) -> Self {
        self.format = Some(Format::Png);
        self.kind = Kind::Palette(colours);
        self
    }

    /// Write WebP with the given quality, from 1 to 100.
    pub fn webp(mut self, quality: u8) -> Self {
        self.format = Some(Format::WebP);
        self.kind = Kind::Plain;
        self.quality = Some(quality);
        self
    }

    /// Write AVIF with the given quality, from 1 to 100. See [`Pipeline::avif`].
    #[cfg(feature = "avif")]
    pub fn avif(mut self, quality: u8) -> Self {
        self.format = Some(Format::Avif);
        self.kind = Kind::Plain;
        self.quality = Some(quality);
        self
    }

    /// Write GIF. See [`Pipeline::gif`].
    pub fn gif(mut self) -> Self {
        self.format = Some(Format::Gif);
        self.kind = Kind::Plain;
        self
    }

    /// Write WebP without loss. See [`Pipeline::webp_lossless`].
    pub fn webp_lossless(mut self) -> Self {
        self.format = Some(Format::WebP);
        self.kind = Kind::Lossless;
        self
    }
}

/// A source for each output, which of them runs first, how to turn them, and the
/// metadata of the input.
type Resized = (Vec<Box<dyn RowSource>>, usize, Orientation, Metadata);

/// What differs when a picture is used as an overlay.
#[derive(Clone, Copy)]
struct Settings {
    srgb: bool,
    limits: Limits,
}

/// All that is left is to encode.
struct Job {
    source: Box<dyn RowSource>,
    format: Format,
    quality: u8,
    kind: Kind,
    metadata: Metadata,
}

/// Start from a JPEG, PNG or WebP file. It is opened when the output is written.
pub fn open(path: impl AsRef<Path>) -> Pipeline {
    Pipeline::new(Input::Path(path.as_ref().to_owned()))
}

/// Start from an encoded JPEG, PNG or WebP in memory.
pub fn from_bytes(bytes: impl Into<Vec<u8>>) -> Pipeline {
    Pipeline::new(Input::Bytes(bytes.into()))
}

/// Steps to run once an output method is called.
///
/// The steps always run in the same order, however they are called: turn
/// upright, rotate and flip, crop, resize, grayscale, blur, sharpen, add borders, put overlays on, encode.
#[must_use = "nothing happens until the pipeline is written out"]
pub struct Pipeline {
    input: Input,
    auto_orient: bool,
    animated: bool,
    fast_shrink: bool,
    srgb: bool,
    keep_metadata: bool,
    /// Turns on top of the one from EXIF.
    turn: Orientation,
    bad_angle: Option<i32>,
    crop: Option<(u32, u32, u32, u32)>,
    resize: Option<(u32, u32, Fit)>,
    blur: Option<f32>,
    /// Radius and strength.
    sharpen: Option<(f32, f32)>,
    grayscale: bool,
    /// Top, right, bottom and left.
    border: [u32; 4],
    overlays: Vec<Overlay>,
    enlarge: bool,
    background: [u8; 3],
    format: Option<Format>,
    kind: Kind,
    dither: bool,
    quality: Option<u8>,
    #[cfg(feature = "avif")]
    avif_speed: AvifSpeed,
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
            .field("turn", &self.turn)
            .field("crop", &self.crop)
            .field("resize", &self.resize)
            .field("border", &self.border)
            .field("overlays", &self.overlays.len())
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
            animated: false,
            fast_shrink: true,
            srgb: false,
            keep_metadata: false,
            turn: Orientation::default(),
            bad_angle: None,
            crop: None,
            resize: None,
            blur: None,
            sharpen: None,
            grayscale: false,
            border: [0; 4],
            overlays: Vec::new(),
            enlarge: true,
            background: [255; 3],
            format: None,
            kind: Kind::Plain,
            dither: true,
            quality: None,
            #[cfg(feature = "avif")]
            avif_speed: AvifSpeed::default(),
            limits: Limits::default(),
        }
    }

    /// Rotate clockwise by a multiple of 90 degrees. Negative angles turn the other
    /// way.
    ///
    /// This comes on top of turning the picture upright, and before everything
    /// else, so [`crop`](Self::crop) and [`resize`](Self::resize) go by the rotated
    /// picture. Several calls to this and the flips add up, in the order they are
    /// called.
    ///
    /// ```no_run
    /// use btrimg::Fit;
    ///
    /// // At most 800 pixels wide once it lies on its side.
    /// btrimg::open("in.jpg")
    ///     .rotate(90)
    ///     .resize(800, 600, Fit::Inside)
    ///     .save("out.jpg")?;
    /// # Ok::<(), btrimg::Error>(())
    /// ```
    pub fn rotate(mut self, degrees: i32) -> Self {
        let value = match degrees.rem_euclid(360) {
            0 => 1,
            90 => 6,
            180 => 3,
            270 => 8,
            _ => {
                self.bad_angle = Some(degrees);
                return self;
            }
        };
        self.turn = self.turn.then(Orientation::from_exif_value(value));
        self
    }

    /// Mirror the picture, so that left and right change places. See
    /// [`rotate`](Self::rotate) for when.
    pub fn flip_horizontal(mut self) -> Self {
        self.turn = self.turn.then(Orientation::from_exif_value(2));
        self
    }

    /// Turn the picture over, so that top and bottom change places. See
    /// [`rotate`](Self::rotate) for when.
    pub fn flip_vertical(mut self) -> Self {
        self.turn = self.turn.then(Orientation::from_exif_value(4));
        self
    }

    /// Drop the colours. Gray images are stored as such, except in WebP, which has
    /// no gray.
    pub fn grayscale(mut self, on: bool) -> Self {
        self.grayscale = on;
        self
    }

    /// Blur with a Gaussian filter, after resizing. `sigma` is its width in pixels,
    /// from 0.3 for hardly any to 100.
    ///
    /// Time and memory grow with it. Strong blur looks the same on a smaller
    /// picture, so resizing first saves a lot.
    pub fn blur(mut self, sigma: f32) -> Self {
        self.blur = Some(sigma);
        self
    }

    /// Make edges clearer, after resizing. `sigma` is how far around an edge that
    /// reaches in pixels, from 0.3 to 100, and `amount` how strong it is, from 0 to 10.
    ///
    /// Pictures made much smaller can look a little soft. For those, 0.7 and 0.5 is
    /// a good start. Only the brightness changes, so edges get no coloured rims.
    pub fn sharpen(mut self, sigma: f32, amount: f32) -> Self {
        self.sharpen = Some((sigma, amount));
        self
    }

    /// Add a border of this many pixels on each side, after resizing. A second
    /// call replaces the first.
    ///
    /// It is transparent if the image can be and the output format allows it, and
    /// has the [`background`](Self::background) colour otherwise. To fill up to a
    /// given size, use [`Fit::Pad`]. With both, the border goes around that.
    pub fn pad(mut self, top: u32, right: u32, bottom: u32, left: u32) -> Self {
        self.border = [top, right, bottom, left];
        self
    }

    /// Put another picture on top, once this one has its final size and borders.
    /// Several calls add up, and later ones go on top of earlier ones.
    ///
    /// Its colours are converted to match this picture. It is held in memory as a
    /// whole, which counts towards [`max_memory`](Self::max_memory), and the limits
    /// of this pipeline hold for reading it too.
    pub fn overlay(mut self, overlay: Overlay) -> Self {
        self.overlays.push(overlay);
        self
    }

    /// Keep only a rectangle of the original, measured in pixels from the top
    /// left of the upright picture, after any [`rotate`](Self::rotate) or flip. It
    /// must lie inside the image.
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
    ///
    /// [`Fit::Pad`] always gives the full size, with wider borders if needed.
    pub fn enlarge(mut self, on: bool) -> Self {
        self.enlarge = on;
        self
    }

    /// Whether to turn the picture upright from its EXIF orientation. On by
    /// default. With this off a rotated photo stays rotated, unless
    /// [`keep_metadata`](Self::keep_metadata) passes the orientation on.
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

    /// Whether to convert the colours to sRGB, the colour space of the web, and
    /// leave out the colour profile. Off by default, which keeps the colours and
    /// the profile as they are.
    ///
    /// The result looks right everywhere, also in programs that ignore profiles,
    /// and is smaller. Colours too vivid for sRGB lose some of that. Turn this on
    /// for CMYK photos: without it they are converted by a simple formula that
    /// ignores the profile, and the colours can be well off.
    ///
    /// Images without a profile are taken to be sRGB. One with a broken profile
    /// is treated as if this were off.
    pub fn to_srgb(mut self, on: bool) -> Self {
        self.srgb = on;
        self
    }

    /// Whether to copy the EXIF and XMP data to the output: the camera, the date,
    /// the author and copyright, and also **the place where a photo was taken**.
    /// Off by default.
    ///
    /// The orientation and size in it are brought up to date, and the small copy
    /// of the picture that cameras add is taken out, as it would show what was
    /// cropped away. Everything else stays as it was, including notes in the
    /// camera maker's own format. What cannot be read, is over 4 MB, or is too
    /// long for the output format (64 KB in a JPEG) is left out.
    pub fn keep_metadata(mut self, on: bool) -> Self {
        self.keep_metadata = on;
        self
    }

    /// The colour of borders, and put behind transparent images when writing JPEG,
    /// as red, green, blue. The default is white. It is in the image's own colour space,
    /// if it has a colour profile, or in sRGB with [`to_srgb`](Self::to_srgb).
    pub fn background(mut self, rgb: [u8; 3]) -> Self {
        self.background = rgb;
        self
    }

    /// Write JPEG with the given quality, from 1 to 100.
    ///
    /// Without a call to this, [`png`](Self::png) or [`webp`](Self::webp),
    /// [`save`](Self::save) goes by the file extension, and
    /// [`to_bytes`](Self::to_bytes) and [`write_to`](Self::write_to) keep the input
    /// format. The quality is then 80.
    pub fn jpeg(mut self, quality: u8) -> Self {
        self.format = Some(Format::Jpeg);
        self.kind = Kind::Plain;
        self.quality = Some(quality);
        self
    }

    /// Write PNG with 8 bits per channel.
    pub fn png(mut self) -> Self {
        self.format = Some(Format::Png);
        self.kind = Kind::Plain;
        self
    }

    /// Write PNG with 16 bits per channel, for further editing or scientific
    /// images. Files are several times as large.
    ///
    /// If the input is a PNG with 16 bits too, all steps keep that precision. Other
    /// inputs have only 8 bits, which are widened at the end.
    pub fn png16(mut self) -> Self {
        self.format = Some(Format::Png);
        self.kind = Kind::Deep;
        self
    }

    /// Write PNG with a palette of at most this many colours, from 2 to 256.
    ///
    /// This is good for graphics and screenshots, where the file is often a
    /// fraction of the size. Images with no more colours than that stay exactly the
    /// same. In others, colours are replaced by similar ones, see
    /// [`dither`](Self::dither). Photos are better off as JPEG or WebP.
    ///
    /// The colours have to be chosen before writing can start, so this holds the
    /// whole output in memory.
    pub fn png_palette(mut self, colours: u16) -> Self {
        self.format = Some(Format::Png);
        self.kind = Kind::Palette(colours);
        self
    }

    /// Whether to mix colours that are not in the palette from dots of those that
    /// are. On by default. Without it, smooth areas can show steps, but the file is
    /// smaller. It only matters for [`png_palette`](Self::png_palette).
    pub fn dither(mut self, on: bool) -> Self {
        self.dither = on;
        self
    }

    /// Write lossy WebP with the given quality, from 1 to 100. Transparency is
    /// kept without loss.
    ///
    /// Files are a good deal smaller than JPEGs that look the same, but take
    /// several times as long to make. The format allows up to 16383 pixels per
    /// side.
    pub fn webp(mut self, quality: u8) -> Self {
        self.format = Some(Format::WebP);
        self.kind = Kind::Plain;
        self.quality = Some(quality);
        self
    }

    /// Write GIF, with up to 256 colours per frame. [`dither`](Self::dither) says how
    /// to show others.
    ///
    /// Colours are converted to sRGB, as GIF has no profiles. Pixels are either fully
    /// transparent or not at all. WebP is far smaller and looks better, also for
    /// moving pictures.
    pub fn gif(mut self) -> Self {
        self.format = Some(Format::Gif);
        self.kind = Kind::Plain;
        self
    }

    /// Whether to keep all frames of a moving GIF or WebP picture, if the output is
    /// one of these too. Off by default, which uses only the first frame. Other
    /// formats always get the first.
    ///
    /// Every frame goes through all steps. [`max_pixels`](Self::max_pixels) counts
    /// all frames together.
    ///
    /// ```no_run
    /// use btrimg::Fit;
    ///
    /// btrimg::open("in.gif")
    ///     .animated(true)
    ///     .resize(320, 320, Fit::Inside)
    ///     .webp(75)
    ///     .save("out.webp")?;
    /// # Ok::<(), btrimg::Error>(())
    /// ```
    pub fn animated(mut self, on: bool) -> Self {
        self.animated = on;
        self
    }

    /// Write WebP that keeps every pixel exactly.
    ///
    /// Files are usually a good deal smaller than PNG, most of all for graphics, but
    /// take longer to make. For photos the lossy [`webp`](Self::webp) is many times
    /// smaller.
    pub fn webp_lossless(mut self) -> Self {
        self.format = Some(Format::WebP);
        self.kind = Kind::Lossless;
        self
    }

    /// Write AVIF with the given quality, from 1 to 100. Needs the `avif` feature.
    ///
    /// Files are smaller than WebP, but take far longer to make and need much more
    /// memory, about 22 bytes per pixel, or 46 from quality 90 on. The scale is not
    /// that of JPEG: 50 to 60 looks like a JPEG of 80. Without a call to this it is 55.
    #[cfg(feature = "avif")]
    pub fn avif(mut self, quality: u8) -> Self {
        self.format = Some(Format::Avif);
        self.kind = Kind::Plain;
        self.quality = Some(quality);
        self
    }

    /// How long to look for a smaller AVIF. The default is [`AvifSpeed::Medium`].
    #[cfg(feature = "avif")]
    pub fn avif_speed(mut self, speed: AvifSpeed) -> Self {
        self.avif_speed = speed;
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
    /// damaged. Rotate, crop, resize and the limits play no part, so this also tells the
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
        let mut frames = 1;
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
                let png = PngSource::new(input, false, false, &mut unlimited)?;
                let info = png.info();
                let has_alpha = info.format.has_alpha();
                (info.width, info.height, png.orientation(), has_alpha)
            }
            #[cfg(feature = "avif")]
            Format::Avif => {
                let file = avif::File::read(&mut input, false)?;
                let info = file.info();
                let has_alpha = info.format.has_alpha();
                (info.width, info.height, file.orientation(), has_alpha)
            }
            Format::Gif => {
                let header = gif::Header::read(&mut input)?;
                frames = header.frames;
                let upright = Orientation::default();
                (header.width, header.height, upright, header.transparent)
            }
            Format::WebP => {
                let file = webp::File::read(&mut input, false)?;
                let has_alpha = file.info.format.has_alpha();
                frames = webp::count(&mut input)?.0.max(1);
                (
                    file.info.width,
                    file.info.height,
                    file.orientation,
                    has_alpha,
                )
            }
        };
        let (width, height) = self.wanted_orientation(orientation).swap((width, height));
        Ok(Info {
            format,
            // All formats store at most 32 bits.
            width: width as u32,
            height: height as u32,
            orientation: orientation.exif_value(),
            has_alpha,
            frames: u32::try_from(frames).unwrap_or(u32::MAX),
        })
    }

    /// Run the pipeline and write the result to `path`.
    ///
    /// Unless [`jpeg`](Self::jpeg), [`png`](Self::png) or [`webp`](Self::webp) was
    /// called, the extension decides the format: `jpg`, `jpeg`, `png` or `webp`.
    /// Any other is an error. Without an extension the input format is kept.
    ///
    /// The file is written under a temporary name and renamed at the end, so a
    /// failure never leaves a broken file or damages an existing one.
    pub fn save(self, path: impl AsRef<Path>) -> Result<()> {
        self.save_many([(path, Output::new())])
    }

    /// Run the pipeline once and write several images, each to its own path.
    ///
    /// This works like [`to_bytes_many`](Self::to_bytes_many) and
    /// [`save`](Self::save). No file is put in place until all of them are
    /// finished.
    ///
    /// ```no_run
    /// use btrimg::{Fit, Output};
    ///
    /// btrimg::open("in.jpg").save_many([
    ///     ("large.jpg", Output::new().resize(1600, 1600, Fit::Inside)),
    ///     ("thumb.jpg", Output::new().resize(200, 200, Fit::Cover)),
    /// ])?;
    /// # Ok::<(), btrimg::Error>(())
    /// ```
    pub fn save_many<P: AsRef<Path>>(
        self,
        outputs: impl IntoIterator<Item = (P, Output)>,
    ) -> Result<()> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let mut files: Vec<(PathBuf, PathBuf)> = Vec::new();
        let mut settings = Vec::new();
        for (path, mut output) in outputs {
            let path = path.as_ref().to_owned();
            if output.format.or(self.format).is_none() {
                output.format = format_of(&path)?;
            }
            let mut name = path
                .file_name()
                .ok_or_else(|| Error::InvalidArgument("output path has no file name".into()))?
                .to_owned();
            if files.iter().any(|(_, p)| *p == path) {
                return Err(Error::InvalidArgument(format!(
                    "two images would be written to {path:?}"
                )));
            }
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            name.push(format!(".{}-{id}.tmp", std::process::id()));
            files.push((path.with_file_name(name), path));
            settings.push(output);
        }

        let mut created = 0;
        let result = (|| {
            let mut writers = Vec::new();
            for (temp, _) in &files {
                let file = OpenOptions::new().write(true).create_new(true).open(temp)?;
                created += 1;
                writers.push(BufWriter::new(file));
            }
            self.run(&settings, writers)?;
            for (temp, path) in &files {
                fs::rename(temp, path)?;
            }
            Ok(())
        })();
        if result.is_err() {
            for (temp, _) in &files[..created] {
                let _ = fs::remove_file(temp);
            }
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
    pub fn write_to(self, writer: impl Write) -> Result<()> {
        self.run(&[Output::new()], vec![writer])
    }

    /// Run the pipeline once and return several encoded images, in the order
    /// asked for.
    ///
    /// The input is read and decoded only once, which is a good deal faster than
    /// a pipeline for each. All but the largest image are held in memory before
    /// they are encoded, which counts towards [`max_memory`](Self::max_memory).
    ///
    /// ```no_run
    /// use btrimg::{Fit, Output};
    ///
    /// let images = btrimg::open("in.jpg").jpeg(80).to_bytes_many([
    ///     Output::new().resize(1600, 1600, Fit::Inside),
    ///     Output::new().resize(800, 800, Fit::Inside),
    ///     Output::new().resize(200, 200, Fit::Cover).jpeg(70),
    /// ])?;
    /// assert_eq!(images.len(), 3);
    /// # Ok::<(), btrimg::Error>(())
    /// ```
    pub fn to_bytes_many(self, outputs: impl IntoIterator<Item = Output>) -> Result<Vec<Vec<u8>>> {
        let outputs: Vec<Output> = outputs.into_iter().collect();
        let mut images = vec![Vec::new(); outputs.len()];
        self.run(&outputs, images.iter_mut().collect())?;
        Ok(images)
    }

    /// Makes all outputs, each for the writer in the same place.
    fn run<W: Write>(mut self, outputs: &[Output], writers: Vec<W>) -> Result<()> {
        if outputs.is_empty() {
            return Ok(());
        }
        let mut qualities = outputs.iter().filter_map(|o| o.quality.or(self.quality));
        if qualities.any(|q| !(1..=100).contains(&q)) {
            return Err(Error::InvalidArgument(
                "the quality must be 1 to 100".into(),
            ));
        }
        let mut kinds = outputs.iter().map(|o| self.kind_of(o));
        if kinds.any(|k| matches!(k, Kind::Palette(n) if !(2..=256).contains(&n))) {
            return Err(Error::InvalidArgument(
                "a palette must have 2 to 256 colours".into(),
            ));
        }
        self.check()?;
        let input = std::mem::replace(&mut self.input, Input::Bytes(Vec::new()));
        match input {
            Input::Path(p) => self.run_input(SeekBuffer::new(File::open(p)?), outputs, writers),
            Input::Bytes(b) => self.run_input(ZCursor::new(b), outputs, writers),
        }
    }

    fn run_input<R: BufRead + Seek + 'static, W: Write>(
        &self,
        mut input: R,
        outputs: &[Output],
        writers: Vec<W>,
    ) -> Result<()> {
        let from = sniff(&mut input)?;
        let moves = |f: &Format| matches!(f, Format::Gif | Format::WebP);
        if self.animated && moves(&from) && self.formats(outputs, from).iter().any(moves) {
            let mut budget = Budget::new(self.limits);
            if from == Format::Gif && gif::Header::read(&mut input)?.frames > 1 {
                let frames = GifFrames::new(input, true, &mut budget)?;
                let plays = frames.header().plays;
                let described = (Orientation::default(), Metadata::default());
                return self.run_frames(frames, plays, from, described, outputs, writers, budget);
            }
            if from == Format::WebP {
                let (count, plays) = webp::count(&mut input)?;
                if count > 1 {
                    let mut frames = WebpFrames::new(input, self.keep_metadata, &mut budget)?;
                    let metadata = std::mem::take(&mut frames.metadata);
                    let described = (frames.orientation, metadata);
                    return self
                        .run_frames(frames, plays, from, described, outputs, writers, budget);
                }
            }
            input.seek(SeekFrom::Start(0))?;
        }
        let settings = Settings {
            srgb: self.srgb,
            limits: self.limits,
        };
        let (jobs, first) = self.build(input, outputs, settings)?;
        let mut work: Vec<_> = jobs.into_iter().zip(writers).collect();
        work.swap(0, first);
        for (job, writer) in work {
            self.encode(job, writer)?;
        }
        Ok(())
    }

    fn encode(&self, mut job: Job, mut writer: impl Write) -> Result<()> {
        match job.format {
            Format::Jpeg => jpeg_out::encode(job.source, job.quality, job.metadata, &mut writer)?,
            Format::Png => {
                let kind = job.kind.for_png(self.dither);
                png::encode(job.source, kind, job.metadata, &mut writer)?
            }
            Format::WebP if job.kind == Kind::Lossless => {
                webp::encode_lossless(job.source, job.metadata, &mut writer)?
            }
            #[cfg(feature = "avif")]
            Format::Avif => {
                let speed = self.avif_speed;
                avif::encode(job.source, job.quality, speed, job.metadata, &mut writer)?
            }
            Format::WebP => webp::encode(job.source, job.quality, job.metadata, &mut writer)?,
            Format::Gif => {
                let info = job.source.info();
                let size = (info.width, info.height);
                let mut encoder = GifEncoder::new(&mut writer, size, 1, self.dither)?;
                encoder.add(Canvas::from_rows(&mut *job.source)?, 0)?;
                encoder.finish()?
            }
        }
        Ok(writer.flush()?)
    }

    /// Makes all outputs from a moving picture. Those that cannot move get the first
    /// frame.
    #[allow(clippy::too_many_arguments)]
    fn run_frames<W: Write>(
        &self,
        mut frames: impl Frames,
        plays: u32,
        from: Format,
        (orientation, metadata): (Orientation, Metadata),
        outputs: &[Output],
        writers: Vec<W>,
        budget: Budget,
    ) -> Result<()> {
        enum Encoder<W> {
            Waiting(W),
            Gif(GifEncoder<W>),
            WebP(WebpEncoder<W>),
        }
        let settings = Settings {
            srgb: self.srgb,
            limits: self.limits,
        };
        let mut encoders: Vec<_> = writers
            .into_iter()
            .map(|w| Some(Encoder::Waiting(w)))
            .collect();
        while let Some(delay) = frames.next_frame()? {
            // Those that still wait for something.
            let wanted: Vec<usize> = (0..outputs.len())
                .filter(|&i| encoders[i].is_some())
                .collect();
            let outputs: Vec<Output> = wanted.iter().map(|&i| outputs[i]).collect();
            let formats = self.formats(&outputs, from);
            let mut budget = budget.clone();
            let canvas = frames.canvas();
            budget.claim(&[canvas.width, canvas.height, 4])?;
            let source = CanvasSource::new(canvas.clone(), !canvas.is_opaque());
            let mut conversion = None;
            let resized = self.build_rgb(
                source,
                orientation,
                metadata.clone(),
                &formats,
                &outputs,
                settings.srgb,
                &mut conversion,
                &mut budget,
            )?;
            let (jobs, first) = self.finish(
                resized,
                conversion,
                &formats,
                &outputs,
                settings,
                &mut budget,
            )?;
            for job in &jobs {
                if job.format == Format::WebP {
                    let info = job.source.info();
                    budget.claim(&[info.width, info.height, webp::ENCODER_MEMORY])?;
                }
            }
            let mut work: Vec<_> = jobs.into_iter().zip(wanted).collect();
            work.swap(0, first);
            for (mut job, i) in work {
                let info = job.source.info();
                let size = (info.width, info.height);
                let encoder = match encoders[i].take() {
                    Some(Encoder::Waiting(writer)) => match job.format {
                        Format::Gif => {
                            Encoder::Gif(GifEncoder::new(writer, size, plays, self.dither)?)
                        }
                        Format::WebP => {
                            let quality = (job.kind != Kind::Lossless).then_some(job.quality);
                            let metadata = std::mem::take(&mut job.metadata);
                            let encoder = WebpEncoder::new(writer, size, plays, quality, metadata)?;
                            Encoder::WebP(encoder)
                        }
                        _ => {
                            self.encode(job, writer)?;
                            continue;
                        }
                    },
                    Some(encoder) => encoder,
                    None => unreachable!("only those with an encoder are wanted"),
                };
                let frame = Canvas::from_rows(&mut *job.source)?;
                encoders[i] = Some(match encoder {
                    Encoder::Gif(mut gif) => {
                        gif.add(frame, delay)?;
                        Encoder::Gif(gif)
                    }
                    Encoder::WebP(mut webp) => {
                        webp.add(frame, delay)?;
                        Encoder::WebP(webp)
                    }
                    waiting => waiting,
                });
            }
        }
        for encoder in encoders.into_iter().flatten() {
            match encoder {
                Encoder::Gif(gif) => gif.finish()?,
                Encoder::WebP(webp) => webp.finish()?,
                Encoder::Waiting(_) => {
                    return Err(Error::Decode("there is no picture in it".into()));
                }
            }
        }
        Ok(())
    }

    fn formats(&self, outputs: &[Output], from: Format) -> Vec<Format> {
        let wanted = |o: &Output| o.format.or(self.format).unwrap_or(from);
        outputs.iter().map(wanted).collect()
    }

    fn quality_of(&self, output: &Output, format: Format) -> u8 {
        let asked = output.quality.or(self.quality);
        asked.unwrap_or(format.default_quality())
    }

    /// Looks for settings that are never possible.
    fn check(&self) -> Result<()> {
        if let Some(degrees) = self.bad_angle {
            return Err(Error::InvalidArgument(format!(
                "can only rotate by multiples of 90 degrees, not {degrees}"
            )));
        }
        let sigmas = self.blur.into_iter().chain(self.sharpen.map(|s| s.0));
        for sigma in sigmas {
            if !(0.3..=filter::MAX_SIGMA).contains(&sigma) {
                return Err(Error::InvalidArgument(format!(
                    "the width of a blur must be 0.3 to 100 px, not {sigma}"
                )));
            }
        }
        if self.sharpen.is_some_and(|s| !(0.0..=10.0).contains(&s.1)) {
            return Err(Error::InvalidArgument(
                "the amount to sharpen by must be 0 to 10".into(),
            ));
        }
        for overlay in &self.overlays {
            overlay.image.check()?;
            let share = overlay.share.unwrap_or(1.0);
            // This also finds numbers that are not one.
            if !(0.0..=1.0).contains(&overlay.opacity) || !(share > 0.0 && share <= 1.0) {
                return Err(Error::InvalidArgument(
                    "the opacity and share of an overlay must be 0 to 1".into(),
                ));
            }
        }
        Ok(())
    }

    /// The finished picture in sRGB, to put on one of the given size.
    fn picture(
        &self,
        share: Option<f32>,
        (width, height): (usize, usize),
        limits: Limits,
        budget: &mut Budget,
    ) -> Result<Canvas> {
        let mut output = Output::new().png();
        if let Some(share) = share {
            let side = |n: usize| ((n as f64 * f64::from(share)).round() as u32).max(1);
            output = output.resize(side(width), side(height), Fit::Inside);
        }
        let settings = Settings { srgb: true, limits };
        let (mut jobs, _) = match &self.input {
            Input::Path(p) => self.build(SeekBuffer::new(File::open(p)?), &[output], settings)?,
            Input::Bytes(b) => self.build(ZCursor::new(b.clone()), &[output], settings)?,
        };
        let mut source = jobs.remove(0).source;
        let info = source.info();
        budget.claim(&[info.width, info.height, 4 + overlay::MEMORY])?;
        Canvas::from_rows(&mut *source)
    }

    /// Chains the stages up to, but not including, the encoders. Also returns
    /// which job has to run first. That one needs no memory for its result.
    fn build<R: BufRead + Seek + 'static>(
        &self,
        mut input: R,
        outputs: &[Output],
        settings: Settings,
    ) -> Result<(Vec<Job>, usize)> {
        let srgb = settings.srgb;
        let mut budget = Budget::new(settings.limits);
        let from = sniff(&mut input)?;
        let formats = self.formats(outputs, from);
        let quality = |i: usize| self.quality_of(&outputs[i], formats[i]);
        let needs_rgb = |i: usize| {
            matches!(formats[i], Format::Png | Format::Gif)
                || self.kind_of(&outputs[i]) == Kind::Lossless
        };
        // What is left to do after resizing, if the colours are converted.
        let mut conversion = None;
        let resized = match from {
            Format::Jpeg => {
                // Colours that stay as they are can skip a trip through RGB.
                let keep_ycbcr = !srgb && !(0..formats.len()).any(needs_rgb);
                let mut jpeg = JpegSource::new(input, keep_ycbcr, &mut budget)?;
                let orientation = self.wanted_turn(jpeg.orientation());
                let metadata = jpeg.metadata();
                let mut from_cmyk = None;
                if let (true, Some(profile)) = (srgb, &metadata.profile) {
                    if jpeg.is_cmyk() {
                        from_cmyk = Conversion::new(profile, PixelFormat::Cmyk, &mut budget)?;
                    } else {
                        let format = jpeg.info().format;
                        conversion = Conversion::new(profile, format, &mut budget)?;
                    }
                }
                let to_rgb =
                    |i: usize| needs_rgb(i) || matches!(conversion, Some(Conversion::Rgb { .. }));
                let (rect, plans) = self.plan(jpeg.info(), orientation, outputs)?;
                let first = largest(&plans, rect);
                let resizes = plans.len() > 1 || plans[0].is_some();
                let sources = if resizes && jpeg.is_planar() {
                    let targets: Vec<Target> = plans
                        .into_iter()
                        .enumerate()
                        .map(|(i, plan)| {
                            let plan = plan.unwrap_or_else(|| ResizePlan::identity(rect));
                            let plan = plan.offset(rect);
                            Target {
                                windows: plan.windows,
                                width: plan.width,
                                height: plan.height,
                                // Turning, borders and overlays could split the repeated
                                // colour samples.
                                half_chroma: !to_rgb(i)
                                    && (formats[i] == Format::WebP
                                        || jpeg_out::halves_chroma(quality(i)))
                                    && orientation == Orientation::default()
                                    && !self.adds_border(&outputs[i])
                                    && self.overlays.is_empty(),
                            }
                        })
                        .collect();
                    jpeg.into_resized(&targets, first, self.fast_shrink, &mut budget)?
                        .into_iter()
                        .enumerate()
                        .map(|(i, resized)| {
                            if to_rgb(i) && resized.info().format == PixelFormat::YCbCr {
                                Box::new(ToRgb::new(resized)) as Box<dyn RowSource>
                            } else {
                                Box::new(resized)
                            }
                        })
                        .collect()
                } else {
                    // Mixing ink and light do not work the same, so this one
                    // comes before the resize.
                    let rows: Box<dyn RowSource> = if let Some(from_cmyk) = from_cmyk {
                        jpeg.keep_cmyk();
                        Box::new(ToSrgb::new(jpeg.into_rows(&mut budget)?, from_cmyk))
                    } else {
                        Box::new(jpeg.into_rows(&mut budget)?)
                    };
                    self.crop_and_resize(rows, rect, plans, &formats, first, srgb, &mut budget)?
                };
                (sources, first, orientation, metadata)
            }
            Format::Gif => {
                let first = GifFrames::new(input, false, &mut budget)?.first()?;
                self.build_rgb(
                    first,
                    Orientation::default(),
                    Metadata::default(),
                    &formats,
                    outputs,
                    srgb,
                    &mut conversion,
                    &mut budget,
                )?
            }
            Format::Png => {
                let deep = outputs.iter().any(|o| self.kind_of(o) == Kind::Deep);
                let mut png = PngSource::new(input, self.keep_metadata, deep, &mut budget)?;
                let (orientation, metadata) = (png.orientation(), png.take_metadata());
                self.build_rgb(
                    png,
                    orientation,
                    metadata,
                    &formats,
                    outputs,
                    srgb,
                    &mut conversion,
                    &mut budget,
                )?
            }
            #[cfg(feature = "avif")]
            Format::Avif => {
                let mut avif = AvifSource::new(input, self.keep_metadata, &mut budget)?;
                let (orientation, metadata) = (avif.orientation(), avif.take_metadata());
                self.build_rgb(
                    avif,
                    orientation,
                    metadata,
                    &formats,
                    outputs,
                    srgb,
                    &mut conversion,
                    &mut budget,
                )?
            }
            Format::WebP => {
                let mut webp = WebpSource::new(input, self.keep_metadata, &mut budget)?;
                let (orientation, metadata) = (webp.orientation(), webp.take_metadata());
                self.build_rgb(
                    webp,
                    orientation,
                    metadata,
                    &formats,
                    outputs,
                    srgb,
                    &mut conversion,
                    &mut budget,
                )?
            }
        };
        self.finish(
            resized,
            conversion,
            &formats,
            outputs,
            settings,
            &mut budget,
        )
    }

    /// Adds the stages that come after resizing.
    fn finish(
        &self,
        (sources, first, orientation, metadata): Resized,
        conversion: Option<Conversion>,
        formats: &[Format],
        outputs: &[Output],
        settings: Settings,
        budget: &mut Budget,
    ) -> Result<(Vec<Job>, usize)> {
        let quality = |i: usize| self.quality_of(&outputs[i], formats[i]);
        let mut jobs = Vec::with_capacity(sources.len());
        for (i, (mut source, format)) in
            sources.into_iter().zip(formats.iter().copied()).enumerate()
        {
            // There is no place for a profile in it.
            let own = if format == Format::Gif && conversion.is_none() {
                match &metadata.profile {
                    Some(profile) => Conversion::new(profile, source.info().format, budget)?,
                    None => None,
                }
            } else {
                None
            };
            let conversion = own.as_ref().or(conversion.as_ref());
            match conversion {
                None | Some(Conversion::None) => {}
                Some(conversion) => source = Box::new(ToSrgb::new(source, conversion.clone())),
            }
            let kind = self.kind_of(&outputs[i]);
            if source.info().format.is_deep() && kind != Kind::Deep {
                source = Box::new(Narrow::new(source));
            }
            if format == Format::Jpeg && source.info().format.has_alpha() {
                source = Box::new(Flatten::new(source, self.background));
            }
            if self.grayscale && !source.info().format.is_gray() {
                source = Box::new(Gray::new(source));
            }
            if let Some(sigma) = self.blur {
                source = if source.info().format.has_alpha() {
                    let blur = Blur::new(Premultiply::new(source), sigma, budget)?;
                    Box::new(Unpremultiply::new(blur))
                } else {
                    Box::new(Blur::new(source, sigma, budget)?)
                };
            }
            if let Some((sigma, amount)) = self.sharpen {
                source = Box::new(Sharpen::new(source, sigma, amount, budget)?);
            }
            if orientation != Orientation::default() {
                source = Box::new(Orient::new(source, orientation, budget)?);
            }
            if self.adds_border(&outputs[i]) {
                let sides = self.border_for(&outputs[i], source.info())?;
                source = Box::new(Pad::new(source, sides, self.background));
            }
            for overlay in &self.overlays {
                let info = source.info();
                let size = (info.width, info.height);
                let image = &overlay.image;
                let mut picture = image.picture(overlay.share, size, settings.limits, budget)?;
                let profile = metadata.profile.as_ref();
                let own = profile.filter(|p| {
                    let same = self.grayscale || profile::fits(p, info.format);
                    conversion.is_none() && same
                });
                if let Some(own) = own.filter(|p| profile::fits(p, PixelFormat::Rgb)) {
                    srgb::from_srgb(own, &mut picture.pixels, budget)?;
                }
                source = Box::new(Compose::new(source, overlay, picture));
            }
            debug_assert!(format != Format::Png || source.info().format != PixelFormat::YCbCr);
            let stored = match (format, source.info().format) {
                // It has no gray.
                (Format::WebP, PixelFormat::Luma | PixelFormat::LumaA) => PixelFormat::Rgb,
                (_, stored) => stored,
            };
            let fits = |p: &&Vec<u8>| conversion.is_none() && profile::fits(p, stored);
            let profile = metadata.profile.as_ref();
            let gray = if self.grayscale && conversion.is_none() && stored.is_gray() {
                profile.and_then(|p| profile::to_gray(p))
            } else {
                None
            };
            let mut kept = Metadata {
                profile: gray.or_else(|| profile.filter(fits).cloned()),
                ..Default::default()
            };
            if self.keep_metadata {
                // Without turning it, the viewer still has to.
                let left = if self.auto_orient {
                    Orientation::default()
                } else {
                    metadata.orientation
                };
                kept.orientation = left;
                let info = source.info();
                let changes = Changes {
                    orientation: left,
                    to_srgb: conversion.is_some(),
                    size: (info.width, info.height),
                };
                let (exif, xmp) = (metadata.exif.as_ref(), metadata.xmp.as_ref());
                kept.exif = exif.and_then(|exif| metadata::update_exif(exif, changes));
                kept.xmp = xmp.and_then(|xmp| metadata::update_xmp(xmp, changes));
            }
            // The input, ours and the encoder's copy.
            budget.claim(&[kept.len(), 3])?;
            if format == Format::WebP {
                let info = source.info();
                budget.claim(&[if kind == Kind::Lossless {
                    webp::lossless_memory(info)
                } else {
                    webp::encoder_memory(info)
                }])?;
            }
            #[cfg(feature = "avif")]
            if format == Format::Avif {
                let info = source.info();
                let each = avif::encoder_memory(info.format, quality(i));
                budget.claim(&[info.width, info.height, each])?;
            }
            if format == Format::Gif {
                let info = source.info();
                budget.claim(&[info.width, info.height, gif::ENCODER_MEMORY])?;
                budget.claim(&[palette::Histogram::MEMORY + (1 << 20)])?;
            }
            if format == Format::Png {
                png::claim_encoder(source.info(), kind.for_png(self.dither), budget)?;
            }
            jobs.push(Job {
                source,
                format,
                kind,
                quality: quality(i),
                metadata: kept,
            });
        }
        Ok((jobs, first))
    }

    /// The part of [`build`](Self::build) for formats that hold gray or RGB.
    #[allow(clippy::too_many_arguments)]
    fn build_rgb(
        &self,
        source: impl RowSource + 'static,
        orientation: Orientation,
        metadata: Metadata,
        formats: &[Format],
        outputs: &[Output],
        srgb: bool,
        conversion: &mut Option<Conversion>,
        budget: &mut Budget,
    ) -> Result<Resized> {
        let orientation = self.wanted_turn(orientation);
        if let (true, Some(profile)) = (srgb, &metadata.profile) {
            *conversion = Conversion::new(profile, source.info().format, budget)?;
        }
        let (rect, plans) = self.plan(source.info(), orientation, outputs)?;
        let first = largest(&plans, rect);
        let sources = self.crop_and_resize(source, rect, plans, formats, first, srgb, budget)?;
        Ok((sources, first, orientation, metadata))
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

    /// The same, with what was asked for on top.
    fn wanted_turn(&self, stored: Orientation) -> Orientation {
        self.wanted_orientation(stored).then(self.turn)
    }

    fn kind_of(&self, output: &Output) -> Kind {
        if output.format.is_some() {
            output.kind
        } else {
            self.kind
        }
    }

    fn adds_border(&self, output: &Output) -> bool {
        let resize = output.resize.or(self.resize);
        self.border != [0; 4] || matches!(resize, Some((_, _, Fit::Pad)))
    }

    /// The border around an output that is finished otherwise.
    fn border_for(&self, output: &Output, info: ImageInfo) -> Result<Sides> {
        let [top, right, bottom, left] = self.border.map(|n| n as usize);
        let mut sides = Sides {
            top,
            right,
            bottom,
            left,
        };
        if let Some((w, h, Fit::Pad)) = output.resize.or(self.resize) {
            // The picture was made to fit in this.
            let (x, y) = (w as usize - info.width, h as usize - info.height);
            sides.left = left.saturating_add(x / 2);
            sides.right = right.saturating_add(x - x / 2);
            sides.top = top.saturating_add(y / 2);
            sides.bottom = bottom.saturating_add(y - y / 2);
        }
        let fits = |a: usize, b: usize, c| a.saturating_add(b).saturating_add(c) <= MAX_SIDE;
        if !fits(sides.left, sides.right, info.width) || !fits(sides.top, sides.bottom, info.height)
        {
            return Err(Error::InvalidArgument(format!(
                "a picture with borders can have at most {MAX_SIDE} px per side"
            )));
        }
        Ok(sides)
    }

    /// The part of the stored image to use, and how to resize it for each output.
    ///
    /// The crop and target sizes describe the upright picture. Turning it is
    /// cheapest at the end, so they are converted to the stored layout.
    fn plan(
        &self,
        info: ImageInfo,
        orientation: Orientation,
        outputs: &[Output],
    ) -> Result<(Rect, Vec<Option<ResizePlan>>)> {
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
        let mut plans = Vec::with_capacity(outputs.len());
        for output in outputs {
            plans.push(match output.resize.or(self.resize) {
                Some((w, h, fit)) => {
                    let (w, h) = orientation.swap((w, h));
                    let plan = plan_resize(size, (w, h, fit), self.enlarge)?;
                    Some(plan).filter(|p| !p.is_identity(size))
                }
                None => None,
            });
        }
        Ok((rect, plans))
    }

    #[allow(clippy::too_many_arguments)]
    fn crop_and_resize(
        &self,
        source: impl RowSource + 'static,
        rect: Rect,
        plans: Vec<Option<ResizePlan>>,
        formats: &[Format],
        first: usize,
        srgb: bool,
        budget: &mut Budget,
    ) -> Result<Vec<Box<dyn RowSource>>> {
        let info = source.info();
        let mut source: Box<dyn RowSource> = Box::new(source);
        if (rect.width, rect.height) != (info.width, info.height) {
            source = Box::new(Crop::new(source, rect));
        }
        // A background in sRGB has to wait until the image is too, and one in 8 bits
        // as well.
        let background =
            |to| (to == Format::Jpeg && !srgb && !info.format.is_deep()).then_some(self.background);
        if plans.len() > 1 {
            let wants: Vec<Want> = plans
                .into_iter()
                .zip(formats)
                .map(|(plan, &to)| Want {
                    background: background(to),
                    resize: plan.map(|p| (p.windows, p.width, p.height)),
                })
                .collect();
            return split::split(source, &wants, first, budget);
        }
        if let (true, Some(background)) = (info.format.has_alpha(), background(formats[0])) {
            source = Box::new(Flatten::new(source, background));
        }
        if let Some(plan) = plans.into_iter().flatten().next() {
            source = resize(source, plan, budget)?;
        }
        Ok(vec![source])
    }
}

/// The output format that the extension of a path stands for, if it has one.
fn format_of(path: &Path) -> Result<Option<Format>> {
    let Some(e) = path.extension() else {
        return Ok(None);
    };
    #[cfg(feature = "avif")]
    if e.eq_ignore_ascii_case("avif") {
        return Ok(Some(Format::Avif));
    }
    if e.eq_ignore_ascii_case("png") {
        Ok(Some(Format::Png))
    } else if e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg") {
        Ok(Some(Format::Jpeg))
    } else if e.eq_ignore_ascii_case("webp") {
        Ok(Some(Format::WebP))
    } else if e.eq_ignore_ascii_case("gif") {
        Ok(Some(Format::Gif))
    } else {
        Err(Error::InvalidArgument(format!(
            "cannot tell the output format from the extension {e:?}; \
             use .jpg, .jpeg, .png, .webp or .gif, or call jpeg() or another format"
        )))
    }
}

/// The plan with the most pixels.
fn largest(plans: &[Option<ResizePlan>], rect: Rect) -> usize {
    let pixels = |i: &usize| match &plans[*i] {
        Some(p) => p.width * p.height,
        None => rect.width * rect.height,
    };
    (0..plans.len()).max_by_key(pixels).unwrap_or(0)
}

fn sniff<R: Read + Seek>(input: &mut R) -> Result<Format> {
    let mut magic = Vec::new();
    input.by_ref().take(256).read_to_end(&mut magic)?;
    input.seek(SeekFrom::Start(0))?;
    #[cfg(feature = "avif")]
    if avif::is_avif(&magic) {
        return Ok(Format::Avif);
    }
    if magic.starts_with(&[0xFF, 0xD8]) {
        Ok(Format::Jpeg)
    } else if magic.starts_with(b"\x89PNG\r\n\x1a\n") {
        Ok(Format::Png)
    } else if magic.starts_with(b"GIF87a") || magic.starts_with(b"GIF89a") {
        Ok(Format::Gif)
    } else if magic.starts_with(b"RIFF") && magic.get(8..12) == Some(b"WEBP") {
        Ok(Format::WebP)
    } else {
        Err(Error::Decode("not a JPEG, PNG, WebP or GIF file".into()))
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
    /// Keeps every pixel of the cropped image.
    fn identity(rect: Rect) -> Self {
        Self {
            windows: (Window::whole(rect.width), Window::whole(rect.height)),
            width: rect.width,
            height: rect.height,
        }
    }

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

/// The largest side that can be asked for.
const MAX_SIDE: usize = 65535;

fn plan_resize(
    (sw, sh): (usize, usize),
    (w, h, fit): (u32, u32, Fit),
    enlarge: bool,
) -> Result<ResizePlan> {
    if w == 0 || h == 0 || w as usize > MAX_SIDE || h as usize > MAX_SIDE {
        return Err(Error::InvalidArgument(
            "output size must be 1 to 65535 px per side".into(),
        ));
    }
    let (mut w, mut h) = (w as usize, h as usize);
    if !enlarge {
        let (scale_x, scale_y) = (w as f64 / sw as f64, h as f64 / sh as f64);
        // `Inside` leaves room on one side, which does not count.
        let scale = match fit {
            Fit::Inside | Fit::Pad => scale_x.min(scale_y),
            Fit::Cover | Fit::Fill => scale_x.max(scale_y),
        };
        if scale > 1.0 {
            let side = |n: usize, max: usize| ((n as f64 / scale).round() as usize).clamp(1, max);
            (w, h) = match fit {
                Fit::Inside | Fit::Pad => (sw, sh),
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
        // The borders come later.
        Fit::Inside | Fit::Pad => {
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
        assert!(text.len() < 250);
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
