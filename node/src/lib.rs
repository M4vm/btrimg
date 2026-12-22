//! The native half of the Node.js package. `index.js` collects the steps and passes
//! them on in one go, so that there is a single call to run in the background.

use std::panic::{catch_unwind, AssertUnwindSafe};

use btrimg::{Error, Fit, Format, Output, Overlay, Pipeline, Position};
use napi::bindgen_prelude::{AsyncTask, Buffer, Either};
use napi::{Env, Task};
use napi_derive::napi;

/// A path, or the content of a file.
type Input = Either<String, Buffer>;

#[napi(object)]
pub struct Resize {
    pub width: u32,
    pub height: u32,
    pub fit: String,
}

#[napi(object)]
pub struct Encoding {
    pub format: String,
    pub quality: Option<u32>,
    pub colours: Option<u32>,
}

#[napi(object)]
#[derive(Default)]
pub struct OutputSettings {
    pub resize: Option<Resize>,
    pub encoding: Option<Encoding>,
}

#[napi(object)]
pub struct OverlaySettings {
    pub input: Input,
    pub settings: Settings,
    pub position: Option<String>,
    pub margin: Option<Vec<i32>>,
    pub opacity: Option<f64>,
    pub share: Option<f64>,
    pub tile: Option<bool>,
}

#[napi(object)]
#[derive(Default)]
pub struct Settings {
    pub resize: Option<Resize>,
    pub encoding: Option<Encoding>,
    /// Degrees, or `h` and `v` for flips, in order.
    pub turns: Option<Vec<String>>,
    pub crop: Option<Vec<u32>>,
    pub pad: Option<Vec<u32>>,
    pub overlays: Option<Vec<OverlaySettings>>,
    pub background: Option<Vec<u8>>,
    pub sharpen: Option<Vec<f64>>,
    pub blur: Option<f64>,
    pub grayscale: Option<bool>,
    pub dither: Option<bool>,
    pub enlarge: Option<bool>,
    pub auto_orient: Option<bool>,
    pub fast_shrink: Option<bool>,
    pub to_srgb: Option<bool>,
    pub keep_metadata: Option<bool>,
    pub animated: Option<bool>,
    pub avif_speed: Option<String>,
    pub max_pixels: Option<f64>,
    pub max_memory: Option<f64>,
}

#[napi(object)]
pub struct Info {
    pub format: String,
    pub width: u32,
    pub height: u32,
    pub orientation: u32,
    pub has_alpha: bool,
    pub frames: u32,
}

fn invalid(what: String) -> Error {
    Error::InvalidArgument(what)
}

/// `index.js` takes the first word off and makes it the code of the error.
fn failure(error: Error) -> napi::Error {
    let code = match &error {
        Error::Io(_) => "IO",
        Error::Decode(_) => "DECODE",
        Error::Encode(_) => "ENCODE",
        Error::InvalidArgument(_) => "INVALID_ARGUMENT",
        Error::LimitExceeded(_) => "LIMIT_EXCEEDED",
        _ => "OTHER",
    };
    napi::Error::from_reason(format!("{code} {error}"))
}

fn fit(resize: &Resize) -> Result<(u32, u32, Fit), Error> {
    let fit = match &resize.fit[..] {
        "inside" => Fit::Inside,
        "cover" => Fit::Cover,
        "fill" => Fit::Fill,
        "pad" => Fit::Pad,
        other => return Err(invalid(format!("unknown fit {other:?}"))),
    };
    Ok((resize.width, resize.height, fit))
}

fn quality(encoding: &Encoding, default: u8) -> u8 {
    // Too large a number is refused later.
    encoding
        .quality
        .map_or(default, |q| u8::try_from(q).unwrap_or(u8::MAX))
}

fn colours(encoding: &Encoding) -> u16 {
    let colours = encoding.colours.unwrap_or(256);
    u16::try_from(colours).unwrap_or(u16::MAX)
}

/// `Pipeline` and `Output` have the same methods for this.
macro_rules! encode {
    ($to:expr, $encoding:expr) => {
        match &$encoding.format[..] {
            "jpeg" => $to.jpeg(quality($encoding, 80)),
            "webp" => $to.webp(quality($encoding, 80)),
            "webp-lossless" => $to.webp_lossless(),
            "png" => $to.png(),
            "png16" => $to.png16(),
            "png-palette" => $to.png_palette(colours($encoding)),
            "gif" => $to.gif(),
            #[cfg(feature = "avif")]
            "avif" => $to.avif(quality($encoding, 55)),
            other => return Err(invalid(format!("this build cannot write {other:?}"))),
        }
    };
}

fn output(settings: &OutputSettings) -> Result<Output, Error> {
    let mut output = Output::new();
    if let Some(resize) = &settings.resize {
        let (width, height, fit) = fit(resize)?;
        output = output.resize(width, height, fit);
    }
    if let Some(encoding) = &settings.encoding {
        output = encode!(output, encoding);
    }
    Ok(output)
}

fn numbers<T: Copy, const N: usize>(list: &[T], what: &str) -> Result<[T; N], Error> {
    list.try_into()
        .map_err(|_| invalid(format!("{what} takes {N} numbers")))
}

fn position(name: &str) -> Result<Position, Error> {
    Ok(match name {
        "top-left" => Position::TopLeft,
        "top" => Position::Top,
        "top-right" => Position::TopRight,
        "left" => Position::Left,
        "center" => Position::Center,
        "right" => Position::Right,
        "bottom-left" => Position::BottomLeft,
        "bottom" => Position::Bottom,
        "bottom-right" => Position::BottomRight,
        other => return Err(invalid(format!("unknown position {other:?}"))),
    })
}

fn pipeline(input: Input, settings: Settings) -> Result<Pipeline, Error> {
    let mut p = match input {
        Either::A(path) => btrimg::open(path),
        Either::B(bytes) => btrimg::from_bytes(Vec::from(bytes)),
    };
    for turn in settings.turns.unwrap_or_default() {
        p = match &turn[..] {
            "h" => p.flip_horizontal(),
            "v" => p.flip_vertical(),
            degrees => {
                let degrees = degrees.parse();
                p.rotate(degrees.map_err(|_| invalid(format!("cannot rotate by {turn}")))?)
            }
        };
    }
    if let Some(crop) = settings.crop {
        let [x, y, width, height] = numbers(&crop, "crop")?;
        p = p.crop(x, y, width, height);
    }
    if let Some(resize) = &settings.resize {
        let (width, height, fit) = fit(resize)?;
        p = p.resize(width, height, fit);
    }
    if let Some(pad) = settings.pad {
        let [top, right, bottom, left] = numbers(&pad, "pad")?;
        p = p.pad(top, right, bottom, left);
    }
    if let Some(background) = settings.background {
        p = p.background(numbers(&background, "background")?);
    }
    if let Some(sigma) = settings.blur {
        p = p.blur(sigma as f32);
    }
    if let Some(sharpen) = settings.sharpen {
        let [sigma, amount] = numbers(&sharpen, "sharpen")?;
        p = p.sharpen(sigma as f32, amount as f32);
    }
    for (value, set) in [
        (settings.grayscale, Pipeline::grayscale as fn(_, _) -> _),
        (settings.dither, Pipeline::dither),
        (settings.enlarge, Pipeline::enlarge),
        (settings.auto_orient, Pipeline::auto_orient),
        (settings.fast_shrink, Pipeline::fast_shrink),
        (settings.to_srgb, Pipeline::to_srgb),
        (settings.keep_metadata, Pipeline::keep_metadata),
        (settings.animated, Pipeline::animated),
    ] {
        if let Some(on) = value {
            p = set(p, on);
        }
    }
    // `as` turns negative numbers into 0, which allows nothing.
    if let Some(pixels) = settings.max_pixels {
        p = p.max_pixels(pixels as u64);
    }
    if let Some(bytes) = settings.max_memory {
        p = p.max_memory(bytes as u64);
    }
    if let Some(encoding) = &settings.encoding {
        p = encode!(p, encoding);
    }
    if let Some(speed) = settings.avif_speed {
        #[cfg(feature = "avif")]
        {
            p = p.avif_speed(match &speed[..] {
                "fast" => btrimg::AvifSpeed::Fast,
                "medium" => btrimg::AvifSpeed::Medium,
                "slow" => btrimg::AvifSpeed::Slow,
                _ => return Err(invalid(format!("unknown speed {speed:?}"))),
            });
        }
        #[cfg(not(feature = "avif"))]
        return Err(invalid(format!(
            "this build has no AVIF to set to {speed:?}"
        )));
    }
    for settings in settings.overlays.unwrap_or_default() {
        let mut overlay = Overlay::new(pipeline(settings.input, settings.settings)?);
        if let Some(name) = settings.position {
            overlay = overlay.position(position(&name)?);
        }
        if let Some(margin) = settings.margin {
            let [x, y] = numbers(&margin, "margin")?;
            overlay = overlay.margin(x, y);
        }
        if let Some(opacity) = settings.opacity {
            overlay = overlay.opacity(opacity as f32);
        }
        if let Some(share) = settings.share {
            overlay = overlay.share(share as f32);
        }
        p = p.overlay(overlay.tile(settings.tile.unwrap_or(false)));
    }
    Ok(p)
}

/// A panic must not reach Node, which would end the process.
fn guard<T>(f: impl FnOnce() -> Result<T, Error>) -> napi::Result<T> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(result) => result.map_err(failure),
        Err(_) => Err(napi::Error::from_reason("OTHER internal error in btrimg")),
    }
}

/// Work for a thread in the background.
pub struct Run {
    work: Option<(Pipeline, Vec<Output>)>,
    /// Where to write to, instead of returning the images.
    paths: Option<Vec<String>>,
}

impl Task for Run {
    type Output = Vec<Vec<u8>>;
    type JsValue = Vec<Buffer>;

    fn compute(&mut self) -> napi::Result<Self::Output> {
        let (pipeline, outputs) = self.work.take().expect("a task runs once");
        let paths = self.paths.take();
        guard(|| match paths {
            Some(paths) => {
                pipeline.save_many(paths.into_iter().zip(outputs))?;
                Ok(Vec::new())
            }
            None => pipeline.to_bytes_many(outputs),
        })
    }

    fn resolve(&mut self, _: Env, output: Self::Output) -> napi::Result<Self::JsValue> {
        Ok(output.into_iter().map(Buffer::from).collect())
    }
}

/// The same for reading the headers.
pub struct ReadInfo(Pipeline);

impl Task for ReadInfo {
    type Output = btrimg::Info;
    type JsValue = Info;

    fn compute(&mut self) -> napi::Result<Self::Output> {
        guard(|| self.0.info())
    }

    fn resolve(&mut self, _: Env, info: Self::Output) -> napi::Result<Self::JsValue> {
        let format = match info.format {
            Format::Jpeg => "jpeg",
            Format::Png => "png",
            Format::WebP => "webp",
            Format::Gif => "gif",
            #[cfg(feature = "avif")]
            Format::Avif => "avif",
            _ => "unknown",
        };
        Ok(Info {
            format: format.into(),
            width: info.width,
            height: info.height,
            orientation: info.orientation.into(),
            has_alpha: info.has_alpha,
            frames: info.frames,
        })
    }
}

#[napi]
pub fn run(
    input: Input,
    settings: Settings,
    outputs: Vec<OutputSettings>,
    paths: Option<Vec<String>>,
) -> napi::Result<AsyncTask<Run>> {
    let outputs: Result<Vec<Output>, Error> = outputs.iter().map(output).collect();
    let work = pipeline(input, settings).and_then(|p| Ok((p, outputs?)));
    Ok(AsyncTask::new(Run {
        work: Some(work.map_err(failure)?),
        paths,
    }))
}

#[napi]
pub fn info(input: Input, settings: Settings) -> napi::Result<AsyncTask<ReadInfo>> {
    let pipeline = pipeline(input, settings).map_err(failure)?;
    Ok(AsyncTask::new(ReadInfo(pipeline)))
}
