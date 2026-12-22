//! The last 16 bytes choose the operations; the rest is the image file.
#![no_main]

use btrimg::{AvifSpeed, Fit, Output, Overlay, Position};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Some((image, ops)) = data.split_last_chunk::<16>() else {
        return;
    };
    let [flags, w, h, x, y, cw, ch, quality, format, steps, blur, sharpen, amount, place, colours, more] =
        *ops;
    let mut p = btrimg::from_bytes(image)
        .max_pixels(1 << 20)
        .max_memory(16 << 20);
    if flags & 1 != 0 {
        p = p.crop(x.into(), y.into(), cw.into(), ch.into());
    }
    if flags & 2 != 0 {
        let fit = [Fit::Inside, Fit::Cover, Fit::Fill, Fit::Pad][usize::from(flags >> 6)];
        p = p.resize(w.into(), h.into(), fit);
    }
    p = match flags >> 2 & 3 {
        0 => p.png(),
        1 => p.jpeg(quality & 127),
        2 => p.webp(quality & 127),
        _ => p,
    };
    p = match format & 15 {
        1 => p.png16(),
        2 => p.png_palette(colours.into()),
        3 => p.gif(),
        4 => p.webp_lossless(),
        5 => p.avif(quality & 127).avif_speed(AvifSpeed::Fast),
        _ => p,
    };
    p = p.dither(format & 16 == 0);
    p = p.keep_metadata(steps & 1 != 0).animated(steps & 2 != 0);
    p = p.grayscale(steps & 4 != 0);
    if steps & 8 != 0 {
        p = p.blur(f32::from(blur) / 8.0);
    }
    if steps & 16 != 0 {
        p = p.sharpen(f32::from(sharpen) / 16.0, f32::from(amount) / 32.0);
    }
    if steps & 32 != 0 {
        // The picture on top of itself.
        let top = btrimg::from_bytes(image).resize((colours & 31).into(), 20, Fit::Inside);
        let position = [
            Position::TopLeft,
            Position::Top,
            Position::Right,
            Position::Center,
            Position::BottomRight,
        ][usize::from(place) % 5];
        let mut overlay = Overlay::new(top)
            .position(position)
            .margin(i32::from(more as i8), i32::from(place as i8))
            .opacity(f32::from(amount) / 255.0)
            .tile(steps & 64 != 0);
        if steps & 128 != 0 {
            overlay = overlay.share(f32::from(more) / 255.0);
        }
        p = p.overlay(overlay);
    }
    p = p.auto_orient(flags & 16 == 0).fast_shrink(flags & 32 == 0);
    p = p.enlarge(quality & 128 == 0).to_srgb(y & 64 != 0);
    p = p.rotate(i32::from(ch >> 6) * 90);
    if cw & 64 != 0 {
        p = p.flip_horizontal();
    }
    if cw & 128 != 0 {
        p = p.pad(1, (cw & 7).into(), 0, (ch & 7).into());
    }
    let info = p.info();
    let outputs = [
        Output::new(),
        Output::new().resize(h.into(), x.into(), Fit::Cover).png(),
        Output::new().resize(20, w.into(), Fit::Fill).webp(60),
    ];
    let count = if y & 128 == 0 { 1 } else { 3 };
    if p.to_bytes_many(outputs[..count].iter().copied()).is_ok() {
        info.expect("a file that decodes has a readable header");
    }
});
