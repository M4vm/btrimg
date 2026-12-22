//! The last bytes choose the operations; the rest is the image file.
#![no_main]

use btrimg::{Fit, Output};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Some((image, ops)) = data.split_last_chunk::<8>() else {
        return;
    };
    let [flags, w, h, x, y, cw, ch, quality] = *ops;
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
