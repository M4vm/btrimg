//! WebP in and out, read back with another decoder.

use std::io::Cursor;

use btrimg::{Error, Fit, Format, Output};
use image_webp::{ColorType, WebPDecoder, WebPEncoder};

/// A picture with smooth parts, edges and detail.
fn picture(width: usize, height: usize) -> Vec<u8> {
    let mut seed = 7u32;
    let mut out = Vec::new();
    for y in 0..height {
        for x in 0..width {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = if y > height / 2 { seed >> 27 } else { 0 };
            let edge = if (x / 23 + y / 17) % 4 == 0 { 90 } else { 0 };
            let wave = ((x as f32 / 9.0).sin() * 20.0 + 20.0) as u32;
            out.extend(
                [
                    x as u32 % 100 + edge,
                    y as u32 % 130 + noise + wave,
                    60 + edge + noise,
                ]
                .map(|v| v.min(255) as u8),
            );
        }
    }
    out
}

fn png(width: usize, height: usize, color: png::ColorType, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut e = png::Encoder::new(&mut out, width as u32, height as u32);
    e.set_color(color);
    e.write_header().unwrap().write_image_data(data).unwrap();
    out
}

/// Width, height, channels and pixels.
fn read(webp: &[u8]) -> (usize, usize, usize, Vec<u8>) {
    let mut d = WebPDecoder::new(Cursor::new(webp)).unwrap();
    let mut data = vec![0; d.output_buffer_size().unwrap()];
    d.read_image(&mut data).unwrap();
    let (w, h) = d.dimensions();
    (
        w as usize,
        h as usize,
        if d.has_alpha() { 4 } else { 3 },
        data,
    )
}

fn lossless(width: usize, height: usize, color: ColorType, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    WebPEncoder::new(&mut out)
        .encode(data, width as u32, height as u32, color)
        .unwrap();
    out
}

/// Of the green channel, which is mostly brightness.
fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let pairs = a.iter().zip(b).skip(1).step_by(3);
    let sum: f64 = pairs
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum();
    10.0 * (65025.0 * (a.len() / 3) as f64 / sum.max(1e-9)).log10()
}

#[test]
fn every_size_and_quality_comes_back_alike() {
    // Any mistake in prediction spreads over the picture, so this would show it.
    for (w, h) in [
        (1, 1),
        (1, 40),
        (40, 1),
        (15, 17),
        (16, 16),
        (33, 47),
        (200, 151),
    ] {
        let data = picture(w, h);
        let src = png(w, h, png::ColorType::Rgb, &data);
        // Half-size colour keeps even the best quality under 35 to 37 dB here, also
        // with libwebp.
        let mut last = (0, 0.0);
        for (quality, least) in [(1, 15.0), (30, 24.0), (80, 30.0), (100, 34.0)] {
            let out = btrimg::from_bytes(&src[..])
                .webp(quality)
                .to_bytes()
                .unwrap();
            let (rw, rh, channels, pixels) = read(&out);
            assert_eq!((rw, rh, channels), (w, h, 3));
            let score = psnr(&data, &pixels);
            if w * h > 1000 {
                assert!(score > least, "{w}x{h} at {quality}: {score:.1} dB");
                assert!(out.len() > last.0 && score > last.1, "{w}x{h} at {quality}");
            }
            last = (out.len(), score);
        }
    }
}

#[test]
fn large_flat_and_extreme_pictures_survive() {
    // Black and white pixels give the largest coefficients there are.
    let (w, h) = (130, 70);
    let checks: Vec<u8> = (0..w * h)
        .flat_map(|i| {
            [if (i % w / 4 + i / w / 4) % 2 == 0 {
                255
            } else {
                0
            }; 3]
        })
        .collect();
    let src = png(w, h, png::ColorType::Rgb, &checks);
    let out = btrimg::from_bytes(src).webp(100).to_bytes().unwrap();
    assert!(psnr(&checks, &read(&out).3) > 35.0);

    let flat = vec![77; 3000 * 2000];
    let src = png(3000, 2000, png::ColorType::Grayscale, &flat);
    let out = btrimg::from_bytes(src).webp(80).to_bytes().unwrap();
    assert!(out.len() < 11_000, "{}", out.len());
    assert!(read(&out).3.iter().all(|v| v.abs_diff(77) <= 1));
}

#[test]
fn jpeg_colours_survive_without_a_trip_through_rgb() {
    let (w, h) = (160, 120);
    let bands = [
        [250, 30, 20],
        [20, 200, 60],
        [30, 40, 220],
        [255, 255, 255],
        [0, 0, 0],
    ];
    let data: Vec<u8> = (0..w * h).flat_map(|i| bands[i % w / 32]).collect();
    let mut src = Vec::new();
    jpeg_encoder::Encoder::new(&mut src, 98)
        .encode(&data, w as u16, h as u16, jpeg_encoder::ColorType::Rgb)
        .unwrap();
    for resize in [false, true] {
        let mut p = btrimg::from_bytes(&src[..]).webp(95);
        if resize {
            p = p.resize(80, 60, Fit::Fill);
        }
        let (w, h, _, pixels) = read(&p.to_bytes().unwrap());
        for (i, band) in bands.iter().enumerate() {
            let at = (h / 2 * w + w / 10 + i * w / 5) * 3;
            for c in 0..3 {
                assert!(
                    pixels[at + c].abs_diff(band[c]) <= 6,
                    "{band:?} {:?}",
                    &pixels[at..at + 3]
                );
            }
        }
    }
}

#[test]
fn transparency_is_exact_and_only_stored_when_used() {
    let (w, h) = (61, 43);
    let colours = picture(w, h);
    let rgba = |alpha: &dyn Fn(usize) -> u8| -> Vec<u8> {
        let pixels = colours.chunks_exact(3).enumerate();
        pixels
            .flat_map(|(i, p)| [p[0], p[1], p[2], alpha(i)])
            .collect()
    };
    let data = rgba(&|i| (i * 7 % 256) as u8);
    let src = png(w, h, png::ColorType::Rgba, &data);
    let out = btrimg::from_bytes(src).webp(80).to_bytes().unwrap();
    let (rw, rh, channels, pixels) = read(&out);
    assert_eq!((rw, rh, channels), (w, h, 4));
    assert!(data
        .chunks_exact(4)
        .zip(pixels.chunks_exact(4))
        .all(|(a, b)| a[3] == b[3]));

    let opaque = png(w, h, png::ColorType::Rgba, &rgba(&|_| 255));
    let out = btrimg::from_bytes(opaque).webp(80).to_bytes().unwrap();
    assert_eq!(read(&out).2, 3);

    // Gray with transparency.
    let gray = png(
        2,
        2,
        png::ColorType::GrayscaleAlpha,
        &[200, 0, 200, 90, 200, 180, 200, 255],
    );
    let (_, _, _, pixels) = read(&btrimg::from_bytes(gray).webp(90).to_bytes().unwrap());
    let alpha: Vec<u8> = pixels.chunks_exact(4).map(|p| p[3]).collect();
    assert_eq!(alpha, [0, 90, 180, 255]);
    assert!(pixels[12].abs_diff(200) < 4);
}

#[test]
fn transparency_of_drawings_and_large_pictures_is_exact() {
    // Large enough to be stored in a way that was only tried on its start.
    let (w, h) = (900, 800);
    let mut seed = 5u32;
    let data: Vec<u8> = (0..w * h)
        .flat_map(|i| {
            let (x, y) = (i % w, i / w);
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let alpha = if y < 300 {
                if (x / 40 + y / 30) % 2 == 0 {
                    255
                } else {
                    0
                }
            } else {
                (x / 4 + y / 9) as u8 ^ (seed >> 30) as u8
            };
            [90, 100, 110, alpha]
        })
        .collect();
    let src = png(w, h, png::ColorType::Rgba, &data);
    let out = btrimg::from_bytes(src).webp(80).to_bytes().unwrap();
    let (.., channels, pixels) = read(&out);
    assert_eq!(channels, 4);
    let alpha = |data: &[u8]| -> Vec<u8> { data.chunks_exact(4).map(|p| p[3]).collect() };
    assert!(alpha(&pixels) == alpha(&data));
}

#[test]
fn reads_lossless_lossy_and_transparent_webp() {
    let (w, h) = (50, 30);
    let data = picture(w, h);
    let src = lossless(w, h, ColorType::Rgb8, &data);
    let to_png = |src: &[u8]| {
        let out = btrimg::from_bytes(src).png().to_bytes().unwrap();
        let mut r = png::Decoder::new(Cursor::new(out)).read_info().unwrap();
        let mut data = vec![0; r.output_buffer_size().unwrap()];
        r.next_frame(&mut data).unwrap();
        data
    };
    assert_eq!(to_png(&src), data);
    let info = btrimg::from_bytes(&src[..]).info().unwrap();
    assert_eq!(
        (info.format, info.width, info.height),
        (Format::WebP, 50, 30)
    );
    assert!(!info.has_alpha);

    let rgba: Vec<u8> = data
        .chunks_exact(3)
        .flat_map(|p| [p[0], p[1], p[2], p[0]])
        .collect();
    let src = lossless(w, h, ColorType::Rgba8, &rgba);
    assert!(btrimg::from_bytes(&src[..]).info().unwrap().has_alpha);
    assert_eq!(to_png(&src), rgba);

    // Our own output, with and without transparency. The format is kept.
    for src in [lossless(w, h, ColorType::Rgb8, &data), src] {
        let lossy = btrimg::from_bytes(src).to_bytes().unwrap();
        assert_eq!(to_png(&lossy), read(&lossy).3);
    }
}

#[test]
fn reads_the_first_frame_of_an_animation() {
    let frame = |colour: [u8; 3]| {
        let file = lossless(8, 6, ColorType::Rgb8, &colour.repeat(48));
        let mut chunk = vec![0; 6];
        chunk.extend([7, 0, 0, 5, 0, 0, 100, 0, 0, 0]);
        chunk.extend(&file[12..]);
        chunk
    };
    let mut chunks = Vec::new();
    let mut add = |name: &[u8], data: &[u8]| {
        chunks.extend(name);
        chunks.extend((data.len() as u32).to_le_bytes());
        chunks.extend(data);
        chunks.extend(&[0][..data.len() % 2]);
    };
    add(b"VP8X", &[2, 0, 0, 0, 7, 0, 0, 5, 0, 0]);
    add(b"ANIM", &[0; 6]);
    add(b"ANMF", &frame([200, 10, 30]));
    add(b"ANMF", &frame([0, 255, 0]));
    let mut file = b"RIFF".to_vec();
    file.extend((chunks.len() as u32 + 4).to_le_bytes());
    file.extend(b"WEBP");
    file.extend(chunks);
    let out = btrimg::from_bytes(file).webp(95).to_bytes().unwrap();
    let (w, h, _, pixels) = read(&out);
    assert_eq!((w, h), (8, 6));
    assert!(pixels[0].abs_diff(200) < 5 && pixels[1].abs_diff(10) < 5);
}

#[test]
fn metadata_is_used_like_in_other_formats() {
    let data = picture(20, 10);
    let mut profile = moxcms::ColorProfile::new_display_p3().encode().unwrap();
    for prefix in [&b""[..], b"Exif\0\0"] {
        let mut src = Vec::new();
        let mut e = WebPEncoder::new(&mut src);
        // Stored on its side.
        let mut exif = prefix.to_vec();
        exif.extend(b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0");
        e.set_exif_metadata(exif);
        e.set_icc_profile(profile.clone());
        e.encode(&data, 20, 10, ColorType::Rgb8).unwrap();

        let info = btrimg::from_bytes(&src[..]).info().unwrap();
        assert_eq!((info.width, info.height, info.orientation), (10, 20, 6));
        let kept = |p: btrimg::Pipeline| {
            let out = p.webp(80).to_bytes().unwrap();
            let mut d = WebPDecoder::new(Cursor::new(out)).unwrap();
            assert_eq!(d.dimensions(), (10, 20));
            d.icc_profile().unwrap()
        };
        assert_eq!(kept(btrimg::from_bytes(&src[..])), Some(profile.clone()));
        assert_eq!(kept(btrimg::from_bytes(&src[..]).to_srgb(true)), None);
        // An odd length, which has to be padded.
        profile.push(0);
    }
}

#[test]
fn limits_and_damage_are_errors() {
    let src = lossless(300, 200, ColorType::Rgb8, &picture(300, 200));
    let run = |src: &[u8], memory| btrimg::from_bytes(src).max_memory(memory).to_bytes();
    assert!(run(&src, 1 << 20).is_ok());
    assert!(matches!(run(&src, 100_000), Err(Error::LimitExceeded(_))));
    for len in [0, 11, 12, 20, 25, 30, src.len() / 2] {
        assert!(
            matches!(run(&src[..len], 1 << 20), Err(Error::Decode(_))),
            "{len}"
        );
    }

    // A small picture whose data claims to be a large one.
    let mut lie = b"RIFF\x30\0\0\0WEBPVP8X\x0A\0\0\0".to_vec();
    lie.extend([0, 0, 0, 0, 9, 0, 0, 9, 0, 0]);
    lie.extend(b"VP8 \x10\0\0\0\x10\0\0\x9D\x01\x2A\xFF\x3F\xFF\x3F");
    lie.extend([0; 6]);
    assert!(matches!(run(&lie, 1 << 20), Err(Error::Decode(_))));

    let wide = png(16384, 1, png::ColorType::Grayscale, &[0; 16384]);
    let result = btrimg::from_bytes(wide).webp(80).to_bytes();
    assert!(matches!(result, Err(Error::InvalidArgument(_))));
    let result = btrimg::from_bytes(src).webp(0).to_bytes();
    assert!(matches!(result, Err(Error::InvalidArgument(_))));
}

#[test]
fn mixes_with_other_formats() {
    let src = png(120, 90, png::ColorType::Rgb, &picture(120, 90));
    let dir = std::env::temp_dir().join(format!("btrimg-webp-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let small = Output::new().resize(40, 30, Fit::Fill);
    btrimg::from_bytes(&src[..])
        .save_many([
            (dir.join("a.webp"), Output::new()),
            (dir.join("b.jpg"), small),
            (dir.join("c.WEBP"), small),
        ])
        .unwrap();
    let alone = btrimg::from_bytes(&src[..])
        .resize(40, 30, Fit::Fill)
        .webp(80)
        .to_bytes()
        .unwrap();
    assert_eq!(std::fs::read(dir.join("c.WEBP")).unwrap(), alone);
    assert_eq!(read(&std::fs::read(dir.join("a.webp")).unwrap()).0, 120);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Made by Google's encoder with uncommon settings. One was changed by hand to
/// have regions of different quality without saying which.
#[test]
fn files_from_libwebp_decode_exactly() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/webp");
    let mut count = 0;
    for file in std::fs::read_dir(dir).unwrap() {
        let path = file.unwrap().path();
        let src = std::fs::read(&path).unwrap();
        let out = btrimg::from_bytes(&src[..]).png().to_bytes().unwrap();
        let mut r = png::Decoder::new(Cursor::new(out)).read_info().unwrap();
        let mut data = vec![0; r.output_buffer_size().unwrap()];
        r.next_frame(&mut data).unwrap();
        assert!(data == read(&src).3, "{path:?}");
        count += 1;

        // Damage is an error or gives wrong pixels, but never a panic.
        for i in (0..src.len()).step_by(7) {
            let mut bad = src.clone();
            bad[i] ^= 1 << (i % 8);
            let _ = btrimg::from_bytes(bad).max_memory(8 << 20).png().to_bytes();
        }
    }
    assert_eq!(count, 8);
}

#[test]
fn large_files_need_little_memory() {
    let (w, h) = (3000, 2000);
    let src = png(w, h, png::ColorType::Grayscale, &vec![9; w * h]);
    let small = |src: Vec<u8>, memory| {
        btrimg::from_bytes(src)
            .resize(60, 40, Fit::Fill)
            .max_memory(memory)
            .to_bytes()
    };
    let lossy = btrimg::from_bytes(src).webp(80).to_bytes().unwrap();
    small(lossy, 1 << 20).unwrap();
    let pixels: Vec<u8> = (0..w * h).flat_map(|i| [(i / 5000) as u8; 3]).collect();
    let lossless = lossless(w, h, ColorType::Rgb8, &pixels);
    small(lossless.clone(), 6 << 20).unwrap();
    assert!(matches!(
        small(lossless, 4 << 20),
        Err(Error::LimitExceeded(_))
    ));
}

#[test]
fn a_first_frame_smaller_than_the_animation_leaves_the_rest_empty() {
    let still = lossless(2, 2, ColorType::Rgb8, &[200; 12]);
    let mut frame = vec![1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 9, 0, 0, 0];
    frame.extend(&still[12..]);
    let mut file = b"RIFF\0\0\0\0WEBPVP8X\x0A\0\0\0\x02\0\0\0\x04\0\0\x05\0\0ANMF".to_vec();
    file.extend((frame.len() as u32).to_le_bytes());
    file.extend(frame);
    let out = btrimg::from_bytes(file).png().to_bytes().unwrap();
    let mut r = png::Decoder::new(Cursor::new(out)).read_info().unwrap();
    let mut data = vec![0; r.output_buffer_size().unwrap()];
    r.next_frame(&mut data).unwrap();
    assert_eq!(data.len(), 5 * 6 * 4);
    for (i, p) in data.chunks_exact(4).enumerate() {
        let inside = (2..4).contains(&(i % 5)) && (2..4).contains(&(i / 5));
        assert_eq!(p, if inside { [200, 200, 200, 255] } else { [0; 4] });
    }
}

#[test]
fn lossless_output_keeps_every_pixel() {
    let png = |color: png::ColorType, seed: u32| {
        let mut x = seed;
        let data: Vec<u8> = (0..61 * 43 * color.samples())
            .map(|i| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                ((i / 7) as u8).wrapping_add((x >> 30) as u8)
            })
            .collect();
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, 61, 43);
        encoder.set_color(color);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&data).unwrap();
        writer.finish().unwrap();
        out
    };
    let pixels = |image: &[u8]| {
        let png = btrimg::from_bytes(image).png().to_bytes().unwrap();
        let mut decoder = png::Decoder::new(std::io::Cursor::new(png));
        decoder.set_transformations(png::Transformations::ALPHA);
        let mut reader = decoder.read_info().unwrap();
        let mut out = vec![0; reader.output_buffer_size().unwrap()];
        reader.next_frame(&mut out).unwrap();
        let gray = reader.output_color_type().0 == png::ColorType::GrayscaleAlpha;
        if gray {
            out = out
                .chunks(2)
                .flat_map(|p| [p[0], p[0], p[0], p[1]])
                .collect();
        }
        out
    };
    for color in [
        png::ColorType::Grayscale,
        png::ColorType::GrayscaleAlpha,
        png::ColorType::Rgb,
        png::ColorType::Rgba,
    ] {
        let source = png(color, 5);
        let webp = btrimg::from_bytes(source.clone())
            .webp_lossless()
            .to_bytes()
            .unwrap();
        assert_eq!(&webp[12..16], b"VP8L");
        assert!(pixels(&webp) == pixels(&source), "{color:?}");
    }
    // From a JPEG, it has to be the same as a PNG of it, also after a resize.
    let jpeg = btrimg::from_bytes(png(png::ColorType::Rgb, 9)).jpeg(80);
    let jpeg = jpeg.to_bytes().unwrap();
    for size in [61, 30] {
        let [a, b] = <[_; 2]>::try_from(
            btrimg::from_bytes(jpeg.clone())
                .resize(size, size, btrimg::Fit::Inside)
                .to_bytes_many([
                    btrimg::Output::new().png(),
                    btrimg::Output::new().webp_lossless(),
                ])
                .unwrap(),
        )
        .unwrap();
        assert!(pixels(&a) == pixels(&b));
    }
}
