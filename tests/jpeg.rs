use btrimg::{Error, Fit};
use jpeg_encoder::{ColorType, Encoder};
use zune_core::bytestream::ZCursor;
use zune_jpeg::JpegDecoder;

/// A smooth gradient, so JPEG loss stays small.
fn sample(w: usize, h: usize, color: ColorType, progressive: bool) -> Vec<u8> {
    let gray = matches!(color, ColorType::Luma);
    let mut px = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let (r, g) = ((x * 255 / w) as u8, (y * 255 / h) as u8);
            if gray {
                px.push(r);
            } else {
                px.extend([r, g, 128]);
            }
        }
    }
    let mut out = Vec::new();
    let mut enc = Encoder::new(&mut out, 95);
    enc.set_progressive(progressive);
    enc.encode(&px, w as u16, h as u16, color).unwrap();
    out
}

fn decode(jpeg: &[u8]) -> (usize, usize, Vec<u8>) {
    let mut d = JpegDecoder::new(ZCursor::new(jpeg));
    let px = d.decode().unwrap();
    let (w, h) = d.dimensions().unwrap();
    (w, h, px)
}

fn assert_gradient(jpeg: &[u8], w: usize, h: usize) {
    let (gw, gh, px) = decode(jpeg);
    assert_eq!((gw, gh), (w, h));
    for y in 0..h {
        for x in 0..w {
            let p = &px[(y * w + x) * 3..][..3];
            let want = [
                (x as f64 + 0.5) * 255.0 / w as f64,
                (y as f64 + 0.5) * 255.0 / h as f64,
                128.0,
            ];
            for (g, e) in p.iter().zip(want) {
                assert!(
                    (f64::from(*g) - e).abs() < 12.0,
                    "({x},{y}): {p:?}, wanted {want:?}"
                );
            }
        }
    }
}

#[test]
fn resizes_baseline_and_progressive() {
    for progressive in [false, true] {
        let src = sample(301, 203, ColorType::Rgb, progressive);
        for (w, h) in [(77, 50), (301, 203), (300, 17), (400, 333)] {
            let out = btrimg::from_bytes(&src[..])
                .resize(w, h, Fit::Fill)
                .jpeg(95)
                .to_bytes()
                .unwrap();
            assert_gradient(&out, w as usize, h as usize);
        }
    }
}

#[test]
fn handles_grayscale_and_tiny_images() {
    let out = btrimg::from_bytes(sample(100, 60, ColorType::Luma, false))
        .resize(50, 50, Fit::Inside)
        .to_bytes()
        .unwrap();
    let (w, h, _) = decode(&out);
    assert_eq!((w, h), (50, 30));
    let out = btrimg::from_bytes(sample(1, 1, ColorType::Rgb, false))
        .resize(9, 5, Fit::Fill)
        .to_bytes()
        .unwrap();
    let (w, h, _) = decode(&out);
    assert_eq!((w, h), (9, 5));
}

#[test]
fn file_and_memory_inputs_agree_and_failed_saves_leave_nothing() {
    let dir = std::env::temp_dir().join(format!("btrimg-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // Larger than the reader's buffer.
    let src = sample(3000, 2000, ColorType::Rgb, false);
    assert!(src.len() > 128 * 1024);
    std::fs::write(dir.join("in.jpg"), &src).unwrap();
    btrimg::open(dir.join("in.jpg"))
        .resize(200, 200, Fit::Inside)
        .save(dir.join("out.jpg"))
        .unwrap();
    let from_memory = btrimg::from_bytes(&src[..])
        .resize(200, 200, Fit::Inside)
        .to_bytes()
        .unwrap();
    assert_eq!(std::fs::read(dir.join("out.jpg")).unwrap(), from_memory);

    std::fs::write(dir.join("bad.jpg"), &src[..src.len() / 2]).unwrap();
    let err = btrimg::open(dir.join("bad.jpg"))
        .resize(200, 200, Fit::Inside)
        .save(dir.join("out.jpg"));
    assert!(matches!(err, Err(Error::Decode(_))), "{err:?}");
    // The earlier result is untouched and no temporary file remains.
    assert_eq!(std::fs::read(dir.join("out.jpg")).unwrap(), from_memory);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 3);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn bad_input_is_an_error_not_a_panic() {
    let src = sample(120, 90, ColorType::Rgb, false);
    for cut in 0..src.len() {
        // Very late cuts may only lose the end marker, so success is allowed.
        let _ = btrimg::from_bytes(&src[..cut])
            .resize(30, 30, Fit::Fill)
            .to_bytes();
    }
    let mut x = 7u32;
    for _ in 0..500 {
        let mut bad = src.clone();
        for _ in 0..4 {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            let i = (x >> 8) as usize % bad.len();
            bad[i] = x as u8;
        }
        let _ = btrimg::from_bytes(bad).resize(30, 30, Fit::Fill).to_bytes();
    }
    let half = btrimg::from_bytes(&src[..src.len() / 2]).to_bytes();
    assert!(matches!(half, Err(Error::Decode(_))));
    let quality = btrimg::from_bytes(&src[..]).jpeg(0).to_bytes();
    assert!(matches!(quality, Err(Error::InvalidArgument(_))));
    let size = btrimg::from_bytes(&src[..])
        .resize(0, 5, Fit::Fill)
        .to_bytes();
    assert!(matches!(size, Err(Error::InvalidArgument(_))));
}

/// Brightness, blue and red all change smoothly, so a colour plane that is
/// shifted or scaled wrongly shows up.
fn colour_ramp(w: usize, h: usize, sampling: jpeg_encoder::SamplingFactor) -> Vec<u8> {
    let px: Vec<u8> = (0..h)
        .flat_map(|y| {
            (0..w).flat_map(move |x| ramp((x as f64 + 0.5) / w as f64, (y as f64 + 0.5) / h as f64))
        })
        .map(|v| v.round() as u8)
        .collect();
    let mut out = Vec::new();
    let mut enc = Encoder::new(&mut out, 97);
    enc.set_sampling_factor(sampling);
    enc.set_chroma_subsampling_method(jpeg_encoder::ChromaSubsamplingMethod::Average);
    enc.encode(&px, w as u16, h as u16, ColorType::Rgb).unwrap();
    out
}

fn ramp(x: f64, y: f64) -> [f64; 3] {
    [40.0 + 170.0 * x, 40.0 + 170.0 * y, 210.0 - 170.0 * x]
}

#[test]
fn every_colour_layout_resizes_in_place() {
    use jpeg_encoder::SamplingFactor::*;
    for sampling in [F_1_1, F_2_1, F_1_2, F_2_2, F_4_1, F_4_2, F_1_4, F_2_4] {
        for (sw, sh) in [(320, 240), (333, 219)] {
            let src = colour_ramp(sw, sh, sampling);
            for (w, h) in [(160, 120), (77, 51), (33, 200), (331, 218), (401, 303)] {
                // Quality 85 stores colour at half size and 95 at full size.
                for quality in [85, 95] {
                    let out = btrimg::from_bytes(&src[..])
                        .resize(w, h, Fit::Fill)
                        .jpeg(quality);
                    let (gw, gh, px) = decode(&out.to_bytes().unwrap());
                    assert_eq!((gw, gh), (w as usize, h as usize));
                    for y in 0..gh {
                        for x in 0..gw {
                            let want =
                                ramp((x as f64 + 0.5) / gw as f64, (y as f64 + 0.5) / gh as f64);
                            for (g, e) in px[(y * gw + x) * 3..].iter().zip(want) {
                                assert!(
                                    (f64::from(*g) - e).abs() < 14.0,
                                    "{sampling:?} {sw}x{sh}->{w}x{h} q{quality} at {x},{y}: {g} vs {e}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_crop_never_shows_what_was_cut_off() {
    // Black, except for a white middle that lines up with the JPEG blocks.
    let px: Vec<u8> = (0..128 * 128)
        .flat_map(|i| {
            [if (32..96).contains(&(i % 128)) && (32..96).contains(&(i / 128)) {
                255
            } else {
                0
            }; 3]
        })
        .collect();
    for quality in [80, 95] {
        let mut src = Vec::new();
        Encoder::new(&mut src, quality)
            .encode(&px, 128, 128, ColorType::Rgb)
            .unwrap();
        for (w, h) in [(10, 10), (63, 40), (64, 64), (200, 130)] {
            let out = btrimg::from_bytes(&src[..])
                .crop(32, 32, 64, 64)
                .resize(w, h, Fit::Fill)
                .jpeg(quality);
            let (_, _, px) = decode(&out.to_bytes().unwrap());
            assert!(
                px.iter().all(|&v| v > 250),
                "q{quality} {w}x{h}: {:?}",
                px.iter().min()
            );
        }
    }
}

/// Shrinking while decoding must not move or darken anything.
#[test]
fn fast_shrink_stays_close_to_the_exact_resize() {
    let (w, h) = (1203usize, 901usize);
    let mut rgb = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let (x, y) = (x as f64, y as f64);
            let wave = |a: f64, b: f64| (128.0 + 100.0 * (x / a + y / b).sin()) as u8;
            rgb.extend([wave(30.0, 50.0), wave(-45.0, 25.0), wave(60.0, -35.0)]);
        }
    }
    let mut src = Vec::new();
    let mut encoder = Encoder::new(&mut src, 95);
    encoder.set_sampling_factor(jpeg_encoder::SamplingFactor::F_2_2);
    encoder
        .encode(&rgb, w as u16, h as u16, ColorType::Rgb)
        .unwrap();
    for width in [40, 75, 150, 300] {
        for crop in [None, Some((101, 53, 803, 605))] {
            let make = |fast| {
                let mut p = btrimg::from_bytes(&src[..]).fast_shrink(fast);
                if let Some((x, y, w, h)) = crop {
                    p = p.crop(x, y, w, h);
                }
                let png = p.resize(width, 1000, Fit::Inside).png().to_bytes().unwrap();
                let mut reader = png::Decoder::new(std::io::Cursor::new(png))
                    .read_info()
                    .unwrap();
                let mut out = vec![0; reader.output_buffer_size().unwrap()];
                reader.next_frame(&mut out).unwrap();
                out
            };
            let (fast, exact) = (make(true), make(false));
            assert_eq!(fast.len(), exact.len());
            // The outermost blocks can hang over the edge, which blurs it a little.
            let (w, h) = (width as usize, fast.len() / 3 / width as usize);
            for (i, (a, b)) in fast.iter().zip(&exact).enumerate() {
                let (x, y) = (i / 3 % w, i / 3 / w);
                let inside = (2..w - 2).contains(&x) && (2..h - 2).contains(&y);
                let limit = if inside { 4 } else { 8 };
                assert!(
                    a.abs_diff(*b) <= limit,
                    "{width} {crop:?} at {x},{y}: {a} vs {b}"
                );
            }
        }
    }
}
