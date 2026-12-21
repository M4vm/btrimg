//! Colour profiles have to reach the output unchanged, or not at all.
use btrimg::Fit;
use jpeg_encoder::{ColorType, Encoder};
use zune_core::bytestream::ZCursor;
use zune_jpeg::JpegDecoder;

/// Only the header matters here.
fn profile(space: &[u8; 4], len: usize) -> Vec<u8> {
    let mut p: Vec<u8> = (0..len).map(|i| (i * 7 + i / 251) as u8).collect();
    p[..4].copy_from_slice(&(len as u32).to_be_bytes());
    p[16..20].copy_from_slice(space);
    p[36..40].copy_from_slice(b"acsp");
    p
}

fn jpeg(color: ColorType, channels: usize, icc: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = Encoder::new(&mut out, 90);
    encoder.add_icc_profile(icc).unwrap();
    encoder
        .encode(&vec![90; 64 * 48 * channels], 64, 48, color)
        .unwrap();
    out
}

fn png(color: png::ColorType, icc: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut info = png::Info::with_size(64, 48);
    info.color_type = color;
    info.bit_depth = png::BitDepth::Eight;
    info.icc_profile = Some(icc.into());
    let mut writer = png::Encoder::with_info(&mut out, info)
        .unwrap()
        .write_header()
        .unwrap();
    writer
        .write_image_data(&vec![90; 64 * 48 * color.samples()])
        .unwrap();
    writer.finish().unwrap();
    out
}

fn read(data: &[u8]) -> Option<Vec<u8>> {
    if data.starts_with(b"\x89PNG") {
        let reader = png::Decoder::new(std::io::Cursor::new(data))
            .read_info()
            .unwrap();
        reader.info().icc_profile.as_ref().map(|p| p.to_vec())
    } else {
        let mut decoder = JpegDecoder::new(ZCursor::new(data));
        decoder.decode_headers().unwrap();
        decoder.icc_profile()
    }
}

/// The profile after each way through the pipeline, which must all agree.
fn after(src: &[u8], to_png: bool) -> Option<Vec<u8>> {
    let run = |p: btrimg::Pipeline| {
        let p = if to_png { p.png() } else { p.jpeg(80) };
        read(&p.to_bytes().unwrap())
    };
    let plain = run(btrimg::from_bytes(src));
    let resized = run(btrimg::from_bytes(src).resize(20, 20, Fit::Inside));
    let cropped = run(btrimg::from_bytes(src).crop(3, 3, 20, 20));
    assert!(plain == resized && plain == cropped);
    plain
}

#[test]
fn profiles_are_kept() {
    // The second takes several JPEG segments.
    for len in [548, 200_000] {
        let rgb = profile(b"RGB ", len);
        let gray = profile(b"GRAY", len);
        for to_png in [false, true] {
            for src in [
                jpeg(ColorType::Rgb, 3, &rgb),
                png(png::ColorType::Rgb, &rgb),
                png(png::ColorType::Rgba, &rgb),
            ] {
                assert!(after(&src, to_png).as_ref() == Some(&rgb));
            }
            for src in [
                jpeg(ColorType::Luma, 1, &gray),
                png(png::ColorType::Grayscale, &gray),
            ] {
                assert!(after(&src, to_png).as_ref() == Some(&gray));
            }
        }
    }
}

#[test]
fn profiles_that_do_not_fit_are_dropped() {
    let rgb = profile(b"RGB ", 600);
    let mut no_signature = rgb.clone();
    no_signature[36] = 0;
    let mut cut_short = rgb.clone();
    cut_short[..4].copy_from_slice(&601u32.to_be_bytes());
    for to_png in [false, true] {
        for bad in [&no_signature, &cut_short, &rgb[..100].to_vec()] {
            assert_eq!(after(&jpeg(ColorType::Rgb, 3, bad), to_png), None);
            assert_eq!(after(&png(png::ColorType::Rgb, bad), to_png), None);
        }
        // The pixels come out as RGB.
        let cmyk = jpeg(ColorType::Cmyk, 4, &profile(b"CMYK", 600));
        assert_eq!(after(&cmyk, to_png), None);
        assert_eq!(after(&jpeg(ColorType::Luma, 1, &rgb), to_png), None);
        // Compresses to a few kilobytes.
        let huge = [rgb.clone(), vec![0; 5 << 20]].concat();
        let src = png(png::ColorType::Rgb, &huge);
        assert!(src.len() < 100_000);
        assert_eq!(after(&src, to_png), None);
    }
}

#[test]
fn damaged_profile_chunks_do_not_stop_the_image() {
    let src = png(png::ColorType::Rgb, &profile(b"RGB ", 600));
    let at = src.windows(4).position(|w| w == b"iCCP").unwrap();
    // The name, the compression method, and the compressed data.
    for (i, by) in [(4, 0xFF), (6, 1), (12, 0xFF), (100, 0xFF)] {
        let mut bad = src.clone();
        bad[at + i] ^= by;
        // The decoder may refuse the wrong checksum, but must not panic.
        let _ = btrimg::from_bytes(bad).png().to_bytes();
    }
}
