//! AVIF through the whole pipeline.
#![cfg(feature = "avif")]

use btrimg::{AvifSpeed, Error, Fit, Format, Output};

/// Different in every corner.
fn photo() -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, 90, 60);
    encoder.set_color(png::ColorType::Rgb);
    let mut writer = encoder.write_header().unwrap();
    let data: Vec<u8> = (0..90 * 60)
        .flat_map(|i| [i % 90 * 2 + 20, i / 90 * 3 + 20, 90].map(|v| v as u8))
        .collect();
    writer.write_image_data(&data).unwrap();
    writer.finish().unwrap();
    out
}

fn pixels(image: &[u8]) -> Vec<u8> {
    let png = btrimg::from_bytes(image).png().to_bytes().unwrap();
    let mut reader = png::Decoder::new(std::io::Cursor::new(png))
        .read_info()
        .unwrap();
    let mut out = vec![0; reader.output_buffer_size().unwrap()];
    reader.next_frame(&mut out).unwrap();
    out
}

fn near(a: &[u8], b: &[u8]) {
    let (a, b) = (pixels(a), pixels(b));
    assert_eq!(a.len(), b.len());
    let sum: u64 = a
        .iter()
        .zip(&b)
        .map(|(a, b)| u64::from(a.abs_diff(*b)))
        .sum();
    assert!(sum < 3 * a.len() as u64, "{}", sum / a.len() as u64);
}

#[test]
fn converts_to_and_from_everything() {
    let avif = btrimg::from_bytes(photo())
        .avif(80)
        .avif_speed(AvifSpeed::Fast)
        .to_bytes()
        .unwrap();
    let info = btrimg::from_bytes(avif.clone()).info().unwrap();
    assert_eq!(
        (info.format, info.width, info.height),
        (Format::Avif, 90, 60)
    );
    near(&avif, &photo());
    let outputs = [
        Output::new().jpeg(90),
        Output::new().webp(90),
        Output::new().png(),
        Output::new().avif(80),
    ];
    let run = |source: Vec<u8>| {
        let p = btrimg::from_bytes(source)
            .rotate(90)
            .resize(40, 60, Fit::Fill);
        p.to_bytes_many(outputs).unwrap()
    };
    let jpeg = btrimg::from_bytes(photo()).jpeg(95).to_bytes().unwrap();
    for ((a, b), c) in run(avif).iter().zip(run(photo())).zip(run(jpeg)) {
        near(a, &b);
        near(a, &c);
    }
}

#[test]
fn a_picture_left_unturned_says_how_to_turn_it() {
    // An EXIF block with just an orientation.
    for value in 1..=8u8 {
        let mut chunk = b"eXIfII*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
        chunk.extend([value, 0, 0, 0, 0, 0, 0, 0]);
        let mut crc = flate2::Crc::new();
        crc.update(&chunk);
        chunk.splice(0..0, (chunk.len() as u32 - 4).to_be_bytes());
        chunk.extend(crc.sum().to_be_bytes());
        let mut source = photo();
        source.splice(33..33, chunk);
        let avif = btrimg::from_bytes(source.clone())
            .auto_orient(false)
            .keep_metadata(true)
            .avif(90)
            .avif_speed(AvifSpeed::Fast)
            .to_bytes()
            .unwrap();
        let info = btrimg::from_bytes(avif.clone()).info().unwrap();
        assert_eq!(info.orientation, value);
        near(&avif, &source);
    }
}

#[test]
fn saves_by_extension_and_minds_the_limits() {
    let path = std::env::temp_dir().join(format!("btrimg-{}.avif", std::process::id()));
    btrimg::from_bytes(photo()).save(&path).unwrap();
    let info = btrimg::open(&path).info();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(info.unwrap().format, Format::Avif);
    let p = btrimg::from_bytes(photo()).avif(50).max_memory(100_000);
    assert!(matches!(p.to_bytes(), Err(Error::LimitExceeded(_))));
}
