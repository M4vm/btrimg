//! Blur, sharpen and grayscale through the whole pipeline.
use btrimg::{Error, Fit, Output};

fn photo(color: png::ColorType) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, 160, 96);
    encoder.set_color(color);
    let mut writer = encoder.write_header().unwrap();
    let n = color.samples();
    let data: Vec<u8> = (0..160 * 96)
        .flat_map(|i| {
            let (x, y) = (i % 160, i / 160);
            let v = [
                x + 40,
                y * 2 + 20,
                if (x / 16 + y / 16) % 2 == 0 { 60 } else { 180 },
                255,
            ];
            v[..n].to_vec()
        })
        .map(|v| v as u8)
        .collect();
    writer.write_image_data(&data).unwrap();
    writer.finish().unwrap();
    out
}

fn decode(data: &[u8]) -> (png::ColorType, Vec<u8>) {
    let data = btrimg::from_bytes(data).png().to_bytes().unwrap();
    let mut reader = png::Decoder::new(std::io::Cursor::new(data))
        .read_info()
        .unwrap();
    let mut out = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut out).unwrap();
    (info.color_type, out)
}

fn mean_difference(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sum: u64 = a
        .iter()
        .zip(b)
        .map(|(a, b)| u64::from(a.abs_diff(*b)))
        .sum();
    sum as f64 / a.len() as f64
}

#[test]
fn jpeg_and_png_input_give_nearly_the_same() {
    let png = photo(png::ColorType::Rgb);
    let jpeg = btrimg::from_bytes(png.clone()).jpeg(98).to_bytes().unwrap();
    let steps: [fn(btrimg::Pipeline) -> btrimg::Pipeline; 4] = [
        |p| p.blur(1.5),
        |p| p.sharpen(1.0, 0.8),
        |p| p.grayscale(true),
        |p| p.grayscale(true).blur(3.0).sharpen(0.7, 0.5).rotate(90),
    ];
    for step in steps {
        for quality in [80, 95] {
            let run = |data: &[u8]| {
                let p = btrimg::from_bytes(data).resize(80, 48, Fit::Fill);
                decode(&step(p).jpeg(quality).to_bytes().unwrap())
            };
            let (a, b) = (run(&png), run(&jpeg));
            assert_eq!(a.0, b.0);
            let far = mean_difference(&a.1, &b.1);
            assert!(far < 2.0, "{far}");
        }
    }
}

#[test]
fn grayscale_reaches_every_format() {
    for color in [png::ColorType::Rgb, png::ColorType::Rgba] {
        let images = btrimg::from_bytes(photo(color))
            .grayscale(true)
            .to_bytes_many([
                Output::new().png(),
                Output::new().jpeg(95),
                Output::new().webp(95),
                Output::new().png16(),
            ])
            .unwrap();
        let expected = decode(&images[1]).1;
        assert_eq!(expected.len(), 160 * 96);
        for (image, by) in images.iter().zip([2.0, 0.1, 3.0, 2.0]) {
            let (color, data) = decode(image);
            let n = color.samples();
            let gray: Vec<u8> = data.chunks_exact(n).map(|p| p[0]).collect();
            let far = mean_difference(&gray, &expected);
            assert!(far < by, "{color:?} {far}");
        }
    }
}

#[test]
fn an_rgb_profile_becomes_a_gray_one() {
    // Display P3.
    let mut chunk = b"cICP\x0c\x0d\0\x01".to_vec();
    let mut crc = flate2::Crc::new();
    crc.update(&chunk);
    chunk.splice(0..0, 4u32.to_be_bytes());
    chunk.extend(crc.sum().to_be_bytes());
    let mut source = photo(png::ColorType::Rgb);
    source.splice(33..33, chunk);
    let image = btrimg::from_bytes(source)
        .grayscale(true)
        .to_bytes()
        .unwrap();
    let reader = png::Decoder::new(std::io::Cursor::new(image))
        .read_info()
        .unwrap();
    let profile = reader.info().icc_profile.as_ref().unwrap();
    assert_eq!(profile[16..20], *b"GRAY");
}

#[test]
fn wrong_numbers_are_errors() {
    let start = || btrimg::from_bytes(photo(png::ColorType::Rgb));
    for bad in [f32::NAN, 0.0, -1.0, 101.0, f32::INFINITY] {
        for p in [start().blur(bad), start().sharpen(bad, 1.0)] {
            assert!(matches!(p.to_bytes(), Err(Error::InvalidArgument(_))));
        }
    }
    for bad in [f32::NAN, -1.0, 11.0] {
        let p = start().sharpen(1.0, bad);
        assert!(matches!(p.to_bytes(), Err(Error::InvalidArgument(_))));
    }
    let p = start().blur(100.0).max_memory(1 << 20);
    assert!(matches!(p.to_bytes(), Err(Error::LimitExceeded(_))));
}
