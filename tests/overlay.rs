//! Pictures on top of others.
use btrimg::{Error, Fit, Output, Overlay, Position};

fn png(color: png::ColorType, w: u32, h: u32, pixel: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, w, h);
    encoder.set_color(color);
    let mut writer = encoder.write_header().unwrap();
    writer
        .write_image_data(&pixel.repeat((w * h) as usize))
        .unwrap();
    writer.finish().unwrap();
    out
}

/// Width, channels and pixels of any output.
fn decode(data: Vec<u8>) -> (usize, usize, Vec<u8>) {
    let data = btrimg::from_bytes(data).png().to_bytes().unwrap();
    let mut reader = png::Decoder::new(std::io::Cursor::new(data))
        .read_info()
        .unwrap();
    let mut out = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut out).unwrap();
    (info.width as usize, info.color_type.samples(), out)
}

fn at((width, channels, data): &(usize, usize, Vec<u8>), x: usize, y: usize) -> &[u8] {
    &data[(y * width + x) * channels..][..*channels]
}

fn near(a: &[u8], b: &[u8], by: u8) {
    assert!(
        a.iter().zip(b).all(|(a, b)| a.abs_diff(*b) <= by),
        "{a:?} {b:?}"
    );
}

#[test]
fn a_logo_lands_in_its_corner_in_every_format() {
    let blue = png(png::ColorType::Rgb, 200, 120, &[20, 40, 200]);
    let jpeg = btrimg::from_bytes(blue.clone())
        .jpeg(90)
        .to_bytes()
        .unwrap();
    for source in [blue, jpeg] {
        let logo = btrimg::from_bytes(png(png::ColorType::Rgba, 64, 64, &[250, 200, 10, 255]))
            .resize(32, 32, Fit::Fill);
        let logo = Overlay::new(logo)
            .position(Position::BottomRight)
            // On the edges of blocks, so that nothing spreads out of it.
            .margin(16, 16);
        let images = btrimg::from_bytes(source)
            .resize(160, 96, Fit::Fill)
            .overlay(logo)
            .to_bytes_many([
                Output::new().png(),
                Output::new().jpeg(85),
                Output::new().webp(85),
            ])
            .unwrap();
        for image in images {
            let image = decode(image);
            near(at(&image, 128, 64), &[250, 200, 10], 6);
            near(at(&image, 60, 64), &[20, 40, 200], 6);
            near(at(&image, 157, 92), &[20, 40, 200], 14);
        }
    }
}

#[test]
fn a_share_follows_each_size() {
    let source = png(png::ColorType::Rgb, 400, 200, &[0; 3]);
    let mark = Overlay::new(btrimg::from_bytes(png(
        png::ColorType::Grayscale,
        10,
        10,
        &[255],
    )))
    .share(0.5)
    .position(Position::TopLeft);
    let images = btrimg::from_bytes(source)
        .png()
        .overlay(mark)
        .to_bytes_many([Output::new(), Output::new().resize(100, 50, Fit::Fill)])
        .unwrap();
    for (image, side) in images.into_iter().zip([100, 25]) {
        let image = decode(image);
        let white = image.2.iter().filter(|&&v| v == 255).count();
        assert_eq!(white, side * side * 3);
    }
}

#[test]
fn the_overlay_takes_on_the_colours_of_the_picture() {
    // Display P3, through a chunk that becomes a profile.
    let mut source = png(png::ColorType::Rgb, 30, 30, &[0; 3]);
    let mut chunk = b"cICP\x0c\x0d\0\x01".to_vec();
    let mut crc = flate2::Crc::new();
    crc.update(&chunk);
    chunk.splice(0..0, 4u32.to_be_bytes());
    chunk.extend(crc.sum().to_be_bytes());
    source.splice(33..33, chunk);
    let red = Overlay::new(btrimg::from_bytes(png(
        png::ColorType::Rgb,
        10,
        10,
        &[255, 0, 0],
    )));
    let out = btrimg::from_bytes(source).overlay(red).to_bytes().unwrap();
    // This is what the red of sRGB is in P3.
    near(at(&decode(out.clone()), 15, 15), &[234, 51, 35], 1);
    let back = btrimg::from_bytes(out).to_srgb(true).to_bytes().unwrap();
    near(at(&decode(back), 15, 15), &[255, 0, 0], 3);
}

#[test]
fn wrong_settings_and_limits_are_errors() {
    let small = || btrimg::from_bytes(png(png::ColorType::Rgb, 9, 9, &[1; 3]));
    let fails = |overlay: Overlay| small().overlay(overlay).to_bytes().unwrap_err();
    for bad in [f32::NAN, -0.1, 1.1] {
        assert!(matches!(
            fails(Overlay::new(small()).opacity(bad)),
            Error::InvalidArgument(_)
        ));
        assert!(matches!(
            fails(Overlay::new(small()).share(bad)),
            Error::InvalidArgument(_)
        ));
    }
    assert!(matches!(
        fails(Overlay::new(small().rotate(1))),
        Error::InvalidArgument(_)
    ));
    assert!(matches!(
        fails(Overlay::new(btrimg::from_bytes(vec![1; 50]))),
        Error::Decode(_)
    ));
    let large = btrimg::from_bytes(png(png::ColorType::Rgb, 900, 900, &[1; 3]));
    let limited = small().max_memory(1 << 20).overlay(Overlay::new(large));
    assert!(matches!(limited.to_bytes(), Err(Error::LimitExceeded(_))));
}

#[test]
fn a_logo_beside_the_picture_changes_nothing() {
    let below = png(png::ColorType::Rgb, 30, 20, &[10, 20, 30]);
    let plain = btrimg::from_bytes(below.clone()).png().to_bytes().unwrap();
    for margin in [
        (30, 0),
        (500, 0),
        (-8, 0),
        (-500, 0),
        (0, 20),
        (0, -8),
        (i32::MAX, i32::MIN),
    ] {
        let logo = png(png::ColorType::Rgb, 8, 8, &[255, 0, 0]);
        let logo = Overlay::new(btrimg::from_bytes(logo))
            .position(Position::TopLeft)
            .margin(margin.0, margin.1);
        let p = btrimg::from_bytes(below.clone()).overlay(logo).png();
        assert!(p.to_bytes().unwrap() == plain, "{margin:?}");
    }
}
