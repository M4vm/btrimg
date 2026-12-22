//! Rotating, flipping and borders.

use std::io::Cursor;

use btrimg::{Error, Fit, Output, Pipeline};
use png::ColorType;

/// Width, height, channels and pixels.
type Image = (usize, usize, usize, Vec<u8>);

fn write(w: usize, h: usize, color: ColorType, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut e = png::Encoder::new(&mut out, w as u32, h as u32);
    e.set_color(color);
    e.write_header().unwrap().write_image_data(data).unwrap();
    out
}

fn read(png: Vec<u8>) -> Image {
    let mut r = png::Decoder::new(Cursor::new(png)).read_info().unwrap();
    let mut data = vec![0; r.output_buffer_size().unwrap()];
    let i = r.next_frame(&mut data).unwrap();
    let size = (i.width as usize, i.height as usize);
    (size.0, size.1, i.color_type.samples(), data)
}

fn run(p: Pipeline) -> Image {
    read(p.png().to_bytes().unwrap())
}

/// `1 2 3 / 4 5 6`
fn numbers() -> Pipeline {
    btrimg::from_bytes(write(3, 2, ColorType::Grayscale, &[1, 2, 3, 4, 5, 6]))
}

fn is(p: Pipeline, w: usize, h: usize, data: &[u8]) {
    assert_eq!(run(p), (w, h, 1, data.to_vec()));
}

#[test]
fn turns_and_flips() {
    is(numbers().rotate(90), 2, 3, &[4, 1, 5, 2, 6, 3]);
    is(numbers().rotate(180), 3, 2, &[6, 5, 4, 3, 2, 1]);
    is(numbers().rotate(270), 2, 3, &[3, 6, 2, 5, 1, 4]);
    is(numbers().rotate(-90), 2, 3, &[3, 6, 2, 5, 1, 4]);
    is(numbers().rotate(720), 3, 2, &[1, 2, 3, 4, 5, 6]);
    is(numbers().flip_horizontal(), 3, 2, &[3, 2, 1, 6, 5, 4]);
    is(numbers().flip_vertical(), 3, 2, &[4, 5, 6, 1, 2, 3]);
}

#[test]
fn several_turns_add_up_in_order() {
    // The same as saving in between.
    let steps: [fn(Pipeline) -> Pipeline; 5] = [
        |p| p.rotate(90),
        |p| p.rotate(180),
        |p| p.rotate(270),
        |p| p.flip_horizontal(),
        |p| p.flip_vertical(),
    ];
    for a in steps {
        for b in steps {
            for c in steps {
                let first = a(numbers()).png().to_bytes().unwrap();
                let second = b(btrimg::from_bytes(first)).png().to_bytes().unwrap();
                let one_by_one = run(c(btrimg::from_bytes(second)));
                assert_eq!(run(c(b(a(numbers())))), one_by_one);
            }
        }
    }
}

/// A JPEG of four coloured quarters with this EXIF orientation.
fn photo(orientation: u8) -> Vec<u8> {
    let colours = [[250, 20, 20], [20, 200, 20], [20, 20, 250], [240, 240, 240]];
    let data: Vec<u8> = (0..96 * 64)
        .flat_map(|i| colours[usize::from(i % 96 >= 48) + usize::from(i / 96 >= 32) * 2])
        .collect();
    let mut out = Vec::new();
    let mut e = jpeg_encoder::Encoder::new(&mut out, 95);
    let mut exif = b"Exif\0\0II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
    exif.extend([orientation, 0, 0, 0, 0, 0, 0, 0]);
    e.add_app_segment(1, exif).unwrap();
    e.encode(&data, 96, 64, jpeg_encoder::ColorType::Rgb)
        .unwrap();
    out
}

fn close(a: &Image, b: &Image) {
    assert_eq!((a.0, a.1, a.2), (b.0, b.1, b.2));
    let far = a.3.iter().zip(&b.3).filter(|(a, b)| a.abs_diff(**b) > 3);
    assert_eq!(far.count(), 0);
}

#[test]
fn comes_after_exif_and_before_crop_and_resize() {
    for orientation in 1..=8 {
        let src = photo(orientation);
        let upright = btrimg::from_bytes(&src[..]).png().to_bytes().unwrap();
        for degrees in [0, 90, 180, 270] {
            let turn = |src: &[u8]| btrimg::from_bytes(src).rotate(degrees).flip_vertical();
            let turned = turn(&upright).png().to_bytes().unwrap();
            let steps = |p: Pipeline| p.crop(8, 0, 40, 56).resize(20, 28, Fit::Fill);
            close(
                &run(steps(turn(&src))),
                &run(steps(btrimg::from_bytes(turned))),
            );
        }
        // What the input is like does not change.
        let info = btrimg::from_bytes(&src[..]).info().unwrap();
        let turned = btrimg::from_bytes(&src[..]).rotate(90).info().unwrap();
        assert_eq!(info, turned);
    }
}

#[test]
fn borders_go_around_the_picture() {
    let p = numbers().background([9; 3]).pad(1, 2, 0, 1);
    #[rustfmt::skip]
    is(p, 6, 3, &[
        9, 9, 9, 9, 9, 9,
        9, 1, 2, 3, 9, 9,
        9, 4, 5, 6, 9, 9,
    ]);
    // They come last, so the top is that of the turned picture.
    let p = numbers().background([9; 3]).pad(1, 0, 0, 0).rotate(90);
    is(p, 2, 4, &[9, 9, 4, 1, 5, 2, 6, 3]);

    // A gray picture gets colours if the border needs them.
    let (w, h, channels, data) = run(numbers().background([200, 0, 7]).pad(0, 1, 0, 0));
    assert_eq!((w, h, channels), (4, 2, 3));
    assert_eq!(data[..12], [1, 1, 1, 2, 2, 2, 3, 3, 3, 200, 0, 7]);
}

#[test]
fn borders_are_transparent_where_that_is_possible() {
    let src = write(1, 1, ColorType::Rgba, &[50, 60, 70, 255]);
    let p = || btrimg::from_bytes(&src[..]).background([0, 0, 255]);
    let (.., data) = run(p().pad(0, 1, 0, 0));
    assert_eq!(data, [50, 60, 70, 255, 0, 0, 0, 0]);
    let jpeg = p().pad(0, 31, 0, 0).jpeg(95).to_bytes().unwrap();
    let (w, _, channels, data) = run(btrimg::from_bytes(jpeg));
    assert_eq!((w, channels), (32, 3));
    assert!(data[31 * 3] < 9 && data[31 * 3 + 2] > 245);
}

#[test]
fn pad_fills_up_to_the_exact_size() {
    let src = write(4, 2, ColorType::Grayscale, &[100; 8]);
    let p = || btrimg::from_bytes(&src[..]).background([0; 3]);
    let count = |i: &Image| i.3.iter().filter(|&&v| v == 100).count();
    let out = run(p().resize(8, 9, Fit::Pad));
    assert_eq!((out.0, out.1, count(&out)), (8, 9, 8 * 4));
    // Two rows above and three below.
    assert!(out.3[..16].iter().all(|&v| v == 0) && out.3[16] == 100);
    // It is never enlarged with this, but the size stays.
    let out = run(p().resize(8, 9, Fit::Pad).enlarge(false));
    assert_eq!((out.0, out.1, count(&out)), (8, 9, 8));
    // Turned, and with a border around it all.
    let out = run(p().rotate(90).resize(10, 8, Fit::Pad).pad(1, 1, 1, 1));
    assert_eq!((out.0, out.1, count(&out)), (12, 10, 4 * 8));
    // Nothing to fill.
    let out = run(p().resize(2, 1, Fit::Pad));
    assert_eq!((out.0, out.1, count(&out)), (2, 1, 2));
}

#[test]
fn jpeg_colours_stay_in_place_next_to_borders() {
    // Odd borders would split pairs of colour samples.
    let src = photo(1);
    let turned = btrimg::from_bytes(&src[..]).background([250, 250, 0]);
    let outputs = [
        Output::new().resize(48, 41, Fit::Pad),
        Output::new().resize(33, 48, Fit::Pad),
        Output::new().resize(48, 48, Fit::Pad).webp(90),
    ];
    let images = turned.pad(3, 3, 3, 3).jpeg(90).to_bytes_many(outputs);
    for (image, (w, h)) in images
        .unwrap()
        .into_iter()
        .zip([(48, 41), (33, 48), (48, 48)])
    {
        let (iw, ih, _, data) = run(btrimg::from_bytes(image));
        assert_eq!((iw, ih), (w + 6, h + 6));
        let near = |x: usize, y: usize, colour: [u8; 3]| {
            let p = &data[(y * iw + x) * 3..][..3];
            assert!(
                p.iter().zip(colour).all(|(a, b)| a.abs_diff(b) < 25),
                "{p:?}"
            );
        };
        near(1, 1, [250, 250, 0]);
        near(iw / 4 + 1, ih / 2 - 5, [250, 20, 20]);
        near(iw / 4 + 1, ih / 2 + 5, [20, 20, 250]);
        near(iw * 3 / 4 - 1, ih / 2 - 5, [20, 200, 20]);
        near(iw - 2, ih - 2, [250, 250, 0]);
    }
}

#[test]
fn impossible_requests_are_errors() {
    for p in [
        numbers().rotate(45),
        numbers().rotate(1).rotate(90),
        numbers().pad(0, 65533, 0, 0),
        numbers().pad(u32::MAX, 0, u32::MAX, 0),
        numbers().resize(65535, 5, Fit::Pad).pad(0, 1, 0, 0),
        numbers().rotate(90).crop(0, 0, 3, 2),
    ] {
        let result = p.png().to_bytes();
        assert!(matches!(result, Err(Error::InvalidArgument(_))));
    }
    // Turning needs the whole output.
    let large = write(2000, 2000, ColorType::Grayscale, &vec![0; 4_000_000]);
    let p = |degrees| {
        btrimg::from_bytes(&large[..])
            .rotate(degrees)
            .max_memory(1 << 20)
            .png()
            .to_bytes()
    };
    assert!(p(0).is_ok());
    assert!(matches!(p(90), Err(Error::LimitExceeded(_))));
}
