//! PNG output with 16 bits or a palette.
use btrimg::{Error, Fit, Output, Overlay};
use png::{BitDepth, ColorType};

fn write(color: ColorType, depth: BitDepth, w: u32, h: u32, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, w, h);
    encoder.set_color(color);
    encoder.set_depth(depth);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(data).unwrap();
    writer.finish().unwrap();
    out
}

struct Read {
    color: ColorType,
    depth: BitDepth,
    /// As stored, or expanded from a palette.
    data: Vec<u8>,
    transparent: usize,
}

fn read(data: &[u8]) -> Read {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(data));
    let header = decoder.read_header_info().unwrap();
    let (color, depth) = (header.color_type, header.bit_depth);
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder.read_info().unwrap();
    let transparent = reader.info().trns.as_ref().map_or(0, |t| t.len());
    let mut data = vec![0; reader.output_buffer_size().unwrap()];
    reader.next_frame(&mut data).unwrap();
    Read {
        color,
        depth,
        data,
        transparent,
    }
}

fn noise(len: usize) -> Vec<u8> {
    let mut x = 1u32;
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (x >> 24) as u8
        })
        .collect()
}

fn values(data: &[u8]) -> Vec<u16> {
    let pairs = data.as_chunks().0.iter();
    pairs.map(|&b| u16::from_be_bytes(b)).collect()
}

const TYPES: [ColorType; 4] = [
    ColorType::Grayscale,
    ColorType::GrayscaleAlpha,
    ColorType::Rgb,
    ColorType::Rgba,
];

#[test]
fn sixteen_bits_pass_through_unchanged() {
    for color in TYPES {
        let bytes = color.samples() * 2;
        let data = noise(31 * 17 * bytes);
        let source = write(color, BitDepth::Sixteen, 31, 17, &data);
        let out = btrimg::from_bytes(source.clone()).png16().to_bytes();
        let out = read(&out.unwrap());
        assert_eq!((out.color, out.depth), (color, BitDepth::Sixteen));
        assert!(out.data == data);

        let turned = btrimg::from_bytes(source)
            .rotate(180)
            .crop(1, 2, 20, 10)
            .png16()
            .to_bytes()
            .unwrap();
        let turned = read(&turned).data;
        for (i, pixel) in turned.chunks_exact(bytes).enumerate() {
            let (x, y) = (30 - (i % 20 + 1), 16 - (i / 20 + 2));
            assert_eq!(pixel, &data[(y * 31 + x) * bytes..][..bytes]);
        }
    }
}

#[test]
fn resizing_keeps_more_than_eight_bits() {
    // A slope of 3 per pixel, far finer than a step of 8 bits.
    for color in TYPES {
        let n = color.samples();
        let alpha = matches!(color, ColorType::GrayscaleAlpha | ColorType::Rgba);
        let data: Vec<u8> = (0..40)
            .flat_map(|_| 0..400u16)
            .flat_map(|x| (0..n).map(move |c| (x, c)))
            .flat_map(|(x, c)| {
                let v = if alpha && c == n - 1 {
                    65535
                } else {
                    20000 + x * 3
                };
                v.to_be_bytes()
            })
            .collect();
        let out = btrimg::from_bytes(write(color, BitDepth::Sixteen, 400, 40, &data))
            .resize(200, 20, Fit::Fill)
            .png16()
            .to_bytes()
            .unwrap();
        let out = values(&read(&out).data);
        assert_eq!(out.len(), 200 * 20 * n);
        for (i, pixel) in out.chunks_exact(n).enumerate() {
            let x = i % 200;
            // The edges have no neighbours on one side.
            if (6..194).contains(&x) {
                let expected = 20000 + x as u16 * 6 + 1;
                assert!(pixel[0].abs_diff(expected) <= 1, "{x}: {}", pixel[0]);
            }
            assert!(!alpha || pixel[n - 1] == 65535);
        }
    }
}

#[test]
fn both_depths_from_one_decode_agree() {
    for color in TYPES {
        let data = noise(64 * 48 * color.samples() * 2);
        let source = write(color, BitDepth::Sixteen, 64, 48, &data);
        let dot = || {
            let red = write(
                ColorType::Rgb,
                BitDepth::Eight,
                5,
                5,
                &[200, 9, 9].repeat(25),
            );
            Overlay::new(btrimg::from_bytes(red)).opacity(0.5)
        };
        let run = |outputs: &[Output]| {
            btrimg::from_bytes(source.clone())
                .resize(40, 30, Fit::Pad)
                .pad(1, 2, 3, 4)
                .background([10, 200, 30])
                .overlay(dot())
                .to_bytes_many(outputs.iter().copied())
                .unwrap()
        };
        let both = run(&[
            Output::new().png16(),
            Output::new().png(),
            Output::new().jpeg(90),
            Output::new().webp(90),
            Output::new().png_palette(200),
        ]);
        let deep = read(&both[0]);
        assert_eq!(deep.depth, BitDepth::Sixteen);
        let usual = read(&both[1]);
        assert_eq!(usual.depth, BitDepth::Eight);
        let narrow = values(&deep.data);
        assert_eq!(narrow.len(), usual.data.len());
        let worst = narrow.iter().zip(&usual.data);
        let worst = worst.map(|(a, b)| a.abs_diff(u16::from(*b) * 257)).max();
        // Rounding once before the overlay and once after.
        assert!(worst.unwrap() < 257, "{worst:?}");
        // The way that has 8 bits from the start is nearly the same.
        let alone = read(&run(&[Output::new().png()])[0]);
        let far = alone.data.iter().zip(&usual.data);
        let far = far.filter(|(a, b)| a.abs_diff(**b) > 2).count();
        // Colours of almost transparent pixels are coarse with 8 bits.
        assert!(far * 10 < alone.data.len(), "{color:?} {far}");
    }
}

#[test]
fn eight_bits_can_be_widened() {
    let data = noise(20 * 10 * 3);
    let source = write(ColorType::Rgb, BitDepth::Eight, 20, 10, &data);
    let out = btrimg::from_bytes(source).png16().to_bytes().unwrap();
    let wide = values(&read(&out).data);
    assert!(wide
        .iter()
        .zip(&data)
        .all(|(a, b)| *a == u16::from(*b) * 257));
}

#[test]
fn few_colours_are_kept_in_as_few_bits_as_possible() {
    for (count, depth) in [
        (1, BitDepth::One),
        (2, BitDepth::One),
        (3, BitDepth::Two),
        (4, BitDepth::Two),
        (16, BitDepth::Four),
        (17, BitDepth::Eight),
        (256, BitDepth::Eight),
    ] {
        // An odd width leaves the last byte of a row half empty.
        for width in [1, 7, 33] {
            let data: Vec<u8> = (0..width * 40)
                .flat_map(|i| {
                    let v = (i * 7 % count) as u8;
                    [v, 255 - v, v ^ 90, if v == 0 { 60 } else { 255 }]
                })
                .collect();
            let source = write(ColorType::Rgba, BitDepth::Eight, width as u32, 40, &data);
            let out = btrimg::from_bytes(source).png_palette(256).to_bytes();
            let out = read(&out.unwrap());
            assert_eq!(out.color, ColorType::Indexed);
            assert!(out.data == data, "{count} {width}");
            if width > 1 {
                assert_eq!(out.depth, depth);
            }
            assert_eq!(out.transparent, 1);
        }
    }
}

#[test]
fn many_colours_become_a_palette_and_gray_stays() {
    let photo: Vec<u8> = (0..120 * 80)
        .flat_map(|i| [i % 120 * 2, i / 120 * 3, 90].map(|v| v as u8))
        .collect();
    let source = write(ColorType::Rgb, BitDepth::Eight, 120, 80, &photo);
    let colours = |n: u16| {
        let out = btrimg::from_bytes(source.clone()).png_palette(n).to_bytes();
        let out = read(&out.unwrap());
        let mut all: Vec<[u8; 3]> = out.data.as_chunks().0.to_vec();
        all.sort();
        all.dedup();
        let off = out
            .data
            .iter()
            .zip(&photo)
            .map(|(a, b)| u32::from(a.abs_diff(*b)));
        (all.len(), off.sum::<u32>() / photo.len() as u32)
    };
    let (many, close) = colours(256);
    assert!(many <= 256 && many > 200 && close <= 5);
    assert!(colours(5).0 <= 5);

    let gray: Vec<u8> = (0..=255).collect();
    let source = write(ColorType::Grayscale, BitDepth::Eight, 16, 16, &gray);
    let out = btrimg::from_bytes(source)
        .png_palette(256)
        .to_bytes()
        .unwrap();
    let out = read(&out);
    assert!(out.color == ColorType::Grayscale && out.data == gray);
}

#[test]
fn palettes_have_limits() {
    let source = write(
        ColorType::Rgb,
        BitDepth::Eight,
        900,
        900,
        &noise(900 * 900 * 3),
    );
    for colours in [0, 1, 257] {
        let out = btrimg::from_bytes(source.clone()).png_palette(colours);
        assert!(matches!(out.to_bytes(), Err(Error::InvalidArgument(_))));
    }
    let out = btrimg::from_bytes(source)
        .png_palette(9)
        .max_memory(5 << 20);
    assert!(matches!(out.to_bytes(), Err(Error::LimitExceeded(_))));
}

#[test]
fn sixteen_bits_convert_to_srgb() {
    // Linear light.
    for color in TYPES {
        let n = color.samples();
        let data: Vec<u8> = (0..64)
            .flat_map(|_| {
                (0..n).map(|c| {
                    if c % 2 == 1 && n % 2 == 0 && c == n - 1 {
                        65535
                    } else {
                        13107u16
                    }
                })
            })
            .flat_map(u16::to_be_bytes)
            .collect();
        let mut source = write(color, BitDepth::Sixteen, 8, 8, &data);
        let mut chunk = b"gAMA\0\x01\x86\xa0".to_vec();
        let mut crc = flate2::Crc::new();
        crc.update(&chunk);
        chunk.splice(0..0, 4u32.to_be_bytes());
        chunk.extend(crc.sum().to_be_bytes());
        source.splice(33..33, chunk);
        let out = btrimg::from_bytes(source).to_srgb(true).png16().to_bytes();
        let out = values(&read(&out.unwrap()).data);
        // A fifth of the light.
        assert!(out[0].abs_diff(31756) < 40, "{color:?} {}", out[0]);
        assert!(n % 2 == 1 || out[n - 1] == 65535);
    }
}
