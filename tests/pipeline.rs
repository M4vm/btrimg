//! PNG, transparency, crop, orientation and limits, end to end.

use std::io::Cursor;

use btrimg::{Error, Fit, Format, Output};
use jpeg_encoder::Encoder as JpegEncoder;
use png::{BitDepth, ColorType, Transformations};
use zune_core::bytestream::ZCursor;
use zune_jpeg::JpegDecoder;

struct Image {
    width: usize,
    height: usize,
    channels: usize,
    data: Vec<u8>,
}

impl Image {
    fn at(&self, x: usize, y: usize) -> &[u8] {
        &self.data[(y * self.width + x) * self.channels..][..self.channels]
    }
}

fn read_png(png: &[u8]) -> Image {
    let mut d = png::Decoder::new(Cursor::new(png));
    d.set_transformations(Transformations::IDENTITY);
    let mut r = d.read_info().unwrap();
    let mut data = vec![0; r.output_buffer_size().unwrap()];
    let info = r.next_frame(&mut data).unwrap();
    assert_eq!(info.bit_depth, BitDepth::Eight);
    Image {
        width: info.width as usize,
        height: info.height as usize,
        channels: info.color_type.samples(),
        data,
    }
}

fn read_jpeg(jpeg: &[u8]) -> Image {
    let mut d = JpegDecoder::new(ZCursor::new(jpeg));
    let data = d.decode().unwrap();
    let (width, height) = d.dimensions().unwrap();
    Image {
        width,
        height,
        channels: data.len() / width / height,
        data,
    }
}

fn write_png(w: usize, h: usize, color: ColorType, depth: BitDepth, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut e = png::Encoder::new(&mut out, w as u32, h as u32);
    e.set_color(color);
    e.set_depth(depth);
    e.write_header().unwrap().write_image_data(data).unwrap();
    out
}

fn noise(n: usize) -> Vec<u8> {
    (0..n)
        .map(|i| ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8)
        .collect()
}

#[test]
fn png_is_lossless_and_keeps_its_layout() {
    for color in [
        ColorType::Grayscale,
        ColorType::GrayscaleAlpha,
        ColorType::Rgb,
        ColorType::Rgba,
    ] {
        let data = noise(61 * 43 * color.samples());
        let src = write_png(61, 43, color, BitDepth::Eight, &data);
        let out = read_png(&btrimg::from_bytes(&src[..]).to_bytes().unwrap());
        assert_eq!(
            (out.width, out.height, out.channels),
            (61, 43, color.samples())
        );
        assert_eq!(out.data, data);

        let c = read_png(
            &btrimg::from_bytes(&src[..])
                .crop(5, 7, 20, 30)
                .to_bytes()
                .unwrap(),
        );
        assert_eq!((c.width, c.height), (20, 30));
        for (x, y) in [(0, 0), (19, 0), (0, 29), (19, 29), (8, 11)] {
            assert_eq!(c.at(x, y), out.at(x + 5, y + 7));
        }
    }
}

#[test]
fn reads_16_bit_and_palette_png() {
    let deep: Vec<u8> = noise(9 * 9).iter().flat_map(|&v| [v, 0x55]).collect();
    let src = write_png(9, 9, ColorType::Grayscale, BitDepth::Sixteen, &deep);
    assert_eq!(
        read_png(&btrimg::from_bytes(src).to_bytes().unwrap()).data,
        noise(9 * 9)
    );

    let mut src = Vec::new();
    let mut e = png::Encoder::new(&mut src, 4, 1);
    e.set_color(ColorType::Indexed);
    e.set_depth(BitDepth::Two);
    e.set_palette(vec![255, 0, 0, 0, 255, 0, 1, 2, 3]);
    e.set_trns(vec![255, 100]);
    e.write_header()
        .unwrap()
        .write_image_data(&[0b00_01_10_00])
        .unwrap();
    let out = read_png(&btrimg::from_bytes(src).to_bytes().unwrap());
    assert_eq!(
        out.data,
        [255, 0, 0, 255, 0, 255, 0, 100, 1, 2, 3, 255, 255, 0, 0, 255]
    );
}

#[test]
fn hidden_colour_does_not_bleed_into_edges() {
    // Opaque blue on the left; fully transparent but bright red on the right.
    let data: Vec<u8> = (0..64 * 64)
        .flat_map(|i| {
            if i % 64 < 32 {
                [0, 0, 255, 255]
            } else {
                [255, 0, 0, 0]
            }
        })
        .collect();
    let src = write_png(64, 64, ColorType::Rgba, BitDepth::Eight, &data);
    let out = read_png(
        &btrimg::from_bytes(&src[..])
            .resize(9, 9, Fit::Fill)
            .to_bytes()
            .unwrap(),
    );
    for y in 0..9 {
        for x in 0..9 {
            assert_eq!(out.at(x, y)[0], 0, "red at {x},{y}: {:?}", out.at(x, y));
        }
    }
    assert_eq!(out.at(0, 4), [0, 0, 255, 255]);
    assert_eq!(out.at(8, 4), [0, 0, 0, 0]);

    // JPEG has no alpha, so the background shows through.
    let pipeline = btrimg::from_bytes(&src[..])
        .background([0, 255, 0])
        .jpeg(95);
    let out = read_jpeg(&pipeline.to_bytes().unwrap());
    let near = |p: &[u8], want: [u8; 3]| p.iter().zip(want).all(|(a, b)| a.abs_diff(b) < 12);
    assert!(near(out.at(4, 4), [0, 0, 255]) && near(out.at(60, 60), [0, 255, 0]));
}

/// A picture with a different colour in each quarter, stored so that the
/// given EXIF orientation turns it upright.
fn oriented_quarters(orientation: u8, png: bool) -> Vec<u8> {
    const W: usize = 96;
    const H: usize = 64;
    let upright = |x: usize, y: usize| match (x < W / 2, y < H / 2) {
        (true, true) => [230, 20, 20],
        (false, true) => [20, 200, 20],
        (true, false) => [20, 20, 230],
        (false, false) => [240, 240, 240],
    };
    let (sw, sh) = if orientation >= 5 { (H, W) } else { (W, H) };
    let mut data = Vec::new();
    for y in 0..sh {
        for x in 0..sw {
            // Where this stored pixel appears once upright.
            let (ux, uy) = match orientation {
                1 => (x, y),
                2 => (W - 1 - x, y),
                3 => (W - 1 - x, H - 1 - y),
                4 => (x, H - 1 - y),
                5 => (y, x),
                6 => (W - 1 - y, x),
                7 => (W - 1 - y, H - 1 - x),
                8 => (y, H - 1 - x),
                _ => unreachable!(),
            };
            data.extend(upright(ux, uy));
        }
    }
    let exif = [
        b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".as_slice(),
        &[orientation, 0, 0, 0],
        &[0; 4],
    ]
    .concat();
    let mut out = Vec::new();
    if png {
        let mut info = png::Info::with_size(sw as u32, sh as u32);
        info.color_type = ColorType::Rgb;
        info.bit_depth = BitDepth::Eight;
        info.exif_metadata = Some(exif.into());
        let e = png::Encoder::with_info(&mut out, info).unwrap();
        e.write_header().unwrap().write_image_data(&data).unwrap();
    } else {
        let mut e = JpegEncoder::new(&mut out, 95);
        e.add_exif_metadata(&exif).unwrap();
        e.encode(&data, sw as u16, sh as u16, jpeg_encoder::ColorType::Rgb)
            .unwrap();
    }
    out
}

#[test]
fn every_orientation_comes_out_upright() {
    let near = |p: &[u8], want: [u8; 3]| p.iter().zip(want).all(|(a, b)| a.abs_diff(b) < 25);
    for png in [false, true] {
        for o in 1..=8 {
            let src = oriented_quarters(o, png);
            let start = || btrimg::from_bytes(&src[..]);
            for (name, bytes, w, h) in [
                ("plain", start().png().to_bytes().unwrap(), 96, 64),
                (
                    "resized",
                    start()
                        .resize(48, 48, Fit::Inside)
                        .png()
                        .to_bytes()
                        .unwrap(),
                    48,
                    32,
                ),
                (
                    "covered",
                    start().resize(40, 60, Fit::Cover).png().to_bytes().unwrap(),
                    40,
                    60,
                ),
            ] {
                let out = read_png(&bytes);
                assert_eq!(
                    (out.width, out.height),
                    (w, h),
                    "{name}, orientation {o}, png {png}"
                );
                let ok = near(out.at(3, 3), [230, 20, 20])
                    && near(out.at(w - 4, 3), [20, 200, 20])
                    && near(out.at(3, h - 4), [20, 20, 230])
                    && near(out.at(w - 4, h - 4), [240, 240, 240]);
                assert!(ok, "{name}, orientation {o}, png {png}");
            }
            // Crop positions refer to the upright picture: this is all green.
            let out = read_png(&start().crop(56, 4, 32, 20).png().to_bytes().unwrap());
            assert_eq!((out.width, out.height), (32, 20));
            assert!(
                (0..20).all(|y| (0..32).all(|x| near(out.at(x, y), [20, 200, 20]))),
                "orientation {o}"
            );
        }
        let raw = btrimg::from_bytes(oriented_quarters(6, png))
            .auto_orient(false)
            .png();
        assert_eq!(read_png(&raw.to_bytes().unwrap()).width, 64);
    }
}

#[test]
fn output_format_follows_call_then_extension_then_input() {
    let dir = std::env::temp_dir().join(format!("btrimg-format-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = write_png(8, 8, ColorType::Rgb, BitDepth::Eight, &noise(8 * 8 * 3));
    let is_png = |p: btrimg::Pipeline, name: &str| {
        p.save(dir.join(name)).unwrap();
        std::fs::read(dir.join(name))
            .unwrap()
            .starts_with(b"\x89PNG")
    };
    assert!(!is_png(btrimg::from_bytes(&src[..]), "a.JPG"));
    assert!(is_png(btrimg::from_bytes(&src[..]), "a.png"));
    assert!(is_png(btrimg::from_bytes(&src[..]), "noextension"));
    assert!(!is_png(btrimg::from_bytes(&src[..]).jpeg(50), "b.png"));
    // Never one format under the name of another, unless asked for.
    let unknown = btrimg::from_bytes(&src[..]).save(dir.join("c.webp"));
    assert!(matches!(unknown, Err(Error::InvalidArgument(_))));
    assert!(!dir.join("c.webp").exists());
    assert!(is_png(btrimg::from_bytes(&src[..]).png(), "c.webp"));
    std::fs::remove_dir_all(&dir).unwrap();
}

fn jpeg_with(f: impl FnOnce(&mut JpegEncoder<&mut Vec<u8>>)) -> Vec<u8> {
    let mut out = Vec::new();
    let mut e = JpegEncoder::new(&mut out, 80);
    f(&mut e);
    e.encode(
        &noise(1000 * 1000 * 3),
        1000,
        1000,
        jpeg_encoder::ColorType::Rgb,
    )
    .unwrap();
    out
}

#[test]
fn limits_refuse_images_that_need_whole_image_buffers() {
    let limited = |jpeg: &[u8]| {
        btrimg::from_bytes(jpeg)
            .resize(50, 50, Fit::Fill)
            .max_memory(1 << 20)
            .to_bytes()
    };
    let baseline = jpeg_with(|_| {});
    assert!(limited(&baseline).is_ok());
    // Both of these need the whole image in memory, at 1 to 8 samples per block.
    let progressive = jpeg_with(|e| e.set_progressive(true));
    let separate_scans = jpeg_with(|e| e.set_optimized_huffman_tables(true));
    for jpeg in [&progressive, &separate_scans] {
        // Little of it when much smaller, and all of it otherwise.
        assert!(limited(jpeg).is_ok());
        let large = |p: btrimg::Pipeline| p.resize(800, 800, Fit::Fill);
        let refused = large(btrimg::from_bytes(&jpeg[..]))
            .max_memory(2 << 20)
            .to_bytes();
        assert!(matches!(refused, Err(Error::LimitExceeded(_))));
        assert!(large(btrimg::from_bytes(&jpeg[..])).to_bytes().is_ok());
    }

    // Turning needs only the small output, unless there is no resize.
    let mut exif = b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0".to_vec();
    exif.extend([0; 4]);
    let rotated = jpeg_with(|e| e.add_exif_metadata(&exif).unwrap());
    assert!(limited(&rotated).is_ok());
    let whole = btrimg::from_bytes(&rotated[..])
        .max_memory(1 << 20)
        .to_bytes();
    assert!(matches!(whole, Err(Error::LimitExceeded(_))));

    let pixels = btrimg::from_bytes(&baseline[..])
        .max_pixels(999_999)
        .to_bytes();
    assert!(matches!(pixels, Err(Error::LimitExceeded(_))));
}

#[test]
fn a_png_that_claims_to_be_huge_is_refused() {
    let mut src = write_png(1, 1, ColorType::Grayscale, BitDepth::Eight, &[0]);
    src[16..24].copy_from_slice(&[0x7F, 0xFF, 0xFF, 0xFF, 0x7F, 0xFF, 0xFF, 0xFF]);
    // The header checksum covers the size, so recompute it.
    let mut crc = !0u32;
    for b in &src[12..29] {
        crc ^= u32::from(*b);
        for _ in 0..8 {
            crc = if crc & 1 == 1 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    src[29..33].copy_from_slice(&(!crc).to_be_bytes());
    let result = btrimg::from_bytes(src).to_bytes();
    assert!(matches!(result, Err(Error::LimitExceeded(_))), "{result:?}");
}

#[test]
fn bad_requests_and_files_are_errors() {
    let src = write_png(
        30,
        20,
        ColorType::Rgba,
        BitDepth::Eight,
        &noise(30 * 20 * 4),
    );
    for (x, y, w, h) in [
        (0, 0, 31, 20),
        (30, 0, 1, 1),
        (0, 0, 0, 5),
        (u32::MAX, 0, 2, 2),
        (0, 19, 1, 2),
    ] {
        let r = btrimg::from_bytes(&src[..]).crop(x, y, w, h).to_bytes();
        assert!(
            matches!(r, Err(Error::InvalidArgument(_))),
            "{x},{y} {w}x{h}"
        );
    }
    for bytes in [
        &b""[..],
        b"\xFF",
        b"GIF89a..",
        b"\x89PNG\r\n\x1a\n",
        b"\xFF\xD8\xFF",
    ] {
        assert!(
            matches!(btrimg::from_bytes(bytes).to_bytes(), Err(Error::Decode(_))),
            "{bytes:?}"
        );
    }
    // A cut file either fails or, when only trailing checksums are missing,
    // gives the full picture. It never gives a partial one.
    let run = |png: &[u8]| btrimg::from_bytes(png).resize(7, 7, Fit::Cover).to_bytes();
    let full = run(&src).unwrap();
    let mut failed = 0;
    for cut in 8..src.len() {
        match run(&src[..cut]) {
            Err(Error::Decode(_)) => failed += 1,
            other => assert_eq!(other.unwrap(), full, "cut at {cut}"),
        }
    }
    assert!(failed > src.len() / 2);
}

#[test]
fn info_matches_the_upright_picture() {
    // The upright picture is the same for all of them.
    let upright = read_png(
        &btrimg::from_bytes(oriented_quarters(1, true))
            .png()
            .to_bytes()
            .unwrap(),
    );
    let size = (upright.width as u32, upright.height as u32);
    assert_ne!(size.0, size.1);
    for o in 1..=8 {
        for png in [false, true] {
            let format = if png { Format::Png } else { Format::Jpeg };
            let image = btrimg::from_bytes(oriented_quarters(o, png));
            let info = image.info().unwrap();
            assert_eq!((info.width, info.height), size);
            assert_eq!((info.format, info.orientation), (format, o));
            assert!(!info.has_alpha);
            let stored = image.auto_orient(false).info().unwrap();
            let want = if o >= 5 { (size.1, size.0) } else { size };
            assert_eq!((stored.width, stored.height), want);
        }
    }
}

#[test]
fn info_works_for_files_and_beyond_the_limits() {
    let path = std::env::temp_dir().join(format!("btrimg-info-{}.dat", std::process::id()));
    let png = write_png(
        30,
        20,
        ColorType::Rgba,
        BitDepth::Sixteen,
        &noise(30 * 20 * 8),
    );
    std::fs::write(&path, &png).unwrap();
    let info = btrimg::open(&path).max_pixels(1).max_memory(1).info();
    std::fs::remove_file(&path).unwrap();
    let info = info.unwrap();
    assert_eq!((info.width, info.height, info.has_alpha), (30, 20, true));

    // Only the size is changed, which leaves the checksum to repair.
    let with_size = |w: u32, h: u32| {
        let mut huge = png.clone();
        huge[16..20].copy_from_slice(&w.to_be_bytes());
        huge[20..24].copy_from_slice(&h.to_be_bytes());
        let mut crc = flate2::Crc::new();
        crc.update(&huge[12..29]);
        huge[29..33].copy_from_slice(&crc.sum().to_be_bytes());
        btrimg::from_bytes(huge).info()
    };
    #[cfg(target_pointer_width = "64")]
    for (w, h) in [(65_000, 65_000), (1_000_000, 1_000_000)] {
        let info = with_size(w, h).unwrap();
        assert_eq!((info.width, info.height), (w, h));
    }
    let absurd = with_size(0x7FFF_FFFF, 0x7FFF_FFFF);
    assert!(matches!(absurd, Err(Error::LimitExceeded(_))));

    for bad in [&b""[..], b"GIF89a......", &png[..20], &[0xFF, 0xD8, 0xFF]] {
        assert!(matches!(
            btrimg::from_bytes(bad).info(),
            Err(Error::Decode(_))
        ));
    }
}

#[test]
fn small_images_are_only_enlarged_when_allowed() {
    let data = noise(31 * 20 * 3);
    let src = write_png(31, 20, ColorType::Rgb, BitDepth::Eight, &data);
    let run = |fit, enlarge| {
        let p = btrimg::from_bytes(&src[..])
            .resize(80, 80, fit)
            .enlarge(enlarge);
        read_png(&p.to_bytes().unwrap())
    };
    let size = |i: &Image| (i.width, i.height);
    assert_eq!(size(&run(Fit::Inside, true)), (80, 52));
    assert_eq!(run(Fit::Inside, false).data, data);
    // Trimmed to a square, with every pixel exact.
    let square = run(Fit::Cover, false);
    assert_eq!(size(&square), (20, 20));
    for y in 0..20 {
        for x in 0..20 {
            assert_eq!(square.at(x, y), &data[(y * 31 + x + 5) * 3..][..3]);
        }
    }
    // The box is compared with what is left after the crop, once upright.
    let photo = btrimg::from_bytes(oriented_quarters(6, false));
    let small = photo
        .crop(0, 0, 12, 8)
        .resize(100, 100, Fit::Inside)
        .enlarge(false);
    let small = read_jpeg(&small.to_bytes().unwrap());
    assert_eq!(size(&small), (12, 8));
}

#[test]
fn several_sizes_are_the_same_as_one_at_a_time() {
    let big = |c: usize| noise(300 * 200 * c);
    let mut photos = vec![
        jpeg_with(|_| {}),
        jpeg_with(|e| e.set_progressive(true)),
        oriented_quarters(6, false),
        oriented_quarters(3, true),
    ];
    for color in [
        ColorType::Rgb,
        ColorType::Rgba,
        ColorType::Grayscale,
        ColorType::GrayscaleAlpha,
    ] {
        photos.push(write_png(
            300,
            200,
            color,
            BitDepth::Eight,
            &big(color.samples()),
        ));
    }
    let outputs = [
        Output::new().resize(20, 20, Fit::Cover),
        Output::new().resize(90, 90, Fit::Inside).png(),
        Output::new().resize(90, 40, Fit::Fill).jpeg(95),
        Output::new().resize(150, 170, Fit::Inside).jpeg(70),
        Output::new().resize(33, 41, Fit::Cover).png(),
    ];
    for (i, photo) in photos.iter().enumerate() {
        for crop in [false, true] {
            let start = || {
                let p = btrimg::from_bytes(&photo[..]).fast_shrink(false);
                let p = p.background([9, 200, 30]);
                if crop {
                    p.crop(7, 5, 50, 51)
                } else {
                    p
                }
            };
            let many = start().to_bytes_many(outputs).unwrap();
            for (j, (got, output)) in many.iter().zip(&outputs).enumerate() {
                let one = start().to_bytes_many([*output]).unwrap();
                assert!(*got == one[0], "photo {i}, crop {crop}, output {j}");
            }
        }
    }
}

#[test]
fn outputs_start_with_the_settings_of_the_pipeline() {
    let data = noise(60 * 40 * 3);
    let png = write_png(60, 40, ColorType::Rgb, BitDepth::Eight, &data);
    let images = btrimg::from_bytes(&png[..])
        .resize(30, 30, Fit::Inside)
        .jpeg(50)
        .to_bytes_many([
            Output::new(),
            Output::new().png(),
            Output::new().resize(60, 40, Fit::Fill).png(),
        ])
        .unwrap();
    let first = read_jpeg(&images[0]);
    assert_eq!((first.width, first.height), (30, 20));
    let second = read_png(&images[1]);
    assert_eq!((second.width, second.height), (30, 20));
    // Not resized at all.
    assert!(read_png(&images[2]).data == data);

    let none = btrimg::from_bytes(&png[..]).to_bytes_many([]).unwrap();
    assert!(none.is_empty());
    let bad = btrimg::from_bytes(&png[..]).to_bytes_many([Output::new(), Output::new().jpeg(0)]);
    assert!(matches!(bad, Err(Error::InvalidArgument(_))));

    // Waiting images count towards the limit, the largest does not.
    let limited = |outputs: &[Output]| {
        btrimg::from_bytes(&png[..])
            .max_memory(3 << 20)
            .to_bytes_many(outputs.iter().copied())
    };
    let large = Output::new().resize(1500, 1000, Fit::Fill);
    assert!(limited(&[large, Output::new()]).is_ok());
    assert!(matches!(
        limited(&[large, large]),
        Err(Error::LimitExceeded(_))
    ));
}

#[test]
fn several_files_appear_together_or_not_at_all() {
    let dir = std::env::temp_dir().join(format!("btrimg-many-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let png = write_png(60, 40, ColorType::Rgb, BitDepth::Eight, &noise(60 * 40 * 3));
    let small = Output::new().resize(10, 10, Fit::Fill);
    let save = |data: &[u8], names: [&str; 2]| {
        let paths = names.map(|n| (dir.join(n), small));
        btrimg::from_bytes(data).save_many(paths)
    };
    let count = || std::fs::read_dir(&dir).unwrap().count();
    assert!(save(&png[..png.len() / 2], ["a.jpg", "b.png"]).is_err());
    assert!(save(&png, ["a.jpg", "missing/b.png"]).is_err());
    assert!(save(&png, ["a.jpg", "b.webp"]).is_err());
    assert!(save(&png, ["a.jpg", "a.jpg"]).is_err());
    assert_eq!(count(), 0);
    save(&png, ["a.jpg", "b.png"]).unwrap();
    assert_eq!(count(), 2);
    assert_eq!(
        read_jpeg(&std::fs::read(dir.join("a.jpg")).unwrap()).width,
        10
    );
    assert_eq!(
        read_png(&std::fs::read(dir.join("b.png")).unwrap()).width,
        10
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
