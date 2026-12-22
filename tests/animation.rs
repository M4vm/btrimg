//! GIF, and pictures with several frames.
use btrimg::{Error, Fit, Format, Output, Overlay};

/// Name, file, what the frames look like, and their number.
macro_rules! moving {
    ($($name:literal $end:literal $count:literal;)*) => {
        [$((
            concat!($name, ".", $end),
            &include_bytes!(concat!("data/moving/", $name, ".", $end))[..],
            &include_bytes!(concat!("data/moving/", $name, "-frames.png"))[..],
            $count,
        )),*]
    };
}

fn samples() -> [(&'static str, &'static [u8], &'static [u8], usize); 5] {
    moving! {
        "keep" "gif" 5; "clear" "gif" 5; "restore" "gif" 5;
        "lossless" "webp" 5; "opaque" "webp" 4;
    }
}

/// As RGBA. The colour of transparent pixels does not count.
fn pixels(image: &[u8]) -> Vec<[u8; 4]> {
    let png = btrimg::from_bytes(image).png().to_bytes().unwrap();
    let mut decoder = png::Decoder::new(std::io::Cursor::new(png));
    decoder.set_transformations(png::Transformations::ALPHA);
    let mut reader = decoder.read_info().unwrap();
    let mut out = vec![0; reader.output_buffer_size().unwrap()];
    reader.next_frame(&mut out).unwrap();
    let gray = reader.output_color_type().0 == png::ColorType::GrayscaleAlpha;
    let all: Vec<[u8; 4]> = if gray {
        out.chunks(2).map(|p| [p[0], p[0], p[0], p[1]]).collect()
    } else {
        out.as_chunks().0.to_vec()
    };
    all.into_iter()
        .map(|p| if p[3] == 0 { [0; 4] } else { p })
        .collect()
}

/// Every frame of a lossless WebP that `btrimg` wrote. In those, each frame replaces
/// a part of the one before.
fn frames(webp: &[u8]) -> (Vec<Vec<[u8; 4]>>, Vec<u32>, u16) {
    let number = |b: &[u8]| b.iter().rev().fold(0usize, |n, &b| n << 8 | usize::from(b));
    assert_eq!(&webp[12..16], b"VP8X");
    let (w, h) = (number(&webp[24..27]) + 1, number(&webp[27..30]) + 1);
    let (mut canvas, mut all) = (vec![[0; 4]; w * h], Vec::new());
    let (mut delays, mut plays) = (Vec::new(), 0);
    let mut at = 12;
    while at < webp.len() {
        let len = number(&webp[at + 4..at + 8]);
        let data = &webp[at + 8..][..len];
        if &webp[at..at + 4] == b"ANIM" {
            plays = number(&data[4..6]) as u16;
        } else if &webp[at..at + 4] == b"ANMF" {
            let field = |i: usize| number(&data[i * 3..][..3]);
            let (x, y) = (field(0) * 2, field(1) * 2);
            let (fw, fh) = (field(2) + 1, field(3) + 1);
            delays.push(field(4) as u32);
            assert_eq!(data[15], 2);
            let mut file = b"RIFF\0\0\0\0WEBP".to_vec();
            file.extend(&data[16..]);
            for (i, p) in pixels(&file).into_iter().enumerate() {
                assert!(i / fw < fh);
                canvas[(y + i / fw) * w + x + i % fw] = p;
            }
            all.push(canvas.clone());
        }
        at += 8 + len + len % 2;
    }
    (all, delays, plays)
}

#[test]
fn every_frame_is_read_right() {
    for (name, file, strip, count) in samples() {
        let info = btrimg::from_bytes(file).info().unwrap();
        assert_eq!(
            (info.width, info.height, info.frames),
            (41, 27, count as u32)
        );
        let expected = pixels(strip);
        let mut expected: Vec<&[[u8; 4]]> = expected.chunks(41 * 27).collect();
        assert_eq!(expected.len(), count);
        assert!(pixels(file) == expected[0], "{name}: first frame");

        let webp = btrimg::from_bytes(file).animated(true).webp_lossless();
        let (got, delays, plays) = frames(&webp.to_bytes().unwrap());
        expected.dedup();
        assert!(got == expected, "{name}");
        // How often it is shown in all, and for how long. GIF counts repeats.
        let wanted = match name {
            "keep.gif" => (0, 440),
            "clear.gif" => (4, 250),
            "restore.gif" => (1, 250),
            "lossless.webp" => (2, 440),
            _ => (0, 200),
        };
        assert_eq!((plays, delays.iter().sum::<u32>()), wanted, "{name}");
    }
}

#[test]
fn gif_and_webp_turn_into_each_other() {
    // There are few colours, so nothing is lost.
    for (name, file, strip, _) in samples() {
        let gif = btrimg::from_bytes(file)
            .animated(true)
            .gif()
            .to_bytes()
            .unwrap();
        assert!(gif.starts_with(b"GIF89a"));
        let webp = btrimg::from_bytes(gif).animated(true).webp_lossless();
        let expected = pixels(strip);
        let mut expected: Vec<&[[u8; 4]]> = expected.chunks(41 * 27).collect();
        expected.dedup();
        assert!(frames(&webp.to_bytes().unwrap()).0 == expected, "{name}");
    }
}

#[test]
fn steps_work_on_every_frame() {
    let (_, file, strip, _) = samples()[0];
    let dot = || {
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, 3, 3);
        encoder.set_color(png::ColorType::Rgb);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&[255, 0, 255].repeat(9)).unwrap();
        writer.finish().unwrap();
        Overlay::new(btrimg::from_bytes(out))
    };
    let run = |p: btrimg::Pipeline| p.rotate(90).resize(20, 30, Fit::Fill).overlay(dot());
    let webp = run(btrimg::from_bytes(file).animated(true)).webp_lossless();
    let got = frames(&webp.to_bytes().unwrap()).0;
    assert_eq!(got.len(), 5);
    for (i, frame) in got.iter().enumerate() {
        let still = btrimg::from_bytes(strip).crop(0, i as u32 * 27, 41, 27);
        let still = still.png().to_bytes().unwrap();
        let expected = run(btrimg::from_bytes(still)).png().to_bytes().unwrap();
        assert!(*frame == pixels(&expected), "{i}");
    }
}

#[test]
fn still_formats_get_the_first_frame() {
    let (_, file, _, _) = samples()[1];
    let images = btrimg::from_bytes(file)
        .animated(true)
        .to_bytes_many([
            Output::new().png(),
            Output::new(),
            Output::new().jpeg(80),
            Output::new().resize(20, 20, Fit::Inside).webp(80),
        ])
        .unwrap();
    let info = |i: usize| btrimg::from_bytes(images[i].clone()).info().unwrap();
    assert!(pixels(&images[0]) == pixels(file));
    assert_eq!((info(1).format, info(1).frames), (Format::Gif, 5));
    assert_eq!((info(2).format, info(2).frames), (Format::Jpeg, 1));
    assert_eq!((info(3).format, info(3).frames), (Format::WebP, 5));
    // Without being asked, only the first.
    let gif = btrimg::from_bytes(file).to_bytes().unwrap();
    let info = btrimg::from_bytes(gif.clone()).info().unwrap();
    assert_eq!((info.format, info.frames), (Format::Gif, 1));
    assert!(pixels(&gif) == pixels(file));
}

#[test]
fn all_frames_count_for_the_limits() {
    for (_, file, _, count) in samples() {
        let run = |pixels: u64, memory: u64| {
            btrimg::from_bytes(file)
                .animated(true)
                .max_pixels(pixels)
                .max_memory(memory)
                .webp(80)
                .to_bytes()
        };
        let all = (41 * 27 * count) as u64;
        assert!(run(all, 64 << 20).is_ok());
        assert!(matches!(
            run(all - 1, 64 << 20),
            Err(Error::LimitExceeded(_))
        ));
        assert!(matches!(run(all, 8000), Err(Error::LimitExceeded(_))));
    }
}

#[test]
fn damage_is_no_panic() {
    for (_, file, _, _) in samples() {
        for len in (0..file.len()).step_by(3) {
            let _ = btrimg::from_bytes(&file[..len])
                .animated(true)
                .png()
                .to_bytes();
            let _ = btrimg::from_bytes(&file[..len]).info();
        }
        for i in 0..file.len() {
            let mut file = file.to_vec();
            file[i] ^= 0x41;
            let p = btrimg::from_bytes(file).animated(true).max_pixels(1 << 20);
            let _ = p.gif().to_bytes();
        }
    }
}
