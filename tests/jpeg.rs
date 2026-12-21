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
