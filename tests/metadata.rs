//! EXIF, XMP and the colour chunks of PNG on their way to the output.
use btrimg::{Fit, Format, Output};

const XMP: &str = "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><a tiff:Orientation=\"6\"/></x:xmpmeta>";

/// Orientation 6, an artist, and a thumbnail.
fn exif() -> Vec<u8> {
    let mut out = b"II*\0\x08\0\0\0\x02\0".to_vec();
    let mut entry = |tag: u16, kind: u16, count: u32, value: u32| {
        out.extend(tag.to_le_bytes());
        out.extend(kind.to_le_bytes());
        out.extend(count.to_le_bytes());
        out.extend(value.to_le_bytes());
    };
    entry(0x0112, 3, 1, 6);
    entry(0x013B, 2, 7, 68);
    // The second directory is at 38.
    out.extend(38u32.to_le_bytes());
    out.extend(2u16.to_le_bytes());
    let mut entry = |tag: u16, value: u32| {
        out.extend(tag.to_le_bytes());
        out.extend(4u16.to_le_bytes());
        out.extend(1u32.to_le_bytes());
        out.extend(value.to_le_bytes());
    };
    entry(0x0201, 75);
    entry(0x0202, 9);
    out.extend([0; 4]);
    assert_eq!(out.len(), 68);
    out.extend(b"Somebo\0THUMBNAIL");
    out
}

fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = (data.len() as u32).to_be_bytes().to_vec();
    out.extend(kind);
    out.extend(data);
    let mut crc = flate2::Crc::new();
    crc.update(&out[4..]);
    out.extend(crc.sum().to_be_bytes());
    out
}

fn gradient(channels: usize) -> Vec<u8> {
    (0..40 * 24 * channels).map(|i| (i % 251) as u8).collect()
}

/// A 40x24 PNG with these chunks before and after the pixels.
fn png(color: png::ColorType, before: &[Vec<u8>], after: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, 40, 24);
    encoder.set_color(color);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&gradient(color.samples())).unwrap();
    writer.finish().unwrap();
    // The signature and the header.
    let mut with = out[..33].to_vec();
    with.extend(before.concat());
    with.extend(&out[33..out.len() - 12]);
    with.extend(after.concat());
    with.extend(&out[out.len() - 12..]);
    with
}

fn xmp_chunk(compressed: bool) -> Vec<u8> {
    let mut data = b"XML:com.adobe.xmp\0".to_vec();
    data.extend([u8::from(compressed), 0, 0, 0]);
    if compressed {
        use std::io::Write;
        let mut z = flate2::write::ZlibEncoder::new(data, flate2::Compression::fast());
        z.write_all(XMP.as_bytes()).unwrap();
        data = z.finish().unwrap();
    } else {
        data.extend(XMP.as_bytes());
    }
    chunk(b"iTXt", &data)
}

fn has(data: &[u8], what: &str) -> bool {
    data.windows(what.len()).any(|w| w == what.as_bytes())
}

fn with_everything() -> Vec<u8> {
    let exif = chunk(b"eXIf", &exif());
    png(png::ColorType::Rgb, &[exif], &[xmp_chunk(true)])
}

fn outputs() -> Vec<Output> {
    vec![
        Output::new().png(),
        Output::new().jpeg(80),
        Output::new().webp(80),
        Output::new().webp_lossless(),
        #[cfg(feature = "avif")]
        Output::new().avif(60),
    ]
}

#[test]
fn exif_and_xmp_pass_through_every_format() {
    let first = btrimg::from_bytes(with_everything())
        .keep_metadata(true)
        .to_bytes_many(outputs())
        .unwrap();
    for source in first {
        let again = btrimg::from_bytes(source.clone())
            .keep_metadata(true)
            .crop(2, 2, 10, 10)
            .to_bytes_many(outputs())
            .unwrap();
        for image in again.iter().chain([&source]) {
            assert!(has(image, "Somebo") && has(image, "tiff:Orientation=\"1\""));
            assert!(!has(image, "THUMB"));
            let info = btrimg::from_bytes(image.clone()).info().unwrap();
            assert_eq!(info.orientation, 1);
        }
        let info = btrimg::from_bytes(source).info().unwrap();
        assert_eq!((info.width, info.height), (24, 40));
    }
}

#[test]
fn metadata_is_dropped_by_default() {
    for image in btrimg::from_bytes(with_everything())
        .to_bytes_many(outputs())
        .unwrap()
    {
        assert!(!has(&image, "Somebo") && !has(&image, "adobe:ns"));
    }
}

#[test]
fn a_photo_that_is_not_turned_keeps_its_orientation() {
    for image in btrimg::from_bytes(with_everything())
        .keep_metadata(true)
        .auto_orient(false)
        .to_bytes_many(outputs())
        .unwrap()
    {
        let info = btrimg::from_bytes(image).info().unwrap();
        assert_eq!((info.orientation, info.width), (6, 24));
    }
}

#[test]
fn too_much_for_a_jpeg_is_left_out() {
    let mut long = exif();
    long.extend(vec![7; 70_000]);
    let source = png(png::ColorType::Rgb, &[chunk(b"eXIf", &long)], &[]);
    let [png, jpeg, webp, ..] = <[_; 4]>::try_from(
        btrimg::from_bytes(source)
            .keep_metadata(true)
            .to_bytes_many(outputs().into_iter().take(4))
            .unwrap(),
    )
    .unwrap();
    assert!(has(&png, "Somebo") && !has(&jpeg, "Somebo") && has(&webp, "Somebo"));
    let info = btrimg::from_bytes(jpeg).info().unwrap();
    assert_eq!((info.format, info.width), (Format::Jpeg, 24));
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_be_bytes()).collect()
}

const P3: [u32; 8] = [31270, 32900, 68000, 32000, 26500, 69000, 15000, 6000];
const SRGB: [u32; 8] = [31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000];

fn profile_of(chunks: &[Vec<u8>], color: png::ColorType) -> Option<Vec<u8>> {
    let out = btrimg::from_bytes(png(color, chunks, &[]))
        .png()
        .to_bytes()
        .unwrap();
    let reader = png::Decoder::new(std::io::Cursor::new(out))
        .read_info()
        .unwrap();
    reader.info().icc_profile.as_ref().map(|p| p.to_vec())
}

#[test]
fn colour_chunks_become_a_profile() {
    let gamma = |n| chunk(b"gAMA", &words(&[n]));
    let primaries = |p: &[u32]| chunk(b"cHRM", &words(p));
    let rgb = png::ColorType::Rgb;
    let gray = png::ColorType::Grayscale;
    // Plain sRGB needs none, however it is written.
    assert!(profile_of(&[], rgb).is_none());
    assert!(profile_of(&[gamma(45455)], rgb).is_none());
    assert!(profile_of(&[gamma(45455), primaries(&SRGB)], rgb).is_none());
    assert!(profile_of(&[gamma(45455)], gray).is_none());
    assert!(profile_of(&[chunk(b"sRGB", &[0]), gamma(100_000)], rgb).is_none());
    assert!(profile_of(&[chunk(b"cICP", &[1, 13, 0, 1])], rgb).is_none());
    // Nonsense is ignored.
    assert!(profile_of(&[gamma(0), primaries(&P3)], rgb).is_none());
    assert!(profile_of(&[gamma(45455), primaries(&[30000; 8])], rgb).is_none());
    assert!(profile_of(&[chunk(b"cICP", &[99, 99, 0, 1])], rgb).is_none());
    assert!(profile_of(&[chunk(b"gAMA", &[1])], rgb).is_none());

    let p3 = profile_of(&[chunk(b"cICP", &[12, 13, 0, 1])], rgb).unwrap();
    assert_eq!(p3[16..20], *b"RGB ");
    assert!(profile_of(&[gamma(45455), primaries(&P3)], rgb).is_some());
    assert_eq!(
        profile_of(&[gamma(100_000)], gray).unwrap()[16..20],
        *b"GRAY"
    );
    // The same every time.
    assert!(profile_of(&[chunk(b"cICP", &[12, 13, 0, 1])], rgb) == Some(p3));
}

/// The first pixel of a one-colour PNG after conversion to sRGB.
fn converted(chunks: &[Vec<u8>], pixel: [u8; 3]) -> [u8; 3] {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, 4, 4);
    encoder.set_color(png::ColorType::Rgb);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&pixel.repeat(16)).unwrap();
    writer.finish().unwrap();
    out.splice(33..33, chunks.concat());
    let out = btrimg::from_bytes(out).to_srgb(true).to_bytes().unwrap();
    let mut reader = png::Decoder::new(std::io::Cursor::new(out))
        .read_info()
        .unwrap();
    let row = reader.next_row().unwrap().unwrap();
    row.data()[..3].try_into().unwrap()
}

#[test]
fn colour_chunks_are_used_for_conversion() {
    let near = |a: [u8; 3], b: [u8; 3]| {
        assert!(
            a.iter().zip(b).all(|(a, b)| a.abs_diff(b) <= 1),
            "{a:?} {b:?}"
        );
    };
    // Linear light of a fifth is 124 in sRGB.
    let linear = chunk(b"gAMA", &words(&[100_000]));
    near(converted(&[linear], [51; 3]), [124; 3]);
    // Worked out with the matrices of both colour spaces.
    let code = chunk(b"cICP", &[12, 13, 0, 1]);
    near(converted(&[code], [155, 98, 54]), [165, 95, 43]);
    let gamma = chunk(b"gAMA", &words(&[45455]));
    let chunks = [gamma, chunk(b"cHRM", &words(&P3))];
    // The curve is a plain power here, which is darker in the shadows.
    near(converted(&chunks, [155, 98, 54]), [166, 94, 39]);
}

#[test]
fn fit_does_not_matter_for_metadata() {
    let image = btrimg::from_bytes(with_everything())
        .keep_metadata(true)
        .resize(9, 9, Fit::Pad)
        .jpeg(70)
        .to_bytes()
        .unwrap();
    assert!(has(&image, "Somebo"));
}
