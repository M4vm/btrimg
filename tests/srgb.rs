//! Conversion to sRGB, against colours worked out here from the definitions.
use btrimg::{Fit, Output};
use jpeg_encoder::{ColorType, Encoder, SamplingFactor};
use moxcms::ColorProfile;

const COLOURS: [[u8; 3]; 6] = [
    [200, 100, 50],
    [90, 160, 120],
    [128, 128, 128],
    [255, 255, 255],
    [40, 60, 90],
    [180, 170, 60],
];

/// Display P3 to sRGB. Both have the same curve and white.
fn p3_to_srgb(rgb: [u8; 3]) -> [f64; 3] {
    let [r, g, b] = rgb.map(|v| {
        let v = f64::from(v) / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    });
    [
        1.2249401 * r - 0.2249404 * g,
        -0.0420569 * r + 1.0420571 * g,
        -0.0196376 * r - 0.0786361 * g + 1.0982735 * b,
    ]
    .map(|v| {
        let v = v.clamp(0.0, 1.0);
        let v = if v <= 0.0031308 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        v * 255.0
    })
}

fn assert_close(got: &[u8], want: [f64; 3], tolerance: f64) {
    for (g, w) in got.iter().zip(want) {
        assert!((f64::from(*g) - w).abs() <= tolerance, "{got:?}, {want:?}");
    }
}

/// Vertical stripes 32 pixels wide, one for each colour.
fn stripes(colours: &[impl AsRef<[u8]>]) -> Vec<u8> {
    let row: Vec<u8> = colours.iter().flat_map(|c| c.as_ref().repeat(32)).collect();
    row.repeat(32)
}

fn png(color: png::ColorType, width: usize, data: &[u8], icc: Option<Vec<u8>>) -> Vec<u8> {
    let mut out = Vec::new();
    let mut info = png::Info::with_size(width as u32, 32);
    info.color_type = color;
    info.bit_depth = png::BitDepth::Eight;
    info.icc_profile = icc.map(Into::into);
    let encoder = png::Encoder::with_info(&mut out, info).unwrap();
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(data).unwrap();
    writer.finish().unwrap();
    out
}

fn jpeg(color: ColorType, width: usize, data: &[u8], icc: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = Encoder::new(&mut out, 100);
    encoder.set_sampling_factor(SamplingFactor::F_1_1);
    encoder.add_icc_profile(icc).unwrap();
    encoder.encode(data, width as u16, 32, color).unwrap();
    out
}

/// Width, channels, samples, and whether there is a profile.
fn read(data: &[u8]) -> (usize, usize, Vec<u8>, bool) {
    let mut reader = png::Decoder::new(std::io::Cursor::new(data))
        .read_info()
        .unwrap();
    let mut out = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut out).unwrap();
    let profile = reader.info().icc_profile.is_some();
    (info.width as usize, info.color_type.samples(), out, profile)
}

/// The middle of each stripe, from a PNG.
fn middles(data: &[u8], count: usize) -> Vec<Vec<u8>> {
    let (width, channels, pixels, profile) = read(data);
    assert!(!profile);
    let rows = pixels.len() / width / channels;
    let row = &pixels[rows / 2 * width * channels..][..width * channels];
    (0..count)
        .map(|i| row[(2 * i + 1) * width / (2 * count) * channels..][..channels].to_vec())
        .collect()
}

#[test]
fn wide_colours_become_srgb() {
    let p3 = ColorProfile::new_display_p3().encode().unwrap();
    let data = stripes(&COLOURS);
    let width = COLOURS.len() * 32;
    let to_png = Output::new().png();
    let outputs = [
        to_png,
        to_png.resize(96, 96, Fit::Inside),
        Output::new().resize(150, 90, Fit::Inside).jpeg(100),
    ];
    for src in [
        jpeg(ColorType::Rgb, width, &data, &p3),
        png(png::ColorType::Rgb, width, &data, Some(p3.clone())),
    ] {
        let start = || btrimg::from_bytes(&src[..]).to_srgb(true);
        let mut images = start().to_bytes_many(outputs).unwrap();
        // On its own it goes another way.
        images.extend(start().to_bytes_many([outputs[0]]).unwrap());
        images.extend(start().to_bytes_many([outputs[2]]).unwrap());
        for image in images {
            let image = if image.starts_with(b"\x89PNG") {
                image
            } else {
                btrimg::from_bytes(image).png().to_bytes().unwrap()
            };
            for (got, colour) in middles(&image, COLOURS.len()).iter().zip(COLOURS) {
                assert_close(got, p3_to_srgb(colour), 3.5);
            }
        }
        // Off, nothing changes.
        let kept = btrimg::from_bytes(&src[..]).png().to_bytes().unwrap();
        let (_, _, pixels, profile) = read(&kept);
        assert!(profile);
        assert_close(&pixels[16 * 3..], COLOURS[0].map(f64::from), 2.0);
    }
}

#[test]
fn transparency_stays_and_the_background_is_srgb() {
    let p3 = ColorProfile::new_display_p3().encode().unwrap();
    let data = stripes(&[[200, 100, 50, 255], [200, 100, 50, 0]]);
    let src = png(png::ColorType::Rgba, 64, &data, Some(p3));
    let start = || {
        btrimg::from_bytes(&src[..])
            .to_srgb(true)
            .background([250, 20, 20])
    };
    let want = p3_to_srgb([200, 100, 50]);
    let out = middles(&start().to_bytes().unwrap(), 2);
    assert_close(&out[0], want, 1.5);
    assert_eq!((out[0][3], out[1][3]), (255, 0));

    let small = Output::new().resize(32, 32, Fit::Inside).jpeg(100);
    let same = Output::new().jpeg(100);
    for outputs in [vec![small], vec![same], vec![small, same]] {
        for image in start().to_bytes_many(outputs).unwrap() {
            let image = btrimg::from_bytes(image).png().to_bytes().unwrap();
            let out = middles(&image, 2);
            assert_close(&out[0], want, 4.0);
            assert_close(&out[1], [250.0, 20.0, 20.0], 4.0);
        }
    }
}

#[test]
fn gray_curves_are_converted() {
    let levels = [[0], [60], [128], [200], [255]];
    let gamma = ColorProfile::new_gray_with_gamma(1.0).encode().unwrap();
    let data = stripes(&levels);
    for src in [
        jpeg(ColorType::Luma, 160, &data, &gamma),
        png(png::ColorType::Grayscale, 160, &data, Some(gamma.clone())),
    ] {
        let out = btrimg::from_bytes(src).to_srgb(true).png();
        let out = middles(&out.to_bytes().unwrap(), 5);
        for (got, [level]) in out.iter().zip(levels) {
            let v = f64::from(level) / 255.0;
            let want = (1.055 * v.powf(1.0 / 2.4) - 0.055).max(0.0) * 255.0;
            assert_eq!(got.len(), 1);
            assert!((f64::from(got[0]) - want).abs() <= 1.5, "{got:?} {want}");
        }
    }
}

#[test]
fn srgb_and_unmarked_images_do_not_change() {
    let data = stripes(&COLOURS);
    let srgb = ColorProfile::new_srgb().encode().unwrap();
    for icc in [None, Some(srgb)] {
        let src = png(png::ColorType::Rgb, COLOURS.len() * 32, &data, icc);
        let out = btrimg::from_bytes(src).to_srgb(true).to_bytes().unwrap();
        let (_, _, pixels, profile) = read(&out);
        assert!(pixels == data && !profile);
    }
    // One that cannot be read is kept, as without the conversion.
    let mut broken = vec![0; 200];
    broken[..4].copy_from_slice(&200u32.to_be_bytes());
    broken[16..20].copy_from_slice(b"RGB ");
    broken[36..40].copy_from_slice(b"acsp");
    let src = png(png::ColorType::Rgb, COLOURS.len() * 32, &data, Some(broken));
    let out = btrimg::from_bytes(src).to_srgb(true).to_bytes().unwrap();
    let (_, _, pixels, profile) = read(&out);
    assert!(pixels == data && profile);
}

/// A made-up press: a table with a Lab colour for each full combination of inks.
fn cmyk_profile() -> Vec<u8> {
    let mut table = b"mft1\0\0\0\0\x04\x03\x02\0".to_vec();
    for i in 0..9 {
        let one = if i % 4 == 0 { 1u32 << 16 } else { 0 };
        table.extend(one.to_be_bytes());
    }
    for _ in 0..4 {
        table.extend(0..=255u8);
    }
    for i in 0..16 {
        let [c, m, y, k] = [i & 8, i & 4, i & 2, i & 1].map(|b| f64::from(u8::from(b != 0)));
        let light = (100.0 - 35.0 * c - 40.0 * m - 8.0 * y) * (1.0 - k);
        let a = (-30.0 * c + 60.0 * m) * (1.0 - k);
        let b = (-40.0 * c + 70.0 * y) * (1.0 - k);
        table.extend([
            (light * 2.55).round() as u8,
            (a + 128.0) as u8,
            (b + 128.0) as u8,
        ]);
    }
    for _ in 0..3 {
        table.extend(0..=255u8);
    }
    let mut p = vec![0; 128];
    p[8] = 2;
    p[12..16].copy_from_slice(b"prtr");
    p[16..20].copy_from_slice(b"CMYK");
    p[20..24].copy_from_slice(b"Lab ");
    p[36..40].copy_from_slice(b"acsp");
    for (i, v) in [0xF6D6u32, 0x10000, 0xD32D].into_iter().enumerate() {
        p[68 + 4 * i..][..4].copy_from_slice(&v.to_be_bytes());
    }
    p.extend(1u32.to_be_bytes());
    p.extend(b"A2B0");
    p.extend(144u32.to_be_bytes());
    p.extend((table.len() as u32).to_be_bytes());
    p.extend(table);
    let len = p.len() as u32;
    p[..4].copy_from_slice(&len.to_be_bytes());
    p
}

#[test]
fn ink_goes_by_its_profile() {
    // No ink, black, cyan, magenta and yellow. The encoder stores them inverted,
    // as is usual.
    let inks: [[u8; 4]; 5] = [
        [0, 0, 0, 0],
        [0, 0, 0, 255],
        [255, 0, 0, 0],
        [0, 255, 0, 0],
        [0, 0, 255, 0],
    ];
    // Lab of (65, -30, -40), (60, 60, 0) and (92, 0, 70) in sRGB.
    let want = [
        [255.0, 255.0, 255.0],
        [0.0, 0.0, 0.0],
        [0.0, 174.7, 228.6],
        [236.0, 92.0, 147.5],
        [255.0, 229.9, 88.4],
    ];
    for (color, size) in [
        (ColorType::Cmyk, None),
        (ColorType::Cmyk, Some(80)),
        (ColorType::CmykAsYcck, None),
    ] {
        let src = jpeg(color, 160, &stripes(&inks), &cmyk_profile());
        let mut p = btrimg::from_bytes(&src[..]).to_srgb(true).png();
        if let Some(size) = size {
            p = p.resize(size, size, Fit::Inside);
        }
        for (got, want) in middles(&p.to_bytes().unwrap(), 5).iter().zip(want) {
            assert_close(got, want, 4.0);
        }
    }
}
