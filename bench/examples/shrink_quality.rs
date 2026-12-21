//! What `fast_shrink` costs in quality: shrink_quality <in.jpg> <width>...
//! PSNR between the two settings before any JPEG saving, and as a scale, what
//! saving at quality 80 does to the exact one. The last line of each is a crop.
use btrimg::Fit;

fn pixels(data: Vec<u8>) -> Vec<u8> {
    image::load_from_memory(&data)
        .unwrap()
        .into_rgb8()
        .into_raw()
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let square = |(a, b): (&u8, &u8)| (f64::from(*a) - f64::from(*b)).powi(2);
    let sum: f64 = a.iter().zip(b).map(square).sum();
    10.0 * (65025.0 * a.len() as f64 / sum).log10()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let data = std::fs::read(&args[0]).unwrap();
    for width in args[1..].iter().map(|w| w.parse().unwrap()) {
        for crop in [false, true] {
            let make = |fast: bool| {
                let p = btrimg::from_bytes(&data[..]).fast_shrink(fast);
                let p = if crop {
                    p.crop(333, 777, 2001, 1501)
                } else {
                    p
                };
                p.resize(width, 65_535, Fit::Inside)
            };
            let exact = pixels(make(false).png().to_bytes().unwrap());
            let fast = pixels(make(true).png().to_bytes().unwrap());
            let saved = pixels(make(false).jpeg(80).to_bytes().unwrap());
            println!(
                "{width}{}: fast_shrink {:.1} dB, saving at quality 80 {:.1} dB",
                if crop { " of a crop" } else { "" },
                psnr(&fast, &exact),
                psnr(&saved, &exact)
            );
        }
    }
}
