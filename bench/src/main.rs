//! bench run <btrimg|image> <runs> <in> <out> <width> <height> <quality>
//! bench parallel <btrimg|image> <threads> <images> <in> <width> <height> <quality>
//! bench psnr <in> <width> <height> <candidate>...
//!
//! Output is PNG or JPEG by extension; PNG ignores the quality.
//! `run` prints: median wall ms, CPU ms per run, peak RSS in MB.
//! `parallel` prints: images per second, peak RSS in MB.

use std::fs;
use std::time::Instant;

use fast_image_resize::images::Image;
use fast_image_resize::{PixelType, ResizeOptions, Resizer};

fn whole_image(input: &str, w: u32, h: u32) -> Vec<u8> {
    let rgb = image::open(input).unwrap().into_rgb8();
    let src =
        Image::from_vec_u8(rgb.width(), rgb.height(), rgb.into_raw(), PixelType::U8x3).unwrap();
    let mut dst = Image::new(w, h, PixelType::U8x3);
    // The default filter is Lanczos3 convolution.
    Resizer::new()
        .resize(&src, &mut dst, &ResizeOptions::new())
        .unwrap();
    dst.into_vec()
}

fn run_image(input: &str, output: &str, w: u32, h: u32, quality: u8) {
    let pixels = whole_image(input, w, h);
    if output.ends_with(".png") {
        return image::save_buffer(output, &pixels, w, h, image::ColorType::Rgb8).unwrap();
    }
    let mut enc = jpeg_encoder::Encoder::new_file(output, quality).unwrap();
    enc.set_chroma_subsampling_method(jpeg_encoder::ChromaSubsamplingMethod::Average);
    enc.encode(&pixels, w as u16, h as u16, jpeg_encoder::ColorType::Rgb)
        .unwrap();
}

fn run_btrimg(input: &str, output: &str, w: u32, h: u32, quality: u8) {
    let p = btrimg::open(input).resize(w, h, btrimg::Fit::Fill);
    // PNG output is chosen by the file extension.
    let p = if output.ends_with(".png") {
        p
    } else {
        p.jpeg(quality)
    };
    p.save(output).unwrap();
}

fn peak_rss_mb() -> f64 {
    let status = fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with("VmHWM")).unwrap();
    line.split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<f64>()
        .unwrap()
        / 1024.0
}

fn cpu_ms() -> f64 {
    let stat = fs::read_to_string("/proc/self/stat").unwrap();
    let f: Vec<&str> = stat
        .rsplit(')')
        .next()
        .unwrap()
        .split_whitespace()
        .collect();
    // utime + stime, in 10 ms ticks.
    (f[11].parse::<f64>().unwrap() + f[12].parse::<f64>().unwrap()) * 10.0
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let n = |i: usize| args[i].parse::<u32>().unwrap();
    match args[0].as_str() {
        "run" => {
            let f = match args[1].as_str() {
                "btrimg" => run_btrimg,
                "image" => run_image,
                other => panic!("unknown pipeline {other}"),
            };
            let runs = n(2);
            let cpu = cpu_ms();
            let mut times: Vec<f64> = (0..runs)
                .map(|_| {
                    let t = Instant::now();
                    f(&args[3], &args[4], n(5), n(6), n(7) as u8);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            let cpu = (cpu_ms() - cpu) / f64::from(runs);
            times.sort_by(f64::total_cmp);
            println!(
                "{:.1} {:.0} {:.1}",
                times[times.len() / 2],
                cpu,
                peak_rss_mb()
            );
        }
        "parallel" => {
            let f = if args[1] == "btrimg" {
                run_btrimg
            } else {
                run_image
            };
            let next = std::sync::atomic::AtomicU32::new(0);
            let t = Instant::now();
            std::thread::scope(|s| {
                for i in 0..n(2) {
                    let (args, next) = (&args, &next);
                    s.spawn(move || {
                        let out = std::env::temp_dir().join(format!("btrimg-bench-{i}.jpg"));
                        while next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < n(3) {
                            f(&args[4], out.to_str().unwrap(), n(5), n(6), n(7) as u8);
                        }
                        fs::remove_file(out).unwrap();
                    });
                }
            });
            println!(
                "{:.1} img/s, {:.1} MB",
                f64::from(n(3)) / t.elapsed().as_secs_f64(),
                peak_rss_mb()
            );
        }
        "psnr" => {
            let reference = whole_image(&args[1], n(2), n(3));
            for path in &args[4..] {
                let got = image::open(path).unwrap().into_rgb8().into_raw();
                assert_eq!(got.len(), reference.len());
                let sse: f64 = got
                    .iter()
                    .zip(&reference)
                    .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
                    .sum();
                let psnr = 10.0 * (255.0f64.powi(2) * reference.len() as f64 / sse).log10();
                println!(
                    "{psnr:.2} dB  {} KB  {path}",
                    fs::metadata(path).unwrap().len() / 1024
                );
            }
        }
        _ => panic!("see the top of main.rs"),
    }
}
