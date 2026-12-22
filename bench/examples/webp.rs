//! webp <in> <width> <height> <quality>
//!
//! Prints the time and size of WebP output, next to JPEG at quality 80, and the
//! peak memory of the WebP run.
use btrimg::Fit;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let n = |i: usize| args[i].parse::<u32>().unwrap();
    let resized = || btrimg::open(&args[0]).resize(n(1), n(2), Fit::Inside);
    for name in ["webp", "jpeg"] {
        let mut size = 0;
        let mut times: Vec<f64> = (0..5)
            .map(|_| {
                let start = Instant::now();
                let p = match name {
                    "webp" => resized().webp(n(3) as u8),
                    _ => resized().jpeg(80),
                };
                size = p.to_bytes().unwrap().len();
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let peak = status.lines().find(|l| l.starts_with("VmHWM"));
        println!(
            "{name}: {:.0} ms, {size} bytes, {}",
            times[2],
            peak.unwrap_or("")
        );
    }
}
