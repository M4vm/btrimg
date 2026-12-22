//! webp_in <in.webp> <width> <height>: time and peak memory of reading WebP.
use btrimg::Fit;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let n = |i: usize| args[i].parse::<u32>().unwrap();
    let mut times: Vec<f64> = (0..5)
        .map(|_| {
            let start = Instant::now();
            let p = btrimg::open(&args[0]).resize(n(1), n(2), Fit::Inside);
            p.jpeg(80).to_bytes().unwrap();
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    times.sort_by(f64::total_cmp);
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let peak = status.lines().find(|l| l.starts_with("VmHWM"));
    println!("{:.0} ms, {}", times[2], peak.unwrap_or(""));
}
