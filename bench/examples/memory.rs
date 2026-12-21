//! memory <in> <jpg|png> [<width> <height>]
//!
//! Prints the smallest `max_memory` that accepts the image next to the memory
//! the process really used.
use btrimg::{Error, Fit};
use std::io::{self, Write};

/// Fails at once, so only the up-front check runs.
struct Refuse;
impl Write for Refuse {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::other("stop"))
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pipeline = |limit: u64| {
        let p = btrimg::open(&args[0]).max_memory(limit);
        let p = if args[1] == "png" {
            p.png()
        } else {
            p.jpeg(80)
        };
        match args.get(2) {
            Some(w) => p.resize(w.parse().unwrap(), args[3].parse().unwrap(), Fit::Inside),
            None => p,
        }
    };
    let (mut low, mut high) = (0u64, 4 << 30);
    while high - low > 1024 {
        let mid = (low + high) / 2;
        match pipeline(mid).write_to(Refuse) {
            Err(Error::LimitExceeded(_)) => low = mid,
            _ => high = mid,
        }
    }
    let peak = || {
        let s = std::fs::read_to_string("/proc/self/status").unwrap();
        let line = s
            .lines()
            .find(|l| l.starts_with("VmHWM"))
            .unwrap()
            .to_owned();
        line.split_whitespace()
            .nth(1)
            .unwrap()
            .parse::<f64>()
            .unwrap()
            / 1024.0
    };
    let before = peak();
    pipeline(high).write_to(io::sink()).unwrap();
    println!(
        "claimed {:.1} MB, used {:.1} MB",
        high as f64 / 1048576.0,
        peak() - before
    );
}
