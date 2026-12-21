//! Time whole btrimg pipelines without file output: pipeline <in.jpg>
use btrimg::Fit;
use std::time::Instant;
fn time(name: &str, mut f: impl FnMut()) {
    let mut t: Vec<f64> = (0..9)
        .map(|_| {
            let s = Instant::now();
            f();
            s.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(f64::total_cmp);
    println!("{name:28} {:.1} ms", t[4]);
}
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let data = std::fs::read(&path).unwrap();
    for (w, h) in [(8, 5), (200, 133), (800, 533), (3000, 2000)] {
        time(&format!("{w}x{h} from file"), || {
            btrimg::open(&path)
                .resize(w, h, Fit::Fill)
                .to_bytes()
                .unwrap();
        });
        time(&format!("{w}x{h} from memory"), || {
            btrimg::from_bytes(&data[..])
                .resize(w, h, Fit::Fill)
                .to_bytes()
                .unwrap();
        });
    }
}
