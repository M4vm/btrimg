//! Several sizes from one decode against one pipeline each: sizes <in>
use btrimg::{Fit, Output};
use std::time::Instant;

fn main() {
    let input = std::env::args().nth(1).unwrap();
    let sizes = [2000, 1200, 800, 400, 200];
    let median = |f: &dyn Fn()| {
        let mut t: Vec<f64> = (0..11)
            .map(|_| {
                let s = Instant::now();
                f();
                s.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        t.sort_by(f64::total_cmp);
        t[5]
    };
    for n in [1, 3, 5] {
        let sizes = &sizes[sizes.len() - n..];
        let many = median(&|| {
            let outputs = sizes
                .iter()
                .map(|&s| Output::new().resize(s, s, Fit::Inside));
            btrimg::open(&input).to_bytes_many(outputs).unwrap();
        });
        let each = median(&|| {
            for &s in sizes {
                btrimg::open(&input)
                    .resize(s, s, Fit::Inside)
                    .to_bytes()
                    .unwrap();
            }
        });
        println!("{sizes:?}: together {many:.0} ms, one by one {each:.0} ms");
    }
}
