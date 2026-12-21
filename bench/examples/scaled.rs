//! Time reduced-size decoding on its own: scaled <in.jpg>
use std::{hint::black_box, time::Instant};
use zune_jpeg::{zune_core::bytestream::ZCursor, JpegDecoder, JpegScale};
const SCALES: [JpegScale; 7] = {
    use JpegScale::*;
    [Eighth, Quarter, ThreeEighths, Half, FiveEighths, ThreeQuarters, SevenEighths]
};

fn main() {
    let data = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    for n in 1..=8 {
        let Some(scale) = SCALES.iter().find(|s| s.numerator() * 8 == n * s.denominator()) else { continue };
        let mut t = Vec::new();
        let mut size = (0, 0);
        for _ in 0..5 {
            let s = Instant::now();
            let mut d = JpegDecoder::new(ZCursor::new(&data));
            d.decode_headers().unwrap();
            size = d.scaled_dimensions(*scale).unwrap();
            let mut out = vec![0; d.scaled_output_buffer_size(*scale).unwrap()];
            d.decode_scaled_into(*scale, &mut out).unwrap();
            black_box(out);
            t.push(s.elapsed().as_secs_f64() * 1e3);
        }
        t.sort_by(f64::total_cmp);
        println!("{n}/8 {size:?}: {:.1} ms", t[2]);
    }
}
