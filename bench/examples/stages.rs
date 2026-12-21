//! Time decode paths on their own: stages <in.jpg>
use std::{fs::File, hint::black_box, io::BufReader, time::Instant};
use zune_jpeg::{
    zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions},
    JpegDecoder, RawImcuRowStatus, ScanlineReadStatus,
};

fn time(name: &str, mut f: impl FnMut()) {
    let mut t: Vec<f64> = (0..7)
        .map(|_| {
            let s = Instant::now();
            f();
            s.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(f64::total_cmp);
    println!("{name:34} {:.1} ms", t[3]);
}

macro_rules! rows {
    ($reader:expr, $cs:expr, $n:expr) => {{
        let mut d = JpegDecoder::new_with_options(
            $reader,
            DecoderOptions::default().jpeg_set_out_colorspace($cs),
        );
        d.decode_headers().unwrap();
        let len = d.dimensions().unwrap().0 * 3;
        let mut buf = vec![0u8; len * $n];
        let mut s = d.scanline_output();
        while let ScanlineReadStatus::RowsProcessed { .. } =
            s.read_scanlines(&mut buf, len).unwrap()
        {
            black_box(&buf);
        }
    }};
}

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let data = std::fs::read(&path).unwrap();
    for (n, cs) in [("rgb", ColorSpace::RGB), ("ycbcr", ColorSpace::YCbCr)] {
        time(&format!("whole {n}, memory"), || {
            black_box(
                JpegDecoder::new_with_options(
                    ZCursor::new(&data),
                    DecoderOptions::default().jpeg_set_out_colorspace(cs),
                )
                .decode()
                .unwrap(),
            );
        });
        for strip in [8, 16, 64] {
            time(&format!("rows/{strip} {n}, memory"), || {
                rows!(ZCursor::new(&data), cs, strip)
            });
        }
        time(&format!("rows/16 {n}, BufReader 8K"), || {
            rows!(BufReader::new(File::open(&path).unwrap()), cs, 16)
        });
        time(&format!("rows/16 {n}, BufReader 256K"), || {
            rows!(
                BufReader::with_capacity(1 << 18, File::open(&path).unwrap()),
                cs,
                16
            )
        });
    }
    time("raw planes, memory", || {
        let mut d = JpegDecoder::new(ZCursor::new(&data));
        d.decode_headers().unwrap();
        let mut raw = d.raw_output();
        let n = raw.num_components().unwrap();
        let layout = raw.layout().unwrap();
        let strides: Vec<usize> = layout[..n].iter().map(|p| p.stride).collect();
        let mut store: Vec<Vec<u8>> =
            layout[..n].iter().map(|p| vec![0; p.stride * p.vertical_sampling_factor * 8]).collect();
        let mut planes: Vec<&mut [u8]> = store.iter_mut().map(Vec::as_mut_slice).collect();
        while let RawImcuRowStatus::RowReady { .. } = raw.decode_next_imcu_row(&mut planes, &strides).unwrap() {
            black_box(&planes);
        }
    });
}
