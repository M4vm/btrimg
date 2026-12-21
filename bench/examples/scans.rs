//! Make a baseline JPEG with one scan per component: scans <in> <out>
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let i = image::open(&a[0]).unwrap().into_rgb8();
    let mut e = jpeg_encoder::Encoder::new_file(&a[1], 85).unwrap();
    e.set_optimized_huffman_tables(true);
    e.encode(
        &i,
        i.width() as u16,
        i.height() as u16,
        jpeg_encoder::ColorType::Rgb,
    )
    .unwrap();
}
