# btrimg

Image processing for Rust that works a few rows at a time instead of loading
the whole picture, so memory use stays low and predictable.

```rust
use btrimg::Fit;

btrimg::open("in.jpg")
    .resize(800, 800, Fit::Inside)
    .jpeg(80)
    .save("out.jpg")?;
```

**Status: early proof of concept.** It reads and writes JPEG and resizes with a
Lanczos3 filter. The API will change.

## Results

24 MP baseline JPEG to JPEG at quality 80, on an Intel i5-1135G7 (4 cores, 8
threads). `image` means `image` 0.25.10 + `fast_image_resize` 6.2 +
`jpeg-encoder` 0.7.1; sharp is 0.35.6 with one thread. Median of 9 runs.

| Photo and output size | btrimg | `image` | sharp |
|---|---|---|---|
| A, 800x533 | 150 ms, 6 MB | 144 ms, 84 MB | 123 ms, 101 MB |
| A, 3000x2000 | 218 ms, 6 MB | 228 ms, 125 MB | 209 ms, 142 MB |
| B, 800x533 | 204 ms, 6 MB | 198 ms, 87 MB | 197 ms, 95 MB |
| B, 3000x2000 | 268 ms, 6 MB | 279 ms, 125 MB | 587 ms, 146 MB |
| A, 800x533, 8 at once | 17.4 img/s, 17 MB | 19.2 img/s, 641 MB | 26.0 img/s, 399 MB |

Memory is the peak for the whole process handling one image (or 80 images in
the last row). About 70 MB of sharp's figure is Node itself.

Run them yourself with the programs in `bench/`; usage is at the top of each file.

## Known limits

- Progressive JPEGs work but need memory for the whole image: 144 MB at 24 MP.
- EXIF orientation is not applied, and metadata and colour profiles are dropped.
- Inputs over 16384 px per side are rejected.
- SIMD is x86-64 AVX2 only so far. Other CPUs use slower portable code.

## Licence

MIT. The `jpeg-encoder` dependency is also covered by the IJG licence: this
software is based in part on the work of the Independent JPEG Group.
