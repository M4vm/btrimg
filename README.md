# btrimg

Image processing for Rust that works a few rows at a time instead of loading
the whole picture, so memory use stays low and predictable. Made for servers
that resize uploads.

```rust
use btrimg::Fit;

btrimg::open("in.jpg")
    .crop(100, 100, 3000, 2000)
    .resize(800, 600, Fit::Cover)
    .jpeg(80)
    .save("out.jpg")?;
```

**Status: early.** Not yet published, and the API may still change.

## Features

- Reads and writes JPEG and PNG
- Lanczos3 resize that fits inside a box, covers it, or stretches to it
- Crop
- Turns photos upright from their EXIF orientation
- Handles transparency correctly, with a background colour for JPEG output
- Refuses images over a pixel or memory limit before decoding them. By default
  that is 268 megapixels or 512 MiB; change it with `max_pixels` and `max_memory`.

## Results

One 24 MP photo at a time, on an Intel i5-1135G7 (4 cores, 8 threads). `image`
means `image` 0.25.10 + `fast_image_resize` 6.2 + `jpeg-encoder` 0.7.1; sharp is
0.35.6 with one thread. JPEG quality is 80. Times are medians.

| Task | btrimg | `image` | sharp |
|---|---|---|---|
| JPEG to JPEG, 800x533 | 150 ms, 6 MB | 146 ms, 84 MB | 123 ms, 101 MB |
| JPEG to JPEG, 3000x2000 | 220 ms, 6 MB | 232 ms, 125 MB | 209 ms, 142 MB |
| PNG to PNG, 800x533 | 305 ms, 5 MB | 269 ms, 84 MB | 297 ms, 141 MB |
| JPEG to JPEG, 800x533, 8 at once | 17.4 img/s, 17 MB | 19.2 img/s, 641 MB | 26.0 img/s, 399 MB |

Memory is the peak for the whole process. About 70 MB of sharp's figure is Node
itself.

Run them yourself with the programs in `bench/`; usage is at the top of each file.

## When it needs more memory

Some files cannot be read in rows, so these cases hold a whole image. Figures
are for 24 MP:

| Case | Memory |
|---|---|
| Progressive JPEG, or JPEG with one scan per colour | 140 MB (275 MB without chroma subsampling) |
| Interlaced PNG | 70 MB |
| Photo stored rotated, when resized | the size of the output |
| Photo stored rotated, at full size | 70 MB |

`max_memory` counts all of these before decoding starts.

## Known limits

- Metadata and colour profiles are dropped, so wide-gamut photos (such as
  Display P3 from recent phones) look slightly dull.
- PNG output is always 8 bits per channel and never uses a palette.
- SIMD is x86-64 AVX2 only so far. Other CPUs use slower portable code.
- One thread per image. Run several pipelines at once to use more cores.

## Fuzzing

```sh
cargo +nightly fuzz run pipeline fuzz/corpus/pipeline fuzz/seeds
```

## Licence

MIT. The `jpeg-encoder` dependency is also covered by the IJG licence: this
software is based in part on the work of the Independent JPEG Group.
