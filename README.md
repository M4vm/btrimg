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

24 MP photos on an Intel i5-1135G7 laptop (4 cores, 8 threads). `image` means
`image` 0.25.10 + `fast_image_resize` 6.2 + `jpeg-encoder` 0.7.1; sharp is
0.35.6 with one thread per image. JPEG quality is 80. Times are medians.

| Task | btrimg | `image` | sharp |
|---|---|---|---|
| JPEG to JPEG, 800x533 | 87 ms, 7 MB | 118 ms, 84 MB | 76 ms, 99 MB |
| JPEG to JPEG, 3000x2000 | 139 ms, 6 MB | 205 ms, 125 MB | 160 ms, 240 MB |
| Progressive JPEG to JPEG, 800x533 | 313 ms, 76 MB | 344 ms, 153 MB | 246 ms, 186 MB |
| PNG to PNG, 800x533 | 305 ms, 5 MB | 269 ms, 84 MB | 297 ms, 141 MB |
| JPEG to JPEG, 800x533, 8 at once | 53 img/s, 23 MB | 36 img/s, 641 MB | 61 img/s, 240 MB |

The JPEG has its colour stored at half size (4:2:0), as phones and most
software do. Photos without that gain less. Memory is the peak for the whole
process; about 70 MB of sharp's figure is Node itself.

Run them yourself with the programs in `bench/`; usage is at the top of each
file. Laptops slow down when hot, so pause between runs.

## When it needs more memory

Some files cannot be read in rows, so these cases hold a whole image. Figures
are for 24 MP:

| Case | Memory |
|---|---|
| Progressive JPEG, when resized | 70 MB (140 MB if colour is stored at full size) |
| Progressive JPEG at full size, or JPEG with one scan per colour | double that |
| Interlaced PNG | 70 MB |
| Photo stored rotated, when resized | the size of the output |
| Photo stored rotated, at full size | 70 MB |

`max_memory` counts all of these before decoding starts.

## Known limits

- Metadata and colour profiles are dropped, so wide-gamut photos (such as
  Display P3 from recent phones) look slightly dull.
- PNG output is always 8 bits per channel and never uses a palette.
- Fast code exists for x86-64 with AVX2 and for 64-bit ARM. The ARM version is
  tested but has not been benchmarked. Other CPUs use slower portable code.
- One thread per image. Run several pipelines at once to use more cores.

## Fuzzing

```sh
cargo +nightly fuzz run pipeline fuzz/corpus/pipeline fuzz/seeds
```

## Licence

MIT. The `jpeg-encoder` dependency is also covered by the IJG licence: this
software is based in part on the work of the Independent JPEG Group.
