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

```sh
cargo add btrimg --git https://github.com/M4vm/btrimg
```

Several sizes from one decode:

```rust
use btrimg::{Fit, Output};

btrimg::open("in.jpg").save_many([
    ("large.jpg", Output::new().resize(1600, 1600, Fit::Inside)),
    ("thumb.jpg", Output::new().resize(200, 200, Fit::Cover)),
])?;
```

**Status: early.** Not yet on crates.io, and the API may still change. Needs Rust 1.88 or newer.

## Features

- Reads and writes JPEG and PNG
- Lanczos3 resize that fits inside a box, covers it, or stretches to it
- Makes several sizes from one decode, each with its own format and quality
- Crop
- Can leave small images at their size instead of enlarging them
- Reads the size, format and orientation of a file without decoding it
- Turns photos upright from their EXIF orientation
- Handles transparency correctly, with a background colour for JPEG output
- Keeps colour profiles, so wide-gamut photos (such as Display P3 from recent
  phones) look right, or converts the colours to sRGB with `to_srgb(true)`,
  including CMYK photos from print
- Refuses images over a pixel or memory limit before decoding them. By default
  that is 268 megapixels or 512 MiB; change it with `max_pixels` and `max_memory`.

## Results

24 MP photos on an Intel i5-1135G7 laptop (4 cores, 8 threads). `image` means
`image` 0.25.10 + `fast_image_resize` 6.2 + `jpeg-encoder` 0.7.1; sharp is
0.35.6 with one thread per image. JPEG quality is 80. Times are medians.

| Task | btrimg | `image` | sharp |
|---|---|---|---|
| JPEG to JPEG, 800x533 | 46 ms, 5 MB | 118 ms, 84 MB | 77 ms, 99 MB |
| JPEG to JPEG, 3000x2000 | 124 ms, 6 MB | 202 ms, 125 MB | 165 ms, 239 MB |
| Progressive JPEG to JPEG, 800x533 | 73 ms, 14 MB | 345 ms, 153 MB | 243 ms, 190 MB |
| PNG to PNG, 800x533 | 276 ms, 6 MB | 264 ms, 84 MB | 291 ms, 143 MB |
| JPEG to JPEG, 800x533, 8 at once | 108 img/s, 9 MB | 35 img/s, 641 MB | 62 img/s, 255 MB |

The JPEG has its colour stored at half size (4:2:0), as phones and most
software do. Memory is the peak for the whole
process; about 70 MB of sharp's figure is Node itself.

JPEGs are partly shrunk while they are decoded when the output is much smaller,
as sharp does too. For progressive ones that also skips the scans that add the
last bit of precision. On test photos the difference from an exact resize was 40
to 56 dB, against 31 to 35 dB for saving at quality 80. Turn it off with
`fast_shrink(false)`.

Run them yourself with the programs in `bench/`; usage is at the top of each
file. Laptops slow down when hot, so pause between runs.

## When it needs more memory

Some files cannot be read in rows, so these cases hold a whole image. Figures
are for 24 MP:

| Case | Memory |
|---|---|
| Progressive JPEG, or one with a scan per colour, resized to 800 px | 10 MB |
| The same, resized to over about 30% of the width | 76 MB (150 MB if colour is stored at full size) |
| The same, not resized | 140 MB (double if colour is stored at full size) |
| Interlaced PNG | 70 MB |
| Converting to sRGB | 8 MB, by estimate |
| Several sizes at once | all but the largest output |
| Photo stored rotated, when resized | the size of the output |
| Photo stored rotated, at full size | 70 MB |

`max_memory` counts all of these before decoding starts.

## Known limits

- Without `to_srgb`, CMYK photos are converted by a simple formula that ignores
  their profile, so the colours can be well off.
- Profiles that do not match the output or are over 4 MB are dropped.
- Other metadata is dropped, including the PNG chunks that describe colour
  without a profile (`gAMA`, `cHRM`, `cICP`).
- PNG output is always 8 bits per channel and never uses a palette.
- Fast code exists for x86-64 with AVX2 and for 64-bit ARM. The ARM version is
  tested but has not been benchmarked. Other CPUs use slower portable code.
- Unusual JPEGs (CMYK, irregular scans) use a slower decoder, `zune-jpeg`. So do
  progressive ones that are not resized.
- Damage in a part of a progressive JPEG that the output does not need goes
  unnoticed.
- One thread per image. Run several pipelines at once to use more cores.

## Fuzzing

```sh
cargo +nightly fuzz run pipeline fuzz/corpus/pipeline fuzz/seeds
```

## Licence

MIT. The `jpeg-encoder` dependency is also covered by the IJG licence: this
software is based in part on the work of the Independent JPEG Group.
