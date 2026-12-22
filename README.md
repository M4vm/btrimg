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

- Reads and writes JPEG, PNG, WebP and GIF, all without C code. AVIF is there
  too with the feature `avif`
- WebP with or without loss, and PNG with 8 or 16 bits per channel or a palette
- Moving GIF and WebP pictures: keeps all frames with `animated(true)`, and turns
  one kind into the other
- Lanczos3 resize that fits inside a box, covers it, fills it up with
  borders, or stretches to it
- Makes several sizes from one decode, each with its own format and quality
- Crop
- Rotates by quarter turns, flips, and adds borders or fills up to an exact size
- Puts logos or watermarks on top, at any of nine places or tiled
- Blurs, sharpens, and makes pictures gray
- Can leave small images at their size instead of enlarging them
- Reads the size, format and orientation of a file without decoding it
- Turns photos upright from their EXIF orientation
- Handles transparency correctly, with a background colour for JPEG output
- Keeps colour profiles, so wide-gamut photos (such as Display P3 from recent
  phones) look right, or converts the colours to sRGB with `to_srgb(true)`,
  including CMYK photos from print
- Can keep EXIF and XMP with `keep_metadata(true)`, corrected for the new size
  and orientation
- Refuses images over a pixel or memory limit before decoding them. By default
  that is 268 megapixels or 512 MiB; change it with `max_pixels` and `max_memory`.

## AVIF

```sh
cargo add btrimg --git https://github.com/M4vm/btrimg --features avif
```

This adds `heifer-av1-dec` and `heifer-av1-enc`, which are also written in Rust
alone. They are off by default because they are young and mostly the work of one
person, and because AVIF needs the whole picture in memory.

## Node.js

`node/` has bindings, which are not on npm yet. They need Rust to build:

```sh
cd node && npm run build    # add `-- --features avif` for AVIF
```

```js
const { open, output } = require('./node');

await open('in.jpg').resize(800, 600, 'cover').webp(80).save('out.webp');
const [large, small] = await open(upload).jpeg().toBuffers([
  output().resize(1600, 1600),
  output().resize(200, 200, 'cover'),
]);
```

The work runs on Node's own background threads (4 unless `UV_THREADPOOL_SIZE`
says otherwise). `index.d.ts` lists everything.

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

The JPEG encoder is our own too. At the same settings it writes the same image
data as libjpeg-turbo, bit for bit, in about the same time. The table was made
before it replaced the `jpeg-encoder` crate, so large JPEGs are faster now: 24 MP
at full size takes about 40% of the time it did.

WebP files were 17% to 39% smaller than JPEGs at the same quality setting on two
photos in different sizes (the pictures are not equally sharp), but slower to make: 24 MP to 800x533 took 143 to 213 ms
in 5 MB, and to 3000x2000 about 1.1 s in 9 MB. The encoder is our own. On ten
photos of the Kodak set and three wallpapers, its files were 2.6% smaller than
those of libwebp's default method at equal PSNR and 2.8% at equal SSIM, in about
the same time and a fraction of the memory.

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
| Reading WebP | 9 MB in all for a lossy file of 2 MB, 13 MB if it is transparent, 32 MB for a lossless one of 23 MB. The file itself is held in memory |
| Writing WebP | about the size of the file. `max_memory` counts 2 bytes per output pixel, or 8 if it may be transparent |
| Writing WebP without loss | 109 MB in all for a photo |
| Reading or writing AVIF | the whole picture. Writing took 250 MB in all at the fast speed and 333 MB at the medium one |
| Writing GIF | the whole output |
| Moving pictures | a few whole frames, and for WebP output the finished file |
| Overlays | the size of what is put on top |
| Converting to sRGB | 8 MB, by estimate |
| Several sizes at once | all but the largest output |
| Photo stored rotated, or rotated on request, when resized | the size of the output |
| The same, at full size | 70 MB |

`max_memory` counts all of these before decoding starts.

## Known limits

- Without `to_srgb`, CMYK photos are converted by a simple formula that ignores
  their profile, so the colours can be well off.
- Profiles that do not match the output or are over 4 MB are dropped.
- Without `keep_metadata`, EXIF and XMP are dropped. GIF output has neither them
  nor a profile, so its colours are converted to sRGB.
- WebP is limited to 16383 px per side.
- 16 bits per channel are only kept from PNG to PNG, with `png16()`. All else has 8.
- Pixels in GIF output are either transparent or not. Each frame has up to 256
  colours.
- Moving AVIF and PNG pictures are read as still ones.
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

MIT. Parts of the WebP encoder come from the WebM project, see `LICENSE-WebM`.
