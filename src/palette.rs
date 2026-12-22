//! Reduces an image to a palette of at most 256 colours.
//!
//! This takes two passes. A [`Histogram`] sees every row and picks the colours,
//! then a [`Mapper`] turns the rows into indices. Neither holds the image.
//!
//! The colours are found by splitting the cloud of all colours where that helps
//! the most, and improving the result with k-means.

use crate::row::PixelFormat;

/// A colour as a point. The distance between two of them is how different they
/// look, on average over a black and a white background.
///
/// With premultiplied colours, a difference shows as `dp` on black and `dp - da`
/// on white. The mean of the squares is `(dp - da / 2)^2 + da^2 / 4`, and there
/// are three channels to share the last part.
type Point = [f32; 4];

const ALPHA_WEIGHT: f32 = 0.866_025_4;

fn to_point([r, g, b, a]: [f32; 4]) -> Point {
    let opacity = a / 255.0;
    let channel = |c: f32| c * opacity - a / 2.0;
    [channel(r), channel(g), channel(b), a * ALPHA_WEIGHT]
}

fn from_point(p: Point, opaque: bool) -> [u8; 4] {
    let a = if opaque {
        255.0
    } else {
        (p[3] / ALPHA_WEIGHT).clamp(0.0, 255.0)
    };
    if a < 0.5 {
        return [0; 4];
    }
    // `as` keeps it within 0 to 255.
    let channel = |c: f32| ((c + a / 2.0) * 255.0 / a).round() as u8;
    [channel(p[0]), channel(p[1]), channel(p[2]), a.round() as u8]
}

fn distance(a: &Point, b: &Point) -> f32 {
    let d: [f32; 4] = std::array::from_fn(|i| a[i] - b[i]);
    (d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])
}

/// Calls `f` with every pixel as red, green, blue and alpha.
fn for_each_colour(row: &[u8], format: PixelFormat, mut f: impl FnMut([u8; 4])) {
    match format {
        PixelFormat::Luma => row.iter().for_each(|&v| f([v, v, v, 255])),
        PixelFormat::LumaA => row.as_chunks().0.iter().for_each(|&[v, a]| f([v, v, v, a])),
        PixelFormat::Rgb => row
            .as_chunks()
            .0
            .iter()
            .for_each(|&[r, g, b]| f([r, g, b, 255])),
        PixelFormat::Rgba => row.as_chunks().0.iter().for_each(|&p| f(p)),
        _ => unreachable!("palettes are made from 8-bit RGB"),
    }
}

/// The colour to go by. What is under fully transparent pixels does not matter.
fn normalise(colour: [u8; 4], binary_alpha: bool) -> [u8; 4] {
    let [r, g, b, a] = colour;
    match a {
        0 => [0; 4],
        _ if !binary_alpha => colour,
        1..=127 => [0; 4],
        _ => [r, g, b, 255],
    }
}

/// All pixels of about the same colour. It is unused if `count` is 0.
#[derive(Clone, Copy, Default)]
struct Bucket {
    sum: [u64; 4],
    count: u32,
    key: u32,
}

/// More slots than this are never used, which is 1.3 MB.
const MAX_SLOTS: usize = 1 << 15;

/// How far to look for a free slot. An image made to collide would be very slow
/// otherwise. No smaller, or 256 colours might not always fit.
const MAX_PROBES: usize = 256;

/// Counts the colours of an image.
///
/// While there are at most about 24000 different ones, each is counted exactly.
/// Past that, similar colours share a bucket.
pub(crate) struct Histogram {
    buckets: Vec<Bucket>,
    used: usize,
    /// Low bits of each channel that are ignored to choose a bucket.
    shift: u32,
    binary_alpha: bool,
    /// Whether there are fully transparent pixels. They are not in the buckets.
    transparent: bool,
}

impl Histogram {
    /// With `binary_alpha`, as in GIF, pixels end up either fully transparent or
    /// opaque.
    pub(crate) fn new(binary_alpha: bool) -> Self {
        Self {
            buckets: vec![Bucket::default(); 1024],
            used: 0,
            shift: 0,
            binary_alpha,
            transparent: false,
        }
    }

    /// The most memory this can take, in bytes. It needs two tables for a moment
    /// when it moves to another, and making the palette takes less than that.
    pub(crate) const MEMORY: usize = 2 * MAX_SLOTS * size_of::<Bucket>();

    pub(crate) fn add_row(&mut self, row: &[u8], format: PixelFormat) {
        // Runs of one colour are common in graphics.
        let mut last = [0; 4];
        let mut run = 0;
        for_each_colour(row, format, |colour| {
            if colour != last {
                self.add(last, run);
                (last, run) = (colour, 0);
            }
            run += 1;
        });
        self.add(last, run);
    }

    fn add(&mut self, colour: [u8; 4], count: u32) {
        if count == 0 {
            return;
        }
        let colour = normalise(colour, self.binary_alpha);
        if colour[3] == 0 {
            self.transparent = true;
            return;
        }
        let bucket = Bucket {
            sum: colour.map(|c| u64::from(c) * u64::from(count)),
            count,
            key: 0,
        };
        loop {
            // Opaque pixels never share a bucket with others, so they can stay
            // fully opaque.
            let [r, g, b, a] = colour;
            let [r, g, b] = [r, g, b].map(|c| c >> self.shift);
            let a = if a == 255 { a } else { a >> self.shift };
            let key = u32::from_le_bytes([r, g, b, a]);
            if self.insert(Bucket { key, ..bucket }) {
                return;
            }
            self.make_room();
        }
    }

    /// Whether there was room for it.
    fn insert(&mut self, new: Bucket) -> bool {
        let mask = self.buckets.len() - 1;
        let hash = new.key.wrapping_mul(0x9E37_79B1);
        let start = (hash ^ (hash >> 15)) as usize;
        for i in 0..MAX_PROBES {
            let bucket = &mut self.buckets[(start + i) & mask];
            if bucket.count == 0 {
                if self.used >= mask / 4 * 3 {
                    return false;
                }
                *bucket = new;
                self.used += 1;
                return true;
            }
            if bucket.key == new.key {
                for (sum, new) in bucket.sum.iter_mut().zip(new.sum) {
                    *sum += new;
                }
                bucket.count = bucket.count.saturating_add(new.count);
                return true;
            }
        }
        false
    }

    /// Takes a larger table, or wider buckets if it cannot grow any more.
    fn make_room(&mut self) {
        let mut slots = self.buckets.len();
        let old = std::mem::take(&mut self.buckets);
        let mut coarser = 0;
        loop {
            if slots < MAX_SLOTS {
                slots *= 2;
            } else {
                coarser += 1;
            }
            self.buckets = vec![Bucket::default(); slots];
            self.used = 0;
            let fits = old.iter().filter(|b| b.count > 0).all(|&bucket| {
                let [r, g, b, a] = bucket.key.to_le_bytes();
                let [r, g, b] = [r, g, b].map(|c| c >> coarser);
                let a = if a == 255 { a } else { a >> coarser };
                let key = u32::from_le_bytes([r, g, b, a]);
                self.insert(Bucket { key, ..bucket })
            });
            if fits {
                self.shift += coarser;
                return;
            }
        }
    }

    /// Picks at most `max_colours`, from 2 to 256. If the image has no more than
    /// that, these are exactly its colours.
    pub(crate) fn into_palette(self, max_colours: usize) -> Palette {
        assert!((2..=256).contains(&max_colours));
        let mut colours: Vec<[u8; 4]> = Vec::new();
        if self.transparent {
            colours.push([0; 4]);
        }
        let room = max_colours - colours.len();
        let buckets = self.buckets.iter().filter(|b| b.count > 0);
        if self.shift == 0 && self.used <= room {
            colours.extend(buckets.map(|b| b.key.to_le_bytes()));
        } else {
            let samples = buckets
                .map(|b| {
                    let mean = b.sum.map(|sum| (sum as f64 / f64::from(b.count)) as f32);
                    Sample {
                        point: to_point(mean),
                        weight: b.count as f32,
                        opaque: b.key >> 24 == 255,
                    }
                })
                .collect();
            colours.extend(cluster(samples, room));
        }
        // Dark next to light helps PNG, and transparent first keeps its list of
        // transparent colours short.
        colours.sort_unstable_by_key(|&[r, g, b, a]| {
            let luma = 2 * u32::from(r) + 5 * u32::from(g) + u32::from(b);
            (a, luma, r, g, b)
        });
        colours.dedup();
        Palette {
            colours,
            binary_alpha: self.binary_alpha,
        }
    }
}

struct Sample {
    point: Point,
    weight: f32,
    opaque: bool,
}

/// The weight, the sum of the points and that of their squared lengths.
#[derive(Clone, Copy, Default)]
struct Sums {
    weight: f64,
    sum: [f64; 4],
    squares: f64,
}

impl Sums {
    fn add(&mut self, s: &Sample) {
        let w = f64::from(s.weight);
        self.weight += w;
        for (sum, &v) in self.sum.iter_mut().zip(&s.point) {
            let v = f64::from(v);
            *sum += v * w;
            self.squares += v * v * w;
        }
    }

    fn minus(&self, other: &Self) -> Self {
        Self {
            weight: self.weight - other.weight,
            sum: std::array::from_fn(|i| self.sum[i] - other.sum[i]),
            squares: self.squares - other.squares,
        }
    }

    fn mean(&self) -> [f64; 4] {
        self.sum.map(|v| v / self.weight)
    }

    /// The total squared distance to the mean.
    fn error(&self) -> f64 {
        let square: f64 = self.sum.iter().map(|v| v * v).sum();
        (self.squares - square / self.weight).max(0.0)
    }
}

/// A group of samples and the best way to split it in two.
struct Group {
    start: usize,
    /// Where the second half starts.
    middle: usize,
    end: usize,
    sums: Sums,
    /// How much less error the halves have together.
    gain: f64,
}

impl Group {
    /// Sorts the samples along the axis on which they vary the most.
    fn new(samples: &mut [Sample], start: usize, end: usize) -> Self {
        let samples = &mut samples[start..end];
        let mut sums = Sums::default();
        samples.iter().for_each(|s| sums.add(s));
        let mean = sums.mean();
        let mut group = Self {
            start,
            middle: start,
            end,
            sums,
            gain: 0.0,
        };
        let axis = main_axis(samples, mean);
        let along = |s: &Sample| -> f32 { s.point.iter().zip(axis).map(|(a, b)| a * b).sum() };
        samples.sort_unstable_by(|a, b| along(a).total_cmp(&along(b)));
        let error = sums.error();
        let mut before = Sums::default();
        for (i, s) in samples.iter().enumerate().take(samples.len() - 1) {
            before.add(s);
            let gain = error - before.error() - sums.minus(&before).error();
            if gain > group.gain {
                group.gain = gain;
                group.middle = start + i + 1;
            }
        }
        group
    }
}

fn main_axis(samples: &[Sample], mean: [f64; 4]) -> [f32; 4] {
    let mut covariance = [[0f64; 4]; 4];
    for s in samples {
        let d: [f64; 4] = std::array::from_fn(|i| f64::from(s.point[i]) - mean[i]);
        for (row, a) in covariance.iter_mut().zip(d) {
            for (v, b) in row.iter_mut().zip(d) {
                *v += a * b * f64::from(s.weight);
            }
        }
    }
    // The row of the channel that varies the most is never at a right angle to
    // the answer. Multiplying brings it closer each time.
    let most = (0..4).max_by(|&a, &b| covariance[a][a].total_cmp(&covariance[b][b]));
    let mut axis = covariance[most.unwrap_or(0)];
    for _ in 0..12 {
        let size = axis.iter().map(|v| v * v).sum::<f64>().sqrt();
        if size == 0.0 {
            break;
        }
        let unit = axis.map(|v| v / size);
        axis = covariance.map(|row| row.iter().zip(unit).map(|(a, b)| a * b).sum());
    }
    let size = axis.iter().map(|v| v * v).sum::<f64>().sqrt();
    axis.map(|v| if size > 0.0 { (v / size) as f32 } else { 0.0 })
}

/// How often k-means may run over all samples, and when it is good enough.
const ROUNDS: usize = 12;
const ENOUGH: f64 = 0.002;

/// Finds up to `count` colours that are close to all samples.
fn cluster(mut samples: Vec<Sample>, count: usize) -> Vec<[u8; 4]> {
    let len = samples.len();
    let mut groups = vec![Group::new(&mut samples, 0, len)];
    while groups.len() < count {
        let best = (0..groups.len()).max_by(|&a, &b| groups[a].gain.total_cmp(&groups[b].gain));
        let Some(best) = best.filter(|&i| groups[i].gain > 0.0) else {
            break;
        };
        let Group {
            start, middle, end, ..
        } = groups[best];
        groups[best] = Group::new(&mut samples, start, middle);
        groups.push(Group::new(&mut samples, middle, end));
    }
    let as_point = |sums: &Sums| sums.mean().map(|v| v as f32);
    let mut centres: Vec<Point> = groups.iter().map(|g| as_point(&g.sums)).collect();
    let mut nearest = vec![0u8; len];
    for (i, g) in groups.iter().enumerate() {
        nearest[g.start..g.end].fill(i as u8);
    }

    let mut last_error = f64::INFINITY;
    let mut opaque = Vec::new();
    for _ in 0..ROUNDS {
        let search = Search::new(&centres);
        let mut sums = vec![Sums::default(); centres.len()];
        opaque = vec![0f64; centres.len()];
        let mut error = 0.0;
        for (s, nearest) in samples.iter().zip(&mut nearest) {
            let (i, d) = search.from(&s.point, *nearest);
            *nearest = i;
            sums[usize::from(i)].add(s);
            error += f64::from(d) * f64::from(s.weight);
            if s.opaque {
                opaque[usize::from(i)] += f64::from(s.weight);
            }
        }
        for ((centre, sums), opaque) in centres.iter_mut().zip(&sums).zip(&mut opaque) {
            if sums.weight > 0.0 {
                *centre = as_point(sums);
                *opaque /= sums.weight;
            }
        }
        if error >= last_error * (1.0 - ENOUGH) {
            break;
        }
        last_error = error;
    }
    let centres = centres.iter().zip(opaque);
    centres
        // Areas that are opaque should not shine through a little.
        .map(|(&centre, opaque)| from_point(centre, opaque > 0.5))
        .collect()
}

/// Finds the nearest of up to 256 points.
struct Search {
    points: Vec<Point>,
    /// For each point, all points from near to far, with the distance.
    neighbours: Vec<(f32, u8)>,
}

impl Search {
    fn new(points: &[Point]) -> Self {
        let mut neighbours = Vec::with_capacity(points.len() * points.len());
        for a in points {
            let start = neighbours.len();
            neighbours.extend(
                (0u8..=255)
                    .zip(points)
                    .map(|(i, b)| (distance(a, b).sqrt(), i)),
            );
            neighbours[start..].sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        }
        Self {
            points: points.to_vec(),
            neighbours,
        }
    }

    /// The nearest point, the first of them if there are several, and its squared
    /// distance. `guess` can be any, but one that is near saves time. Comparing
    /// with all points, using AVX2, is slower than this.
    fn from(&self, p: &Point, guess: u8) -> (u8, f32) {
        let start = usize::from(guess);
        let first = distance(p, &self.points[start]);
        let mut best = (guess, first);
        let to_guess = first.sqrt();
        // Nothing further from the guess than this can win. Leave some room for
        // rounding.
        let mut reach = 2.0 * to_guess + 0.01;
        let count = self.points.len();
        for &(from_guess, i) in &self.neighbours[start * count..][..count] {
            if from_guess > reach {
                break;
            }
            let d = distance(p, &self.points[usize::from(i)]);
            if d < best.1 || (d == best.1 && i < best.0) {
                best = (i, d);
                reach = to_guess + d.sqrt() + 0.01;
            }
        }
        best
    }
}

/// The colours of an image, as red, green, blue and alpha.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Palette {
    /// Sorted by alpha, so a fully transparent one is the first. There is at
    /// least one, unless the histogram was empty.
    pub colours: Vec<[u8; 4]>,
    binary_alpha: bool,
}

impl Palette {
    /// The index of the fully transparent colour.
    pub(crate) fn transparent(&self) -> Option<u8> {
        self.colours.first().filter(|c| c[3] == 0).map(|_| 0)
    }
}

/// Steps per channel of the table with first guesses.
const GRID: usize = 32;

/// Finds the index of a colour that is in the palette.
struct Exact {
    slots: Vec<Option<([u8; 4], u8)>>,
}

impl Exact {
    fn new(colours: &[[u8; 4]]) -> Self {
        let mut exact = Self {
            slots: vec![None; 1024],
        };
        for (&colour, index) in colours.iter().zip(0..=255) {
            let slot = exact.slot(colour);
            exact.slots[slot] = Some((colour, index));
        }
        exact
    }

    /// Where the colour is or should be. Most slots are free, so this ends.
    fn slot(&self, colour: [u8; 4]) -> usize {
        let hash = u32::from_le_bytes(colour).wrapping_mul(0x9E37_79B1);
        let mut slot = (hash >> 22) as usize;
        while self.slots[slot].is_some_and(|(c, _)| c != colour) {
            slot = (slot + 1) % self.slots.len();
        }
        slot
    }

    fn get(&self, colour: [u8; 4]) -> Option<u8> {
        self.slots[self.slot(colour)].map(|(_, index)| index)
    }
}

/// What to do with a pixel.
#[derive(Clone, Copy)]
enum Pixel {
    /// It is in the palette.
    Exact(u8),
    Near(Point),
}

/// How much of the error is passed on. With all of it, noise builds up where the
/// palette has no colours around the wanted one.
const PASSED_ON: f32 = 0.9;

/// Larger errors than this come from colours that the palette simply does not
/// have. Passing those on leaves streaks behind them.
const MAX_ERROR: f32 = 24.0;

/// Turns rows of pixels into indices into a palette.
pub(crate) struct Mapper {
    search: Search,
    /// The latest answer in each part of the colour space.
    guesses: Vec<u8>,
    exact: Exact,
    /// The index of the first point in `search`.
    offset: u8,
    binary_alpha: bool,
    /// What pixels in this row and the next should make up for, with one more on
    /// both sides. Empty without dithering.
    errors: [Vec<Point>; 2],
    pixels: Vec<Pixel>,
    backwards: bool,
}

impl Mapper {
    /// `dither` mixes colours in fine patterns to get closer to those that the
    /// palette lacks. Pixels with exactly a palette colour stay that way.
    pub(crate) fn new(palette: &Palette, width: usize, dither: bool) -> Self {
        let transparent = palette.transparent();
        // Visible pixels must not vanish, when there is nothing in between.
        let offset = u8::from(palette.binary_alpha && transparent.is_some());
        let points: Vec<Point> = palette.colours[usize::from(offset)..]
            .iter()
            .map(|c| to_point(c.map(f32::from)))
            .collect();
        let search = Search::new(&points);
        let errors = if dither { width + 2 } else { 0 };
        Self {
            search,
            guesses: vec![0; GRID * GRID * GRID],
            exact: Exact::new(&palette.colours),
            offset,
            binary_alpha: palette.binary_alpha,
            errors: [vec![[0.0; 4]; errors], vec![[0.0; 4]; errors]],
            pixels: Vec::with_capacity(width),
            backwards: false,
        }
    }

    /// The index for a point and its squared distance.
    fn find(&mut self, p: &Point) -> (u8, f32) {
        // A colour that is not transparent has values from -127.5 to 127.5.
        const STEP: f32 = 255.0 / (GRID - 1) as f32;
        let cell = |v: f32| ((v + 127.5) / STEP + 0.5).clamp(0.0, (GRID - 1) as f32) as usize;
        let slot = (cell(p[0]) * GRID + cell(p[1])) * GRID + cell(p[2]);
        let found = self.search.from(p, self.guesses[slot]);
        self.guesses[slot] = found.0;
        found
    }

    /// Replaces `out` with one index per pixel. Rows have to come in order.
    pub(crate) fn map_row(&mut self, row: &[u8], format: PixelFormat, out: &mut Vec<u8>) {
        out.clear();
        if self.search.points.is_empty() {
            // The palette has nothing but transparency.
            out.resize(row.len() / format.channels(), 0);
            return;
        }
        let mut pixels = std::mem::take(&mut self.pixels);
        pixels.clear();
        for_each_colour(row, format, |colour| {
            let colour = normalise(colour, self.binary_alpha);
            pixels.push(match self.exact.get(colour) {
                Some(index) => Pixel::Exact(index),
                None => Pixel::Near(to_point(colour.map(f32::from))),
            });
        });
        if self.errors[0].is_empty() {
            out.extend(pixels.iter().map(|pixel| match pixel {
                Pixel::Exact(index) => *index,
                Pixel::Near(point) => self.find(point).0 + self.offset,
            }));
        } else {
            self.dither(&pixels, out);
        }
        self.pixels = pixels;
    }

    fn dither(&mut self, pixels: &[Pixel], out: &mut Vec<u8>) {
        out.resize(pixels.len(), 0);
        let [mut now, mut next] = std::mem::take(&mut self.errors);
        next.fill([0.0; 4]);
        for i in 0..pixels.len() {
            let (x, ahead, behind) = if self.backwards {
                let x = pixels.len() - 1 - i;
                (x, x, x + 2)
            } else {
                (i, i + 2, i)
            };
            let point = match pixels[x] {
                // Passing on errors here would put noise in flat areas.
                Pixel::Exact(index) => {
                    out[x] = index;
                    continue;
                }
                Pixel::Near(point) => point,
            };
            // `x + 1` is this pixel in the rows of errors.
            let error = now[x + 1];
            let wanted: Point = std::array::from_fn(|c| point[c] + error[c]);
            let (index, off) = self.find(&wanted);
            out[x] = index + self.offset;
            let chosen = self.search.points[usize::from(index)];
            let scale = PASSED_ON / 16.0 * (MAX_ERROR / off.sqrt()).min(1.0);
            let e: Point = std::array::from_fn(|c| (wanted[c] - chosen[c]) * scale);
            let pass = |to: &mut Point, share: f32| {
                for (to, e) in to.iter_mut().zip(e) {
                    *to += e * share;
                }
            };
            pass(&mut now[ahead], 7.0);
            pass(&mut next[behind], 3.0);
            pass(&mut next[x + 1], 5.0);
            pass(&mut next[ahead], 1.0);
        }
        self.backwards = !self.backwards;
        self.errors = [next, now];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: u32) -> impl FnMut() -> u32 {
        let mut x = u64::from(seed) + 1;
        move || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 32) as u32
        }
    }

    fn palette_of(data: &[u8], format: PixelFormat, binary: bool, max: usize) -> Palette {
        let mut histogram = Histogram::new(binary);
        for row in data.chunks(64 * format.channels()) {
            histogram.add_row(row, format);
        }
        histogram.into_palette(max)
    }

    /// The image after going through the palette, as RGBA.
    fn mapped(data: &[u8], format: PixelFormat, palette: &Palette, dither: bool) -> Vec<[u8; 4]> {
        let mut mapper = Mapper::new(palette, 64, dither);
        let (mut row, mut out) = (Vec::new(), Vec::new());
        for pixels in data.chunks(64 * format.channels()) {
            mapper.map_row(pixels, format, &mut row);
            out.extend(row.iter().map(|&i| palette.colours[usize::from(i)]));
        }
        out
    }

    #[test]
    fn few_colours_are_kept_exactly() {
        let mut next = noise(1);
        for count in [1, 2, 200, 256] {
            for binary in [false, true] {
                let mut colours: Vec<[u8; 4]> = (0..count)
                    .map(|i| {
                        let [r, g, _, a] = next().to_le_bytes();
                        [r, g, i as u8, if binary { 255 } else { a.max(1) }]
                    })
                    .collect();
                if count > 2 {
                    colours[0] = [0; 4];
                }
                let mut pixels = colours.clone();
                pixels.extend((0..64 * 40 - count).map(|_| colours[next() as usize % count]));
                let data = pixels.concat();
                let palette = palette_of(&data, PixelFormat::Rgba, binary, 256);
                assert_eq!(palette.colours.len(), count);
                assert!(palette.colours.is_sorted_by_key(|c| c[3]));
                assert_eq!(palette.transparent().is_some(), count > 2);
                for dither in [false, true] {
                    let out = mapped(&data, PixelFormat::Rgba, &palette, dither);
                    assert!(out == pixels);
                }
            }
        }
    }

    #[test]
    fn gray_and_every_layout_work() {
        let gray: Vec<u8> = (0..=255).collect();
        let palette = palette_of(&gray, PixelFormat::Luma, false, 256);
        let expected: Vec<[u8; 4]> = gray.iter().map(|&v| [v, v, v, 255]).collect();
        assert!(palette.colours == expected);
        assert!(mapped(&gray, PixelFormat::Luma, &palette, true) == expected);

        let gray_alpha = [9, 0, 7, 255, 7, 100, 200, 0];
        let palette = palette_of(&gray_alpha, PixelFormat::LumaA, false, 256);
        let expected = [[0; 4], [7, 7, 7, 100], [7, 7, 7, 255]];
        assert_eq!(palette.colours, expected);
        let palette = palette_of(&[1, 2, 3, 1, 2, 3], PixelFormat::Rgb, false, 2);
        assert_eq!(palette.colours, [[1, 2, 3, 255]]);
        // Nothing at all.
        assert!(palette_of(&[], PixelFormat::Rgb, false, 2)
            .colours
            .is_empty());
    }

    #[test]
    fn many_colours_stay_close() {
        // More colours than there are buckets, in a smooth picture.
        let data: Vec<u8> = (0..64 * 1024usize)
            .flat_map(|i| {
                let (x, y) = (i % 256, i / 256);
                [x as u8, y as u8, ((x + y) / 2) as u8]
            })
            .collect();
        for (max, limit) in [(256, 80.0), (16, 1100.0)] {
            let palette = palette_of(&data, PixelFormat::Rgb, false, max);
            assert!(palette.colours.len() <= max && palette.colours.len() > max / 2);
            assert!(palette.colours.iter().all(|c| c[3] == 255));
            let error = |out: &[[u8; 4]]| {
                let squares: u64 = out
                    .iter()
                    .zip(data.as_chunks::<3>().0)
                    .flat_map(|(a, b)| (0..3).map(|i| u64::from(a[i].abs_diff(b[i])).pow(2)))
                    .sum();
                squares as f64 / out.len() as f64
            };
            let plain = error(&mapped(&data, PixelFormat::Rgb, &palette, false));
            let dithered = error(&mapped(&data, PixelFormat::Rgb, &palette, true));
            assert!(
                plain < limit && dithered < 2.0 * limit,
                "{plain} {dithered}"
            );
        }
    }

    #[test]
    fn transparency_can_be_all_or_nothing() {
        let mut next = noise(5);
        let data: Vec<u8> = (0..64 * 200).flat_map(|_| next().to_le_bytes()).collect();
        let palette = palette_of(&data, PixelFormat::Rgba, true, 64);
        assert_eq!(palette.colours.len(), 64);
        assert_eq!(palette.colours[0], [0; 4]);
        assert!(palette.colours[1..].iter().all(|c| c[3] == 255));
        for dither in [false, true] {
            let out = mapped(&data, PixelFormat::Rgba, &palette, dither);
            for (out, pixel) in out.iter().zip(data.as_chunks::<4>().0) {
                assert_eq!(out[3] == 0, pixel[3] < 128);
            }
        }
        // With nothing to see, any image still maps.
        let empty = palette_of(&[5, 5, 5, 0], PixelFormat::Rgba, true, 2);
        assert_eq!(empty.colours, [[0; 4]]);
        assert_eq!(
            mapped(&data[..16], PixelFormat::Rgba, &empty, true),
            [[0; 4]; 4]
        );
    }

    #[test]
    fn opaque_and_hidden_pixels_stay_so() {
        let mut next = noise(7);
        let data: Vec<u8> = (0..64 * 200)
            .flat_map(|i| {
                let [r, g, b, a] = next().to_le_bytes();
                [r, g, b, [0, 255, 255, a][i % 4]]
            })
            .collect();
        let palette = palette_of(&data, PixelFormat::Rgba, false, 256);
        let out = mapped(&data, PixelFormat::Rgba, &palette, false);
        for (out, pixel) in out.iter().zip(data.as_chunks::<4>().0) {
            assert!(pixel[3] != 0 || out[3] == 0);
            assert!(pixel[3] != 255 || out[3] > 200, "{out:?}");
        }
        assert!(palette.colours.iter().filter(|c| c[3] == 255).count() > 100);
    }

    #[test]
    fn the_search_finds_the_nearest() {
        let mut next = noise(9);
        let mut point = || to_point(next().to_le_bytes().map(f32::from));
        for count in [1, 2, 30, 256] {
            let points: Vec<Point> = (0..count).map(|_| point()).collect();
            let search = Search::new(&points);
            for i in 0..2000 {
                let p = point();
                let distances = (0u8..=255).zip(points.iter().map(|q| distance(&p, q)));
                let nearest = distances.min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
                assert_eq!(search.from(&p, (i % count) as u8), nearest);
            }
        }
    }

    #[test]
    fn colliding_colours_end_in_time_and_memory() {
        // Every one of these starts at slot 0 in the smallest table.
        let inverse = {
            let mut inverse = 1u32;
            for _ in 0..5 {
                inverse =
                    inverse.wrapping_mul(2u32.wrapping_sub(0x9E37_79B1u32.wrapping_mul(inverse)));
            }
            inverse
        };
        let mut histogram = Histogram::new(false);
        for i in 1..200_000u32 {
            let high = i << 14;
            let hash = high | ((high >> 15) & 0x3FFF);
            histogram.add(hash.wrapping_mul(inverse).to_le_bytes(), 1);
        }
        assert!(histogram.buckets.len() <= MAX_SLOTS);
        assert!(histogram.into_palette(256).colours.len() <= 256);
    }
}
