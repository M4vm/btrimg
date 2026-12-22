//! Encodes lossless WebP pictures.
//!
//! The format puts everything that describes the picture before its pixels, so the
//! whole picture has to be seen first. What waits in memory are its rows after
//! prediction and the search for repeats, packed as bytes: at most a little over
//! those of the pixels, and far fewer for drawings.
//!
//! Two ways to store the picture are tried on its first part, and the better one
//! is used for all of it.

use super::lossless::{blocks, guess, NEAR};
use crate::{Error, Result};

/// Pixels to try both ways on.
const TRIAL: usize = 1 << 19;
/// The furthest that repeats are looked for, in pixels.
const WINDOW: usize = 1 << 19;
/// The most pixels in one copy.
const MAX_COPY: usize = 4096;
/// Copies of this length are taken without looking for something better.
const LONG: usize = 128;
/// Pixels to find the best mix of copies and single pixels for at a time.
const SEGMENT: usize = 1 << 13;
/// Earlier places to look at for each pixel, and that number after prediction.
const DEPTH: usize = 64;
const DEPTH_PREDICTED: usize = 6;
/// How many pixels an earlier place is found by. Shorter copies only come from
/// right next to a pixel.
const HASHED: usize = 5;
/// Copies break up the statistics that suit each region of a photo, which the
/// prices do not show. So there they have to save this much, in bits.
const FAR: u32 = 14;
/// The squares that share a way of prediction have two to this many pixels per side.
const TILE_BITS: u32 = 4;
const TILE: usize = 1 << TILE_BITS;
/// The most squares with their own statistics.
const MAX_REGIONS: usize = 2600;
/// The sizes of the colour cache to choose from, as powers of two.
const CACHES: [u8; 5] = [2, 4, 6, 8, 10];
const NO_CACHE: u8 = 255;
/// Prices are in this fraction of a bit.
const PRICE: f32 = 64.0;

/// Memory that encoding takes at most beside [`BYTES_PER_PIXEL`].
pub(super) const FIXED_MEMORY: usize = 24 << 20;
/// The rows that wait, and for a picture with few colours the numbers of those.
pub(super) const BYTES_PER_PIXEL: usize = 5;

/// Subtracts the channels, each on its own.
#[inline(always)]
fn sub(a: u32, b: u32) -> u32 {
    let odd = (a | 0x00FF_00FF).wrapping_sub(b & 0xFF00_FF00) & 0xFF00_FF00;
    let even = (a | 0xFF00_FF00).wrapping_sub(b & 0x00FF_00FF) & 0x00FF_00FF;
    odd | even
}

#[inline(always)]
fn subtract_green(p: u32) -> u32 {
    let green = p >> 8 & 0xFF;
    sub(p, green << 16 | green)
}

#[inline(always)]
fn cache_slot(p: u32, bits: u8) -> usize {
    (p.wrapping_mul(0x1E35_A7BD) >> (32 - u32::from(bits))) as usize
}

/// A number from one up as a class, how many more bits there are, and those.
#[inline(always)]
fn class_of(n: usize) -> (usize, u32, u32) {
    let v = n - 1;
    if v < 4 {
        return (v, 0, 0);
    }
    let high = v.ilog2();
    let extra = high - 1;
    let class = 2 * high as usize + (v >> extra & 1);
    (class, extra, (v & ((1 << extra) - 1)) as u32)
}

struct BitWriter {
    out: Vec<u8>,
    value: u64,
    bits: u32,
}

impl BitWriter {
    /// Up to 32 bits, from the lowest.
    #[inline(always)]
    fn put(&mut self, value: u32, n: u32) {
        self.value |= u64::from(value) << self.bits;
        self.bits += n;
        if self.bits >= 32 {
            self.out.extend((self.value as u32).to_le_bytes());
            self.value >>= 32;
            self.bits -= 32;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        let bytes = self.bits.div_ceil(8) as usize;
        self.out.extend(&self.value.to_le_bytes()[..bytes]);
        self.out
    }
}

/// How often each symbol occurs: green, lengths and the cache, then red, blue,
/// alpha and distances.
#[derive(Clone)]
struct Counts {
    all: Vec<u32>,
    /// How many are in the first part.
    first: usize,
}

const GREEN: usize = 280;

fn parts(first: usize) -> [std::ops::Range<usize>; 5] {
    [
        0..first,
        first..first + 256,
        first + 256..first + 512,
        first + 512..first + 768,
        first + 768..first + 808,
    ]
}

impl Counts {
    fn new(cache: u8) -> Self {
        let first = GREEN + if cache == NO_CACHE { 0 } else { 1 << cache };
        Self {
            all: vec![0; first + 808],
            first,
        }
    }

    fn add(&mut self, token: Token, near: &[u8]) {
        token.symbols(self.first, near, |i| self.all[i] += 1);
    }

    /// About how many bits these symbols take, with their codes.
    fn bits(&self) -> f32 {
        parts(self.first)
            .map(|p| code_bits(&self.all[p]))
            .iter()
            .sum()
    }

    /// The same if two were one.
    fn bits_with(&self, other: &Self) -> f32 {
        let mut both = [0; GREEN + (1 << 10)];
        parts(self.first)
            .map(|p| {
                let both = &mut both[..p.len()];
                let pairs = self.all[p.clone()].iter().zip(&other.all[p]);
                for (both, (a, b)) in both.iter_mut().zip(pairs) {
                    *both = a + b;
                }
                code_bits(both)
            })
            .iter()
            .sum()
    }
}

/// `n * log2(n)`.
fn n_log_n(n: u32) -> f32 {
    const SMALL: usize = 256;
    static TABLE: std::sync::OnceLock<[f32; SMALL]> = std::sync::OnceLock::new();
    let exact = |n: u32| {
        if n < 2 {
            0.0
        } else {
            n as f32 * (n as f32).log2()
        }
    };
    if (n as usize) < SMALL {
        return TABLE.get_or_init(|| std::array::from_fn(|n| exact(n as u32)))[n as usize];
    }
    exact(n)
}

fn code_bits(counts: &[u32]) -> f32 {
    let mut total = 0;
    let mut used = 0;
    let mut sum = 0.0;
    for &n in counts.iter().filter(|&&n| n > 0) {
        total += n;
        used += 1;
        sum += n_log_n(n);
    }
    match used {
        0 | 1 => 4.0,
        2 => 14.0 + total as f32,
        _ => (n_log_n(total) - sum).max(total as f32) + 40.0 + 3.2 * used as f32,
    }
}

/// The price of each symbol from how often it occurred.
fn prices(counts: &[u32], out: &mut [u32]) {
    let total: u32 = counts.iter().sum();
    let total = (total as f32 + 1.0).log2();
    for (&n, out) in counts.iter().zip(out) {
        // Unseen ones are possible, but rare.
        let bits = if n == 0 {
            total + 1.5
        } else {
            total - (n as f32).log2()
        };
        *out = (bits.max(0.02) * PRICE) as u32;
    }
}

/// One step of the stored picture.
#[derive(Clone, Copy)]
enum Token {
    Pixel(u32),
    /// From this place in the colour cache.
    Cached(usize),
    Copy {
        length: usize,
        distance: usize,
    },
}

impl Token {
    /// Calls `f` with the place of each of its symbols in [`Counts`].
    #[inline(always)]
    fn symbols(self, first: usize, near: &[u8], mut f: impl FnMut(usize)) {
        match self {
            Token::Pixel(p) => {
                let [b, g, r, a] = p.to_le_bytes().map(usize::from);
                f(g);
                f(first + r);
                f(first + 256 + b);
                f(first + 512 + a);
            }
            Token::Cached(slot) => f(GREEN + slot),
            Token::Copy { length, distance } => {
                f(256 + class_of(length).0);
                f(first + 768 + class_of(distance_code(distance, near)).0);
            }
        }
    }

    fn length(self) -> usize {
        match self {
            Token::Copy { length, .. } => length,
            _ => 1,
        }
    }
}

/// For distances to a pixel close by, the number that stands for it, or zero.
fn near_codes(width: usize) -> Vec<u8> {
    let mut codes = vec![0; 7 * width + 9];
    for (i, &near) in NEAR.iter().enumerate().rev() {
        let near = usize::from(near);
        let distance = ((near >> 4) * width + 8).saturating_sub(near & 15);
        if distance > 0 {
            codes[distance] = i as u8 + 1;
        }
    }
    codes
}

#[inline(always)]
fn distance_code(distance: usize, near: &[u8]) -> usize {
    match near.get(distance) {
        Some(&code) if code > 0 => code.into(),
        _ => distance + 120,
    }
}

/// Steps packed as bytes: a count of pixels, cached ones or a copy.
struct Packed {
    blocks: Vec<Vec<u8>>,
    /// Bytes per pixel. Without alpha it is the same for all of them.
    size: usize,
    alpha: u8,
    /// Where the count of the current run is, and its kind.
    run: Option<(usize, u8)>,
}

const BLOCK: usize = 1 << 16;
const CACHED: u8 = 0x80;
const COPY: u8 = 0xFF;

impl Packed {
    fn push(&mut self, token: Token) {
        if self.blocks.last().is_none_or(|b| b.len() + 8 > BLOCK) {
            self.blocks.push(Vec::with_capacity(BLOCK));
            self.run = None;
        }
        let block = self.blocks.last_mut().expect("there is one now");
        let kind = match token {
            Token::Copy { length, distance } => {
                let packed = (length - 1) << 20 | distance;
                block.push(COPY);
                block.extend((packed as u32).to_le_bytes());
                self.run = None;
                return;
            }
            Token::Pixel(_) => 0,
            Token::Cached(_) => CACHED,
        };
        match self.run {
            Some((at, k)) if k == kind && block[at] - kind < 126 => block[at] += 1,
            _ => {
                self.run = Some((block.len(), kind));
                block.push(kind);
            }
        }
        match token {
            Token::Pixel(p) => block.extend(&p.to_le_bytes()[..self.size]),
            Token::Cached(slot) => block.extend((slot as u16).to_le_bytes()),
            Token::Copy { .. } => {}
        }
    }

    #[inline(always)]
    fn read(block: &[u8], size: usize, alpha: u8, mut f: impl FnMut(Token)) {
        let mut at = 0;
        while at < block.len() {
            let head = block[at];
            at += 1;
            if head == COPY {
                let packed = &block[at..at + 4];
                let packed = u32::from_le_bytes(packed.try_into().expect("four bytes")) as usize;
                f(Token::Copy {
                    length: (packed >> 20) + 1,
                    distance: packed & 0xF_FFFF,
                });
                at += 4;
            } else if head >= CACHED {
                let n = usize::from(head - CACHED) + 1;
                for p in block[at..at + n * 2].chunks_exact(2) {
                    f(Token::Cached(u16::from_le_bytes([p[0], p[1]]).into()));
                }
                at += n * 2;
            } else {
                let n = usize::from(head) + 1;
                for p in block[at..at + n * size].chunks_exact(size) {
                    let a = p.get(3).copied().unwrap_or(alpha);
                    f(Token::Pixel(u32::from_le_bytes([p[0], p[1], p[2], a])));
                }
                at += n * size;
            }
        }
    }
}

/// A step before the size of the cache is known. For a pixel that comes with the
/// smallest cache that has it. Larger ones have it too.
#[derive(Clone, Copy)]
enum Draft {
    Pixel(u32, u8),
    Copy(u32, u32),
}

impl Draft {
    #[inline(always)]
    fn settle(self, cache: u8) -> Token {
        match self {
            Draft::Pixel(p, least) if cache != NO_CACHE && least <= cache => {
                Token::Cached(cache_slot(p, cache))
            }
            Draft::Pixel(p, _) => Token::Pixel(p),
            Draft::Copy(length, distance) => Token::Copy {
                length: length as usize,
                distance: distance as usize,
            },
        }
    }
}

/// Finds repeats, and turns pixels into steps.
struct Matcher {
    near: Vec<u8>,
    /// Pixels to look back at and those to come. The first is number `base`.
    pixels: Vec<u32>,
    base: usize,
    /// The next pixel to store.
    at: usize,
    width: usize,
    window: usize,
    /// One more than the last place with each hash, and for each place the one
    /// before it.
    heads: Vec<u32>,
    earlier: Vec<u32>,
    /// All sizes until one is chosen, and only that afterwards.
    caches: Vec<(u8, Vec<u32>)>,
    cache: u8,
    counts: Counts,
    prices: Vec<u32>,
    length_prices: Vec<u32>,
    /// Steps since the prices were set, and how many to do that after.
    since: usize,
    interval: usize,
    /// Earlier places to look at for each pixel.
    depth: usize,
    /// Added to the price of a copy from far away.
    far: u32,
    drafts: Vec<Draft>,
    packed: Option<Packed>,
    // For one segment.
    least: Vec<u8>,
    found: Vec<(u32, u32)>,
    found_ends: Vec<u32>,
    costs: Vec<u32>,
    steps: Vec<(u32, u32)>,
}

const HASH_BITS: u32 = 16;

/// Of all pixels given.
#[inline(always)]
fn hash(p: &[u32]) -> usize {
    let mix = |sum: u32, p: &u32| (sum.rotate_left(13) ^ p).wrapping_mul(0x9E37_79B1);
    let mixed = p.iter().fold(0, mix);
    ((mixed ^ mixed >> 15).wrapping_mul(0xC2B2_AE3D) >> (32 - HASH_BITS)) as usize
}

fn same(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

impl Matcher {
    fn new(width: usize, total: usize) -> Self {
        let window = (width * 256)
            .clamp(1 << 12, WINDOW)
            .min(total)
            .next_power_of_two();
        let mut all = Self {
            near: near_codes(width),
            pixels: Vec::new(),
            base: 0,
            at: 0,
            width,
            window,
            heads: vec![0; 1 << HASH_BITS],
            earlier: vec![0; window],
            caches: CACHES.map(|bits| (bits, vec![0; 1 << bits])).into(),
            cache: NO_CACHE,
            counts: Counts::new(NO_CACHE),
            prices: Vec::new(),
            length_prices: Vec::new(),
            since: 0,
            interval: 512,
            far: 0,
            depth: DEPTH,
            drafts: Vec::new(),
            packed: None,
            least: Vec::new(),
            found: Vec::new(),
            found_ends: Vec::new(),
            costs: Vec::new(),
            steps: Vec::new(),
        };
        // As if all were equally likely.
        all.counts.all.fill(1);
        all.set_prices();
        all
    }

    fn set_prices(&mut self) {
        self.prices.resize(self.counts.all.len(), 0);
        for part in parts(self.counts.first) {
            prices(&self.counts.all[part.clone()], &mut self.prices[part]);
        }
        let price = |n: usize| {
            let (class, extra, _) = class_of(n.max(1));
            self.prices[256 + class] + extra * PRICE as u32
        };
        self.length_prices = (0..=LONG).map(price).collect();
    }

    fn push(&mut self, pixels: &[u32]) {
        let end = self.base + self.pixels.len();
        let keep = self.at.saturating_sub(self.window).max(self.base) - self.base;
        if keep > self.window / 2 {
            self.pixels.copy_within(keep.., 0);
            self.pixels.truncate(end - self.base - keep);
            self.base += keep;
        }
        self.pixels.reserve_exact(pixels.len());
        self.pixels.extend_from_slice(pixels);
        while self.at + SEGMENT + MAX_COPY <= self.base + self.pixels.len() {
            self.segment();
        }
    }

    fn finish(&mut self) {
        while self.at < self.base + self.pixels.len() {
            self.segment();
        }
    }

    /// Adds the repeats that start at pixel `i` to `found`, each longer than the
    /// one before.
    #[inline(always)]
    fn find(&mut self, i: usize) {
        let here = i - self.base;
        let limit = (self.pixels.len() - here).min(MAX_COPY);
        let ahead = &self.pixels[here..here + limit];
        let mut best = 1;
        for distance in [self.width, 1, self.width + 1, self.width.max(2) - 1] {
            if distance <= here && ahead.len() > best {
                let there = &self.pixels[here - distance..];
                if there[0] == ahead[0] && there[best] == ahead[best] {
                    let length = same(ahead, there);
                    if length > best {
                        best = length;
                        self.found.push((length as u32, distance as u32));
                    }
                }
            }
        }
        if limit < HASHED {
            return;
        }
        let head = &mut self.heads[hash(&ahead[..HASHED])];
        let mut next = *head as usize;
        *head = i as u32 + 1;
        self.earlier[i & (self.window - 1)] = next as u32;
        // Places further back have been overwritten.
        let oldest = (i + 1).saturating_sub(self.window).max(self.base) + 1;
        for _ in 0..self.depth {
            if next < oldest || best >= LONG || best >= limit {
                break;
            }
            let from = next - 1;
            let there = &self.pixels[from - self.base..];
            if there[best] == ahead[best] && there[0] == ahead[0] {
                let length = same(ahead, there);
                if length > best {
                    best = length;
                    self.found.push((length as u32, (i - from) as u32));
                }
            }
            next = self.earlier[from & (self.window - 1)] as usize;
        }
    }

    /// Only makes it possible to find this place later.
    #[inline(always)]
    fn remember(&mut self, i: usize) {
        if let Some(p) = self.pixels.get(i - self.base..i - self.base + HASHED) {
            let head = &mut self.heads[hash(p)];
            self.earlier[i & (self.window - 1)] = *head;
            *head = i as u32 + 1;
        }
    }

    /// The smallest cache that has this pixel, which is then put in all.
    #[inline(always)]
    fn look_up(&mut self, p: u32) -> u8 {
        let mut least = NO_CACHE;
        for (bits, cache) in self.caches.iter_mut().rev() {
            let slot = &mut cache[cache_slot(p, *bits)];
            if *slot == p {
                least = *bits;
            }
            *slot = p;
        }
        least
    }

    /// Finds steps for the next pixels, up to [`SEGMENT`] of them or a long copy.
    fn segment(&mut self) {
        let start = self.at;
        let end = (self.base + self.pixels.len()).min(start + SEGMENT);
        self.least.clear();
        self.found.clear();
        self.found_ends.clear();
        let mut long = None;
        let mut i = start;
        while i < end {
            let known = self.found.len();
            self.find(i);
            if let Some(&(length, distance)) = self.found[known..].last() {
                if length as usize >= LONG {
                    self.found.truncate(known);
                    long = Some((length, distance));
                    break;
                }
            }
            self.found_ends.push(self.found.len() as u32);
            let p = self.pixels[i - self.base];
            let least = self.look_up(p);
            self.least.push(least);
            i += 1;
        }
        self.choose(start, i - start);
        self.at = i;
        if let Some((length, distance)) = long {
            self.emit(Draft::Copy(length, distance));
            self.at += length as usize;
            // The first is known already.
            for i in i + 1..self.at {
                self.remember(i);
            }
            if !self.caches.is_empty() {
                for i in i..self.at {
                    self.look_up(self.pixels[i - self.base]);
                }
            }
        }
        if self.since >= self.interval {
            self.learn();
        }
    }

    /// The cheapest way through `n` pixels.
    fn choose(&mut self, start: usize, n: usize) {
        let first = self.counts.first;
        let pixels = &self.pixels[start - self.base..][..n];
        self.costs.clear();
        self.costs.resize(n + 1, u32::MAX);
        self.costs[0] = 0;
        self.steps.clear();
        self.steps.resize(n + 1, (0, 0));
        let mut from = 0;
        for (i, &p) in pixels.iter().enumerate() {
            let cost = self.costs[i];
            let mut price = 0;
            let least = self.least[i];
            Draft::Pixel(p, least)
                .settle(self.cache)
                .symbols(first, &[], |i| price += self.prices[i]);
            if cost + price < self.costs[i + 1] {
                self.costs[i + 1] = cost + price;
                self.steps[i + 1] = (1, 0);
            }
            let to = self.found_ends[i] as usize;
            let mut length = 2;
            for &(longest, distance) in &self.found[from..to] {
                let (class, extra, _) = class_of(distance_code(distance as usize, &self.near));
                let cost = cost + self.prices[first + 768 + class] + extra * PRICE as u32;
                // Those with a number of their own are fewer than this.
                let cost = cost + if class >= 14 { self.far } else { 0 };
                let longest = (longest as usize).min(n - i);
                while length <= longest {
                    let cost = cost + self.length_prices[length];
                    if cost < self.costs[i + length] {
                        self.costs[i + length] = cost;
                        self.steps[i + length] = (length as u32, distance);
                    }
                    length += 1;
                }
            }
            from = to;
        }
        // Backwards, then turned around.
        let mut path = std::mem::take(&mut self.found);
        path.clear();
        let mut i = n;
        while i > 0 {
            path.push(self.steps[i]);
            i -= self.steps[i].0 as usize;
        }
        for &(length, distance) in path.iter().rev() {
            self.emit(if distance == 0 {
                Draft::Pixel(self.pixels[start + i - self.base], self.least[i])
            } else {
                Draft::Copy(length, distance)
            });
            i += length as usize;
        }
        self.found = path;
    }

    fn emit(&mut self, draft: Draft) {
        self.since += 1;
        match &mut self.packed {
            Some(packed) => {
                let token = draft.settle(self.cache);
                self.counts.add(token, &self.near);
                packed.push(token);
            }
            None => self.drafts.push(draft),
        }
    }

    /// Sets the prices by what was stored so far.
    fn learn(&mut self) {
        self.since = 0;
        if self.packed.is_some() {
            self.set_prices();
            // Newer pixels count more.
            self.counts.all.iter_mut().for_each(|n| *n -= *n / 4);
        } else {
            self.choose_cache();
            self.set_prices();
            self.interval *= 2;
        }
    }

    /// Finds the best size for the cache so far, and counts with that. Returns
    /// about how many bits it takes.
    fn choose_cache(&mut self) -> f32 {
        let mut extra = 0;
        for draft in &self.drafts {
            if let Draft::Copy(length, distance) = *draft {
                extra += class_of(length as usize).1;
                extra += class_of(distance_code(distance as usize, &self.near)).1;
            }
        }
        let mut best = f32::INFINITY;
        for cache in [NO_CACHE].into_iter().chain(CACHES) {
            let mut counts = Counts::new(cache);
            for draft in &self.drafts {
                counts.add(draft.settle(cache), &self.near);
            }
            let bits = counts.bits();
            if bits < best {
                best = bits;
                self.cache = cache;
                self.counts = counts;
            }
        }
        best + extra as f32
    }

    /// Keeps the size of the cache from now on. Returns about how many bits all so
    /// far takes. `alpha` is that of all pixels, if they share it.
    fn settle(&mut self, alpha: Option<u8>) -> f32 {
        let bits = self.choose_cache();
        self.set_prices();
        self.interval = 1 << 14;
        self.caches.retain(|(bits, _)| *bits == self.cache);
        let mut packed = Packed {
            blocks: Vec::new(),
            size: if alpha.is_some() { 3 } else { 4 },
            alpha: alpha.unwrap_or(0),
            run: None,
        };
        for draft in std::mem::take(&mut self.drafts) {
            packed.push(draft.settle(self.cache));
        }
        self.packed = Some(packed);
        bits
    }
}

/// Lengths of at most `limit` bits for a code that suits `counts`.
fn code_lengths(counts: &[u32], limit: u8) -> Vec<u8> {
    let mut lengths = vec![0; counts.len()];
    let mut used: Vec<(u32, usize)> = counts
        .iter()
        .enumerate()
        .filter(|(_, &n)| n > 0)
        .map(|(i, &n)| (n, i))
        .collect();
    if used.len() < 2 {
        for (_, i) in used {
            lengths[i] = 1;
        }
        return lengths;
    }
    used.sort_unstable();
    let leaves = used.len();
    let mut least = 1;
    loop {
        // Both the leaves and the nodes made from them are in order, so the two
        // smallest are always at the front of one of those.
        let mut weights: Vec<u64> = used.iter().map(|&(n, _)| n.max(least).into()).collect();
        let mut parents = vec![0; leaves * 2 - 1];
        let (mut leaf, mut node) = (0, leaves);
        for new in leaves..leaves * 2 - 1 {
            let mut weight = 0;
            for _ in 0..2 {
                let from_leaves = leaf < leaves && (node >= new || weights[leaf] <= weights[node]);
                let next = if from_leaves { &mut leaf } else { &mut node };
                weight += weights[*next];
                parents[*next] = new;
                *next += 1;
            }
            weights.push(weight);
        }
        let mut depths = vec![0u8; leaves * 2 - 1];
        for i in (0..leaves * 2 - 2).rev() {
            depths[i] = depths[parents[i]].saturating_add(1);
        }
        if depths[..leaves].iter().all(|&d| d <= limit) {
            for (&(_, i), &d) in used.iter().zip(&depths) {
                lengths[i] = d;
            }
            return lengths;
        }
        // Making rare ones more common makes the tree flatter.
        least *= 2;
    }
}

/// What to write for each symbol, and how many bits that has.
type Code = Vec<(u16, u8)>;

fn codes(lengths: &[u8]) -> Code {
    if lengths.iter().filter(|&&l| l > 0).count() < 2 {
        // The only one there is needs nothing.
        return vec![(0, 0); lengths.len()];
    }
    let mut next = [0u16; 17];
    for l in 1..16 {
        let count = lengths.iter().filter(|&&n| usize::from(n) == l).count();
        next[l + 1] = (next[l].wrapping_add(count as u16)) << 1;
    }
    let code = |&l: &u8| {
        if l == 0 {
            return (0, 0);
        }
        let code = next[usize::from(l)];
        next[usize::from(l)] += 1;
        (code.reverse_bits() >> (16 - l), l)
    };
    lengths.iter().map(code).collect()
}

/// Writes a code, and returns it.
fn write_code(out: &mut BitWriter, counts: &[u32]) -> Code {
    let used: Vec<usize> = (0..counts.len()).filter(|&i| counts[i] > 0).collect();
    if used.len() <= 2 && used.iter().all(|&i| i < 256) {
        // Spelled out.
        let first = used.first().copied().unwrap_or(0) as u32;
        out.put(1, 1);
        out.put(used.len().max(1) as u32 - 1, 1);
        out.put(u32::from(first > 1), 1);
        out.put(first, if first > 1 { 8 } else { 1 });
        let mut lengths = vec![0; counts.len()];
        for &i in &used {
            lengths[i] = 1;
        }
        if let Some(&second) = used.get(1) {
            out.put(second as u32, 8);
        }
        return codes(&lengths);
    }
    let lengths = code_lengths(counts, 15);
    // Each length or run, with what follows it.
    let mut runs: Vec<(usize, u32, u32)> = Vec::new();
    let mut before = 8;
    for run in lengths.chunk_by(|a, b| a == b) {
        let length = run[0];
        let mut left = run.len();
        if length != 0 && length != before {
            runs.push((length.into(), 0, 0));
            before = length;
            left -= 1;
        }
        while left > 0 {
            let (symbol, least, most, bits) = match (length, left) {
                (0, 11..) => (18, 11, 138, 7),
                (0, 3..) => (17, 3, 10, 3),
                (1.., 3..) => (16, 3, 6, 2),
                _ => (usize::from(length), 1, 1, 0),
            };
            let n = left.min(most);
            runs.push((symbol, (n - least) as u32, bits));
            left -= n;
        }
    }
    // Zeros at the end can be left out.
    let needed = runs.iter().rposition(|r| r.0 != 0 && r.0 < 17);
    let needed = needed.map_or(0, |i| i + 1).max(2).min(runs.len());
    let short = needed < runs.len();
    runs.truncate(needed);
    let mut counts = [0; 19];
    for run in &runs {
        counts[run.0] += 1;
    }
    let run_lengths = code_lengths(&counts, 7);
    let run_codes = codes(&run_lengths);
    out.put(0, 1);
    const ORDER: [usize; 19] = [
        17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    ];
    let last = ORDER.iter().rposition(|&i| run_lengths[i] > 0);
    let listed = last.map_or(0, |i| i + 1).max(4);
    out.put(listed as u32 - 4, 4);
    for &i in &ORDER[..listed] {
        out.put(run_lengths[i].into(), 3);
    }
    out.put(short.into(), 1);
    if short {
        let count = needed as u32 - 2;
        let pairs = (32 - count.leading_zeros()).div_ceil(2).max(1);
        out.put(pairs - 1, 3);
        out.put(count, pairs * 2);
    }
    for (symbol, more, bits) in runs {
        let (code, n) = run_codes[symbol];
        out.put(code.into(), n.into());
        out.put(more, bits);
    }
    codes(&lengths)
}

/// Writes one step. The codes are those of all parts after each other.
#[inline(always)]
fn write_token(out: &mut BitWriter, token: Token, code: &Code, first: usize, near: &[u8]) {
    let mut put = |i: usize| {
        let (bits, n) = code[i];
        out.put(bits.into(), n.into());
    };
    if let Token::Copy { length, distance } = token {
        let (class, extra, more) = class_of(length);
        put(256 + class);
        out.put(more, extra);
        let (class, extra, more) = class_of(distance_code(distance, near));
        let (bits, n) = code[first + 768 + class];
        out.put(bits.into(), n.into());
        out.put(more, extra);
    } else {
        token.symbols(first, near, put);
    }
}

fn write_codes(out: &mut BitWriter, counts: &Counts) -> Code {
    let parts = parts(counts.first);
    parts
        .into_iter()
        .flat_map(|p| write_code(out, &counts.all[p]))
        .collect()
}

fn write_cache(out: &mut BitWriter, cache: u8) {
    out.put(u32::from(cache != NO_CACHE), 1);
    if cache != NO_CACHE {
        out.put(cache.into(), 4);
    }
}

/// Writes one of the small pictures that describe the large one.
fn write_small(out: &mut BitWriter, pixels: &[u32], width: usize) {
    let mut matcher = Matcher::new(width, pixels.len());
    matcher.push(pixels);
    matcher.finish();
    matcher.choose_cache();
    write_cache(out, matcher.cache);
    let counts = &matcher.counts;
    let code = write_codes(out, counts);
    for draft in &matcher.drafts {
        let token = draft.settle(matcher.cache);
        write_token(out, token, &code, counts.first, &matcher.near);
    }
}

/// Which of a few sets of codes suits each square of the picture, and what is
/// counted for each set.
fn group(tiles: &[u16], first: usize) -> (Vec<u16>, Vec<Counts>) {
    let size = first + 808;
    let empty = || Counts {
        all: vec![0; size],
        first,
    };
    let add = |to: &mut Counts, tile: &[u16]| {
        for (to, &n) in to.all.iter_mut().zip(tile) {
            *to += u32::from(n);
        }
    };
    let tiles: Vec<&[u16]> = tiles.chunks_exact(size).collect();
    // Squares that take about as many bits in each channel start out together.
    const LEVELS: [usize; 3] = [12, 3, 3];
    let mut one = empty();
    let amounts: Vec<[f32; 3]> = tiles
        .iter()
        .map(|tile| {
            one.all.fill(0);
            add(&mut one, tile);
            let [green, red, blue, ..] = parts(first).map(|p| code_bits(&one.all[p]));
            [green, red, blue]
        })
        .collect();
    let mut bins = vec![0; tiles.len()];
    for channel in 0..3 {
        let of = amounts.iter().map(|a| a[channel]);
        let low = of.clone().fold(f32::INFINITY, f32::min);
        let high = of.clone().fold(0.0, f32::max);
        for (bin, v) in bins.iter_mut().zip(of) {
            let level = (v - low) / (high - low).max(1.0) * LEVELS[channel] as f32;
            *bin = *bin * LEVELS[channel] + (level as usize).min(LEVELS[channel] - 1);
        }
    }
    let gather = |of: &[usize], n: usize| {
        let mut sets: Vec<Counts> = (0..n).map(|_| empty()).collect();
        for (&i, tile) in of.iter().zip(&tiles) {
            add(&mut sets[i], tile);
        }
        sets.retain(|s| s.all.iter().any(|&n| n > 0));
        sets
    };
    let mut sets = gather(&bins, LEVELS.iter().product());
    for _ in 0..2 {
        merge(&mut sets);
        if sets.len() == 1 {
            break;
        }
        // Then each goes where it is cheapest.
        let set_prices: Vec<Vec<u32>> = sets
            .iter()
            .map(|set| {
                let mut out = vec![0; size];
                for part in parts(first) {
                    prices(&set.all[part.clone()], &mut out[part]);
                }
                out
            })
            .collect();
        for (bin, tile) in bins.iter_mut().zip(&tiles) {
            let price = |i: &usize| -> u32 {
                let pairs = tile.iter().zip(&set_prices[*i]);
                pairs.map(|(&n, p)| u32::from(n) * p).sum()
            };
            *bin = (0..sets.len()).min_by_key(price).unwrap_or(0);
        }
        sets = gather(&bins, sets.len());
        // Numbers without a gap.
        let mut seen: Vec<usize> = bins.clone();
        seen.sort_unstable();
        seen.dedup();
        for bin in &mut bins {
            *bin = seen.binary_search(bin).unwrap_or(0);
        }
    }
    if sets.len() == 1 {
        bins.fill(0);
    }
    (bins.iter().map(|&b| b as u16).collect(), sets)
}

/// Joins sets as long as that saves something.
fn merge(sets: &mut Vec<Counts>) {
    let mut bits: Vec<f32> = sets.iter().map(Counts::bits).collect();
    let saves = |sets: &[Counts], bits: &[f32], a: usize, b: usize| {
        bits[a] + bits[b] - sets[a].bits_with(&sets[b])
    };
    let mut pairs = Vec::new();
    for a in 0..sets.len() {
        for b in a + 1..sets.len() {
            pairs.push((saves(sets, &bits, a, b), a, b));
        }
    }
    let mut gone = vec![false; sets.len()];
    while let Some(&(saved, a, b)) = pairs.iter().max_by(|x, y| x.0.total_cmp(&y.0)) {
        if saved <= 0.0 {
            break;
        }
        let other = std::mem::take(&mut sets[b].all);
        for (to, n) in sets[a].all.iter_mut().zip(other) {
            *to += n;
        }
        bits[a] = sets[a].bits();
        gone[b] = true;
        pairs.retain(|p| p.1 != b && p.2 != b);
        for pair in pairs.iter_mut().filter(|p| p.1 == a || p.2 == a) {
            pair.0 = saves(sets, &bits, pair.1, pair.2);
        }
    }
    let mut gone = gone.into_iter();
    sets.retain(|_| !gone.next().unwrap_or(false));
}

/// How the pixels are changed before they are stored.
#[derive(Clone)]
enum Plan {
    /// As numbers in a list of colours, several to a pixel if there are few.
    Palette(Vec<u32>),
    /// As they are, or with green subtracted from red and blue.
    Plain { green: bool },
    /// As the difference to a guess.
    Predict,
}

fn pack_bits(colours: usize) -> u32 {
    match colours {
        ..=2 => 3,
        3..=4 => 2,
        5..=16 => 1,
        _ => 0,
    }
}

/// Predicts rows, and takes out what the colours have in common.
struct Predictor {
    width: usize,
    /// The last row of the previous band, without green, and one more pixel.
    above: Vec<u32>,
    first: bool,
    modes: Vec<u32>,
    colours: Vec<u32>,
    /// Of what is left after predicting, and its prices.
    counts: Vec<[u32; 256]>,
    prices: Vec<[u32; 256]>,
    guesses: Vec<u32>,
    rows: Vec<u32>,
}

/// What is left of `row[from..to]` with one mode, and its price.
#[inline(always)]
fn differences(
    mode: u32,
    row: &[u32],
    above: &[u32],
    prices: &[[u32; 256]],
    out: &mut [u32],
) -> u32 {
    // All start one pixel to the left.
    let n = out.len();
    let (row, above) = (&row[..n + 1], &above[..n + 2]);
    for x in 0..n {
        let guess = guess(mode, row[x], above[x + 1], above[x + 2], above[x]);
        out[x] = sub(row[x + 1], guess);
    }
    price_of(out, prices)
}

#[inline(always)]
fn price_of(pixels: &[u32], prices: &[[u32; 256]]) -> u32 {
    let [blue, green, red, alpha] = prices else {
        return 0;
    };
    let mut sum = 0;
    for p in pixels {
        let [b, g, r, a] = p.to_le_bytes().map(usize::from);
        sum += blue[b] + green[g] + red[r] + alpha[a];
    }
    sum
}

/// Calls [`differences`] with a fixed mode.
#[inline(always)]
fn differences_for(
    mode: u32,
    row: &[u32],
    above: &[u32],
    prices: &[[u32; 256]],
    out: &mut [u32],
) -> u32 {
    macro_rules! run {
        ($($n:literal)*) => {
            match mode {
                $($n => differences($n, row, above, prices, out),)*
                _ => differences(0, row, above, prices, out),
            }
        };
    }
    run!(1 2 3 4 5 6 7 8 9 10 11 12 13)
}

const MODES: u32 = 14;

impl Predictor {
    fn new(width: usize) -> Self {
        // Small differences are the most likely.
        let start = std::array::from_fn(|v| {
            let v = f32::from((v as u8 as i8).unsigned_abs());
            ((1.0 + 2.0 * (1.0 + v).log2()) * PRICE) as u32
        });
        Self {
            width,
            above: vec![0; width + 1],
            first: true,
            modes: Vec::new(),
            colours: Vec::new(),
            counts: vec![[0; 256]; 4],
            prices: vec![start; 4],
            guesses: vec![0; TILE * TILE * MODES as usize],
            rows: Vec::new(),
        }
    }

    /// Changes up to [`TILE`] rows in place.
    fn band(&mut self, band: &mut [u32]) {
        band.iter_mut().for_each(|p| *p = subtract_green(*p));
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            #[target_feature(enable = "avx2")]
            fn avx2(predictor: &mut Predictor, band: &mut [u32]) {
                predictor.predict(band);
            }
            // SAFETY: AVX2 is there.
            unsafe { avx2(self, band) };
            self.learn();
            return;
        }
        self.predict(band);
        self.learn();
    }

    fn learn(&mut self) {
        for (counts, table) in self.counts.iter_mut().zip(&mut self.prices) {
            prices(counts, table);
            counts.iter_mut().for_each(|n| *n -= *n / 4);
        }
    }

    #[inline(always)]
    fn predict(&mut self, band: &mut [u32]) {
        let width = self.width;
        let height = band.len() / width;
        // The band with the row above it, and after each the first pixel of the
        // next, as that is what the last one of a row has to its upper right.
        let across = width + 1;
        let mut rows = std::mem::take(&mut self.rows);
        rows.clear();
        rows.extend_from_slice(&self.above);
        for row in band.chunks_exact(width) {
            rows.extend_from_slice(row);
            rows.push(0);
        }
        for y in 0..height {
            rows[y * across + width] = rows[(y + 1) * across];
        }
        // The first row and column are always predicted in one way.
        let top = usize::from(self.first);
        if self.first {
            band[0] = sub(rows[across], 0xFF00_0000);
            for x in 1..width {
                band[x] = sub(rows[across + x], rows[across + x - 1]);
            }
        }
        for y in top..height {
            band[y * width] = sub(rows[(y + 1) * across], rows[y * across]);
        }
        let mut last_mode = u32::MAX;
        for left in (0..width).step_by(TILE) {
            let from = left.max(1);
            let to = (left + TILE).min(width);
            let n = to.saturating_sub(from);
            let mut best = (u32::MAX, 0);
            if n > 0 && top < height {
                for mode in 0..MODES {
                    let out = &mut self.guesses[mode as usize * TILE * TILE..];
                    // Another mode than before takes a few bits.
                    let mut price = if mode == last_mode {
                        0
                    } else {
                        3 * PRICE as u32
                    };
                    for y in top..height {
                        price += differences_for(
                            mode,
                            &rows[(y + 1) * across + from - 1..],
                            &rows[y * across + from - 1..],
                            &self.prices,
                            &mut out[y * TILE..][..n],
                        );
                        if price >= best.0 {
                            break;
                        }
                    }
                    if price < best.0 {
                        best = (price, mode);
                    }
                }
                let of_mode = &self.guesses[best.1 as usize * TILE * TILE..];
                for y in top..height {
                    band[y * width + from..y * width + to]
                        .copy_from_slice(&of_mode[y * TILE..][..n]);
                }
            }
            last_mode = best.1;
            self.modes.push(0xFF00_0000 | best.1 << 8);
            let colours = self.colours.last().copied().unwrap_or(0xFF00_0000);
            let colours = self.take_colours(band, (left, to), colours);
            self.colours.push(colours);
        }
        self.above.copy_from_slice(&rows[height * across..]);
        self.rows = rows;
        self.first = false;
    }

    /// Finds how much red and blue follow green, and blue follows red, in a
    /// square, and subtracts that. `last` is what the one before used.
    #[inline(always)]
    fn take_colours(&mut self, band: &mut [u32], (from, to): (usize, usize), last: u32) -> u32 {
        let width = self.width;
        let mut square = [0u32; TILE * TILE];
        let mut n = 0;
        for row in band.chunks_exact(width) {
            square[n..n + to - from].copy_from_slice(&row[from..to]);
            n += to - from;
        }
        let square = &mut square[..n];
        let signed = |p: u32| p.to_le_bytes().map(|v| i32::from(v as i8));
        let (mut gg, mut gr, mut gb, mut rr, mut rb) = (0, 0, 0, 0, 0);
        for &p in square.iter() {
            let [b, g, r, _] = signed(p);
            gg += g * g;
            gr += g * r;
            gb += g * b;
            rr += r * r;
            rb += r * b;
        }
        // The least squares, in steps of 1/32.
        let round = |v: f32| (v * 32.0).round().clamp(-127.0, 127.0) as i32;
        let red = round(gr as f32 / gg.max(1) as f32);
        let blue = round(gb as f32 / gg.max(1) as f32);
        let determinant = gg as f32 * rr as f32 - gr as f32 * gr as f32;
        let both = if determinant > 1.0 {
            let green = (gb as f32 * rr as f32 - rb as f32 * gr as f32) / determinant;
            let from_red = (rb as f32 * gg as f32 - gb as f32 * gr as f32) / determinant;
            (round(green), round(from_red))
        } else {
            (blue, 0)
        };
        let [last_red, last_blue, last_mix, _] = signed(last);
        let none = PRICE as u32;
        let price = |of: &dyn Fn(i32, i32, i32) -> i32, prices: &[u32; 256]| -> u32 {
            let each = square.iter().map(|&p| {
                let [b, g, r, _] = signed(p);
                prices[usize::from(of(b, g, r) as u8)]
            });
            each.sum()
        };
        let red = [(last_red, 0), (0, 3 * none), (red, 9 * none)]
            .into_iter()
            .min_by_key(|&(m, extra)| price(&|_, g, r| r - ((m * g) >> 5), &self.prices[2]) + extra)
            .map_or(0, |b| b.0);
        let blue = [
            ((last_blue, last_mix), 0),
            ((0, 0), 6 * none),
            ((blue, 0), 12 * none),
            (both, 18 * none),
        ]
        .into_iter()
        .min_by_key(|&((m, mix), extra)| {
            let of = |b, g, r| b - ((m * g) >> 5) - ((mix * r) >> 5);
            price(&of, &self.prices[0]) + extra
        })
        .map_or((0, 0), |b| b.0);
        for row in band.chunks_exact_mut(width) {
            for p in &mut row[from..to] {
                let [b, g, r, a] = signed(*p);
                let new_red = r - ((red * g) >> 5);
                let new_blue = b - ((blue.0 * g) >> 5) - ((blue.1 * r) >> 5);
                let bytes = [new_blue, g, new_red, a].map(|v| v as u8);
                *p = u32::from_le_bytes(bytes);
                for (counts, v) in self.counts.iter_mut().zip(bytes) {
                    counts[usize::from(v)] += 1;
                }
            }
        }
        u32::from_le_bytes([red as u8, blue.0 as u8, blue.1 as u8, 0xFF])
    }
}

/// Stores a picture in one way.
struct Coder {
    plan: Plan,
    predictor: Option<Predictor>,
    matcher: Matcher,
    /// Of the stored picture, which is narrower with several pixels in one.
    width: usize,
    height: usize,
    /// The alpha of all stored pixels, if it is the same.
    alpha: Option<u8>,
    band: Vec<u32>,
}

impl Coder {
    fn new(plan: Plan, (width, height): (usize, usize), opaque: bool) -> Self {
        let mut stored = width;
        let mut predictor = None;
        let alpha = match &plan {
            Plan::Palette(colours) => {
                stored = blocks(width, 1, pack_bits(colours.len())).0;
                Some(0)
            }
            Plan::Plain { .. } => opaque.then_some(255),
            Plan::Predict => {
                predictor = Some(Predictor::new(width));
                opaque.then_some(0)
            }
        };
        let mut matcher = Matcher::new(stored, stored * height);
        if predictor.is_some() {
            matcher.depth = DEPTH_PREDICTED;
            matcher.far = FAR * PRICE as u32;
        }
        Self {
            plan,
            predictor,
            matcher,
            width: stored,
            height,
            alpha,
            band: Vec::new(),
        }
    }

    /// Adds [`TILE`] rows, or fewer at the end.
    fn push(&mut self, rows: &[u32], width: usize) {
        self.band.clear();
        match &self.plan {
            Plan::Palette(colours) => {
                let bits = pack_bits(colours.len());
                let mut last = (colours[0], 0);
                for row in rows.chunks_exact(width) {
                    self.band.extend(row.chunks(1 << bits).map(|pixels| {
                        let mut packed = 0;
                        for (i, &p) in pixels.iter().enumerate() {
                            if p != last.0 {
                                last = (p, colours.binary_search(&p).unwrap_or(0) as u32);
                            }
                            packed |= last.1 << (i as u32 * (8 >> bits));
                        }
                        packed << 8
                    }));
                }
            }
            Plan::Plain { green: true } => {
                self.band.extend(rows.iter().map(|&p| subtract_green(p)));
            }
            Plan::Plain { .. } => self.band.extend_from_slice(rows),
            Plan::Predict => {
                self.band.extend_from_slice(rows);
                if let Some(predictor) = &mut self.predictor {
                    predictor.band(&mut self.band);
                }
            }
        }
        self.matcher.push(&self.band);
    }

    /// Ends the trial. Returns about how many bits it took so far.
    fn settle(&mut self) -> f32 {
        let more = match &self.plan {
            Plan::Palette(colours) => colours.len() as f32 * 12.0,
            Plan::Plain { .. } => 0.0,
            Plan::Predict => self.predictor.as_ref().map_or(0, |p| p.modes.len()) as f32 * 4.0,
        };
        self.matcher.settle(self.alpha) + more
    }

    /// Everything after the header of the picture.
    fn finish(mut self, out: &mut BitWriter) {
        self.matcher.finish();
        if self.matcher.packed.is_none() {
            self.settle();
        }
        match &self.plan {
            Plan::Palette(colours) => {
                out.put(0b111, 3);
                out.put(colours.len() as u32 - 1, 8);
                let mut last = 0;
                let steps: Vec<u32> = colours
                    .iter()
                    .map(|&c| sub(c, std::mem::replace(&mut last, c)))
                    .collect();
                write_small(out, &steps, steps.len());
            }
            Plan::Plain { green } => {
                if *green {
                    out.put(0b101, 3);
                }
            }
            Plan::Predict => {
                let predictor = self.predictor.take().expect("it was made with this plan");
                let across = blocks(self.width, 1, TILE_BITS).0;
                out.put(0b101, 3);
                out.put(0b001, 3);
                out.put(TILE_BITS - 2, 3);
                write_small(out, &predictor.modes, across);
                if predictor.colours.iter().any(|&c| c != 0xFF00_0000) {
                    out.put(0b011, 3);
                    out.put(TILE_BITS - 2, 3);
                    write_small(out, &predictor.colours, across);
                }
            }
        }
        out.put(0, 1);
        self.write_pixels(out);
    }

    fn write_pixels(self, out: &mut BitWriter) {
        let (width, height) = (self.width, self.height);
        let Matcher {
            near,
            cache,
            packed,
            ..
        } = self.matcher;
        let Some(Packed {
            blocks: packed,
            size,
            alpha,
            ..
        }) = packed
        else {
            return;
        };
        let mut bits = 4;
        while bits < 9 && {
            let (w, h) = blocks(width, height, bits);
            w * h > MAX_REGIONS
        } {
            bits += 1;
        }
        let (across, down) = blocks(width, height, bits);
        let first = Counts::new(cache).first;
        // Calls it with each step and the square that it starts in.
        let mut place = Place {
            x: 0,
            y: 0,
            width,
            bits,
            across,
        };
        let mut tiles = vec![0u16; across * down * (first + 808)];
        for block in &packed {
            Packed::read(block, size, alpha, |token| {
                let tile = &mut tiles[place.square() * (first + 808)..][..first + 808];
                token.symbols(first, &near, |i| tile[i] = tile[i].saturating_add(1));
                place.advance(token.length());
            });
        }
        let (map, sets) = group(&tiles, first);
        drop(tiles);
        write_cache(out, cache);
        out.put(u32::from(sets.len() > 1), 1);
        if sets.len() > 1 {
            out.put(bits - 2, 3);
            let map: Vec<u32> = map
                .iter()
                .map(|&n| 0xFF00_0000 | u32::from(n) << 8)
                .collect();
            write_small(out, &map, across);
        }
        let codes: Vec<Code> = sets.iter().map(|set| write_codes(out, set)).collect();
        // The rows that wait go away as the result grows, so that should not move.
        let mut total_bits = 0;
        for (set, code) in sets.iter().zip(&codes) {
            let pairs = set.all.iter().zip(code);
            total_bits += pairs
                .map(|(&n, c)| n as usize * usize::from(c.1))
                .sum::<usize>();
            for (i, start) in [(24, 256), (40, first + 768)] {
                for class in 4..i {
                    total_bits += set.all[start + class] as usize * ((class - 2) >> 1);
                }
            }
        }
        out.out.reserve_exact(total_bits / 8 + 16);
        (place.x, place.y) = (0, 0);
        for block in packed {
            Packed::read(&block, size, alpha, |token| {
                let code = &codes[usize::from(map[place.square()])];
                write_token(out, token, code, first, &near);
                place.advance(token.length());
            });
        }
    }
}

/// A pixel of the stored picture, and the square it is in.
struct Place {
    x: usize,
    y: usize,
    width: usize,
    bits: u32,
    across: usize,
}

impl Place {
    #[inline(always)]
    fn square(&self) -> usize {
        (self.y >> self.bits) * self.across + (self.x >> self.bits)
    }

    #[inline(always)]
    fn advance(&mut self, n: usize) {
        self.x += n;
        if self.x >= self.width {
            self.y += self.x / self.width;
            self.x %= self.width;
        }
    }
}

/// The colours of a picture, as long as there are at most 256.
struct Colours {
    list: Vec<u32>,
    /// By a hash, one more than the place in the list.
    slots: Vec<u16>,
}

impl Colours {
    /// The place of a colour, which is added if it is new.
    #[inline(always)]
    fn number(&mut self, p: u32) -> Option<u8> {
        let mut slot = (p.wrapping_mul(0x9E37_79B1) >> 22) as usize;
        loop {
            let at = self.slots[slot];
            if at == 0 {
                if self.list.len() == 256 {
                    return None;
                }
                self.list.push(p);
                self.slots[slot] = self.list.len() as u16;
                return Some((self.list.len() - 1) as u8);
            }
            if self.list[usize::from(at) - 1] == p {
                return Some((at - 1) as u8);
            }
            slot = (slot + 1) % self.slots.len();
        }
    }
}

/// Encodes a picture. `next` puts the next row in what it is given. The result is
/// a VP8L picture without its five bytes of header.
///
/// Also returns whether any pixel is see-through.
pub(super) fn encode(
    (width, height): (usize, usize),
    has_alpha: bool,
    mut next: impl FnMut(&mut [u32]) -> Result<()>,
) -> Result<(Vec<u8>, bool)> {
    // Rows are kept as numbers of colours until there are too many.
    let mut colours = Colours {
        list: Vec::new(),
        slots: vec![0; 1 << 10],
    };
    let mut kept: std::collections::VecDeque<Vec<u8>> = Default::default();
    let mut row = vec![0; width];
    // A row that did not fit in.
    let mut waiting = false;
    let mut see_through = false;
    let read = |row: &mut [u32],
                see_through: &mut bool,
                next: &mut dyn FnMut(&mut [u32]) -> Result<()>| {
        next(row)?;
        if has_alpha && !*see_through {
            *see_through = row.iter().any(|p| p >> 24 != 255);
        }
        Ok::<(), Error>(())
    };
    while kept.len() < height && !waiting {
        read(&mut row, &mut see_through, &mut next)?;
        let mut numbers = Vec::with_capacity(width);
        let mut last = None;
        for &p in &row {
            match last {
                Some((colour, n)) if colour == p => numbers.push(n),
                _ => match colours.number(p) {
                    Some(n) => {
                        last = Some((p, n));
                        numbers.push(n);
                    }
                    None => {
                        waiting = true;
                        break;
                    }
                },
            }
        }
        if !waiting {
            kept.push_back(numbers);
        }
    }
    let few = !waiting;

    // Fills whole bands. The rows come from what was kept, then from the source.
    let mut left = height;
    let mut take = |rows: usize, out: &mut Vec<u32>, see_through: &mut bool| {
        out.clear();
        let rows = rows.min(left);
        left -= rows;
        for _ in 0..rows {
            if let Some(numbers) = kept.pop_front() {
                out.extend(numbers.iter().map(|&n| colours.list[usize::from(n)]));
            } else if std::mem::take(&mut waiting) {
                out.extend_from_slice(&row);
            } else {
                read(&mut row, see_through, &mut next)?;
                out.extend_from_slice(&row);
            }
        }
        Ok::<bool, Error>(rows > 0)
    };
    let mut start = Vec::new();
    take(
        (TRIAL / width).max(1).next_multiple_of(TILE),
        &mut start,
        &mut see_through,
    )?;
    let whole = start.len() == width * height;

    let mut plans = vec![Plan::Predict];
    if few {
        let mut list = colours.list.clone();
        list.sort_unstable();
        plans.push(Plan::Palette(list));
    } else {
        let bits = |f: fn(u32) -> u32| {
            let mut counts = Counts::new(NO_CACHE);
            for &p in &start {
                counts.add(Token::Pixel(f(p)), &[]);
            }
            counts.bits()
        };
        plans.push(Plan::Plain {
            green: bits(subtract_green) < bits(|p| p),
        });
    }
    let writer = || BitWriter {
        out: Vec::new(),
        value: 0,
        bits: 0,
    };
    let mut best: Option<(f32, Coder)> = None;
    let mut smallest: Option<Vec<u8>> = None;
    for plan in plans {
        let mut coder = Coder::new(plan, (width, height), !has_alpha);
        for band in start.chunks(TILE * width) {
            coder.push(band, width);
        }
        if whole {
            // Then there is no need to guess.
            let mut out = writer();
            coder.finish(&mut out);
            let out = out.finish();
            if smallest.as_ref().is_none_or(|s| out.len() < s.len()) {
                smallest = Some(out);
            }
        } else {
            let bits = coder.settle();
            if best.as_ref().is_none_or(|b| bits < b.0) {
                best = Some((bits, coder));
            }
        }
    }
    if let Some(out) = smallest {
        return Ok((out, see_through));
    }
    let (_, mut coder) = best.expect("there are always two plans");
    let mut band = start;
    while take(TILE, &mut band, &mut see_through)? {
        coder.push(&band, width);
    }
    drop(band);
    let mut out = writer();
    coder.finish(&mut out);
    Ok((out.finish(), see_through))
}

/// Puts the header before a picture from [`encode`].
pub(super) fn add_header(data: &mut Vec<u8>, (width, height): (usize, usize), see_through: bool) {
    let sizes = (width as u32 - 1) | (height as u32 - 1) << 14 | u32::from(see_through) << 28;
    let [a, b, c, d] = sizes.to_le_bytes();
    data.splice(..0, [0x2F, a, b, c, d]);
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::metadata::Metadata;
    use crate::row::{ImageInfo, PixelFormat, Pixels};
    use crate::webp::encode_lossless;

    fn random(seed: u32) -> impl FnMut(u32) -> u32 {
        let mut seed = seed.wrapping_mul(0x9E37_79B1) | 1;
        move |below| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed % below
        }
    }

    /// Encodes, checks that two decoders give the same back, and returns the size.
    fn check((width, height): (usize, usize), format: PixelFormat, data: Vec<u8>) -> usize {
        let info = ImageInfo {
            width,
            height,
            format,
        };
        let source = Pixels {
            info,
            data: data.clone(),
            y: 0,
        };
        let mut file = Vec::new();
        encode_lossless(source, Metadata::default(), &mut file).unwrap();
        // As red, green, blue and alpha.
        let expected: Vec<u8> = data
            .chunks_exact(format.channels())
            .flat_map(|p| match *p {
                [v] => [v, v, v, 255],
                [v, a] => [v, v, v, a],
                [r, g, b] => [r, g, b, 255],
                _ => [p[0], p[1], p[2], p[3]],
            })
            .collect();
        let opaque = |data: Vec<u8>, channels: usize| -> Vec<u8> {
            let pixels = data.chunks_exact(channels);
            pixels
                .flat_map(|p| [p[0], p[1], p[2], p.get(3).copied().unwrap_or(255)])
                .collect()
        };
        let mut decoder = image_webp::WebPDecoder::new(Cursor::new(&file)).unwrap();
        assert_eq!(decoder.dimensions(), (width as u32, height as u32));
        let mut out = vec![0; decoder.output_buffer_size().unwrap()];
        decoder.read_image(&mut out).unwrap();
        let channels = out.len() / (width * height);
        assert!(opaque(out, channels) == expected, "{info:?} elsewhere");

        let png = crate::from_bytes(&file[..]).png().to_bytes().unwrap();
        let mut reader = png::Decoder::new(Cursor::new(png)).read_info().unwrap();
        let mut out = vec![0; reader.output_buffer_size().unwrap()];
        reader.next_frame(&mut out).unwrap();
        let channels = reader.info().color_type.samples();
        assert!(opaque(out, channels) == expected, "{info:?} here");
        file.len()
    }

    const SIZES: [(usize, usize); 10] = [
        (1, 1),
        (1, 50),
        (50, 1),
        (2, 33),
        (3, 3),
        (15, 17),
        (16, 16),
        (17, 40),
        (33, 65),
        (130, 70),
    ];

    #[test]
    fn every_kind_of_picture_comes_back_exactly() {
        use PixelFormat::{Luma, LumaA, Rgb, Rgba};
        for (i, size) in SIZES.into_iter().enumerate() {
            for format in [Luma, LumaA, Rgb, Rgba] {
                let channels = format.channels();
                let n = size.0 * size.1 * channels;
                let mut next = random(i as u32 + 1);
                // Noise, also in the colour of pixels that cannot be seen.
                let mut noise: Vec<u8> = (0..n).map(|_| next(256) as u8).collect();
                check(size, format, noise.clone());
                if format.has_alpha() {
                    noise
                        .chunks_exact_mut(channels)
                        .for_each(|p| p[channels - 1] = 0);
                    check(size, format, noise);
                }
                // Smooth, with a little noise and an edge.
                let smooth = (0..n).map(|i| {
                    let (x, y) = (i / channels % size.0, i / channels / size.0);
                    let edge = if x > y { 60 } else { 0 };
                    (x * 2 + y + i % channels * 9 + edge) as u8 ^ next(3) as u8
                });
                check(size, format, smooth.collect());
                // Copies of all lengths and distances.
                let mut copied: Vec<u8> = Vec::new();
                while copied.len() < n {
                    let from = next(copied.len() as u32 + 1) as usize;
                    for i in from..from + next(300) as usize {
                        let v = copied.get(i).copied();
                        copied.push(v.unwrap_or(next(256) as u8));
                    }
                    copied.push(next(256) as u8);
                }
                copied.truncate(n);
                check(size, format, copied);
            }
        }
    }

    #[test]
    fn any_number_of_colours_works() {
        for colours in [1, 2, 3, 4, 5, 16, 17, 255, 256, 257, 300] {
            for size in [(61, 43), (8, 301), (2, 200)] {
                let mut next = random(colours);
                let list: Vec<[u8; 4]> = (0..colours)
                    .map(|i| (i.wrapping_mul(0x9E37_79B1)).to_le_bytes())
                    .collect();
                let runs = (0..size.0 * size.1).flat_map(|i| {
                    let pick = if i % 7 < 3 {
                        i as u32 / 40
                    } else {
                        next(colours)
                    };
                    list[(pick % colours) as usize]
                });
                check(size, PixelFormat::Rgba, runs.collect());
            }
        }
    }

    #[test]
    fn pictures_larger_than_the_trial_come_back_exactly() {
        let size = (1000, 700);
        let n = size.0 * size.1;
        // One colour needs almost nothing, with copies of the full length.
        assert!(check(size, PixelFormat::Rgb, vec![7; n * 3]) < 200);
        // Few colours until close to the end.
        let mut next = random(3);
        let late = |i: usize, v: u32| if i < n * 3 - 9000 { 40 } else { v as u8 };
        let data = (0..n * 3).map(|i| late(i, next(256))).collect();
        check(size, PixelFormat::Rgb, data);
        // Smooth above, a drawing below, and transparent on one side.
        let data: Vec<u8> = (0..n)
            .flat_map(|i| {
                let (x, y) = (i % size.0, i / size.0);
                let alpha = (x / 4).min(255) as u8;
                if y < 300 {
                    let noise = next(4) as usize;
                    [x / 5 + noise, y + noise, x / 9 + y / 2].map(|v| v as u8)
                } else {
                    [
                        (x / 30 * 40) as u8,
                        (y / 20 * 30) as u8,
                        next(2) as u8 * 200,
                    ]
                }
                .into_iter()
                .chain([alpha])
            })
            .collect();
        let bytes = check(size, PixelFormat::Rgba, data);
        assert!(bytes < n * 3 / 4, "{bytes}");
    }

    #[test]
    fn lengths_of_codes_stay_within_the_limit() {
        // These would need a code of 29 bits.
        let mut counts = vec![1u32, 1];
        while counts.len() < 30 {
            counts.push(counts[counts.len() - 1] + counts[counts.len() - 2]);
        }
        for limit in [7, 15] {
            let lengths = code_lengths(&counts, limit);
            assert!(lengths.iter().all(|l| (1..=limit).contains(l)));
            let filled: u32 = lengths.iter().map(|l| 1 << (limit - l)).sum();
            assert_eq!(filled, 1 << limit);
        }
        assert_eq!(code_lengths(&[0, 5, 0], 7), [0, 1, 0]);
        assert_eq!(code_lengths(&[1, 1, 2], 7), [2, 2, 1]);
    }

    #[test]
    fn subtracting_undoes_adding() {
        let mut next = random(9);
        for _ in 0..1000 {
            let (a, b) = (next(u32::MAX), next(u32::MAX));
            let each: [u8; 4] =
                std::array::from_fn(|i| a.to_le_bytes()[i].wrapping_sub(b.to_le_bytes()[i]));
            assert_eq!(sub(a, b).to_le_bytes(), each);
        }
    }

    #[test]
    fn a_profile_is_kept() {
        let info = ImageInfo {
            width: 5,
            height: 4,
            format: PixelFormat::Rgba,
        };
        let source = Pixels {
            info,
            data: (0..80).collect(),
            y: 0,
        };
        let mut file = Vec::new();
        let metadata = Metadata {
            profile: Some(vec![1, 2, 3]),
            ..Default::default()
        };
        encode_lossless(source, metadata, &mut file).unwrap();
        let mut decoder = image_webp::WebPDecoder::new(Cursor::new(file)).unwrap();
        assert_eq!(decoder.icc_profile().unwrap(), Some(vec![1, 2, 3]));
        let mut out = vec![0; 80];
        decoder.read_image(&mut out).unwrap();
        assert!(out.into_iter().eq(0..80));
    }
}
