//! Throwaway experiment: how fast can baseline JPEG entropy decoding be?
//! Only handles files without restart markers. Not safe for untrusted input.
//! The reduced-size IDCTs are for timing only; their output is unchecked.
//! Usage: research <in.jpg>...

use std::{hint::black_box, time::Instant};
use zune_core::bytestream::ZCursor;
use zune_jpeg::{JpegDecoder, RawImcuRowStatus};

const ZZ: [u8; 80] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
    63, 63, 63, 63, 63, 63,
];
const L: u32 = 12;

/// entry: bits 0-7 total length, 8-12 code length, 13-16 size, 17-23 advance (run+1, or 64 for EOB)
#[derive(Clone)]
struct Table {
    fast: Vec<u32>,
    slow: Vec<u32>,
}
fn table(counts: &[u8], vals: &[u8]) -> Table {
    let mut slow = vec![0u32; 1 << 16];
    let (mut code, mut k) = (0u32, 0);
    for len in 1..=16u32 {
        for _ in 0..counts[len as usize - 1] {
            let v = vals[k] as u32;
            k += 1;
            let (run, size) = (v >> 4, v & 15);
            let adv = if v == 0 { 64 } else { run + 1 };
            let e = (len + size) | len << 8 | size << 13 | adv << 17;
            let lo = (code << (16 - len)) as usize;
            slow[lo..lo + (1 << (16 - len))].fill(e);
            code += 1;
        }
        code <<= 1;
    }
    let fast = (0..1usize << L)
        .map(|i| {
            let e = slow[i << (16 - L)];
            if (e >> 8 & 31) <= L {
                e
            } else {
                0
            }
        })
        .collect();
    Table { fast, slow }
}

struct Info {
    comps: Vec<(usize, usize, usize)>,
    dc: Vec<Table>,
    ac: Vec<Table>,
    sel: Vec<(usize, usize)>,
    w: usize,
    h: usize,
    data: usize,
}
fn parse(b: &[u8]) -> Info {
    let e = Table {
        fast: vec![],
        slow: vec![],
    };
    let mut i = Info {
        comps: vec![],
        dc: vec![e.clone(); 4],
        ac: vec![e; 4],
        sel: vec![],
        w: 0,
        h: 0,
        data: 0,
    };
    let mut p = 2;
    loop {
        let (m, n) = (b[p + 1], (b[p + 2] as usize) << 8 | b[p + 3] as usize);
        let s = &b[p + 4..p + 2 + n];
        match m {
            0xC0 => {
                i.h = (s[1] as usize) << 8 | s[2] as usize;
                i.w = (s[3] as usize) << 8 | s[4] as usize;
                i.comps = s[6..]
                    .chunks(3)
                    .map(|c| (c[0] as usize, (c[1] >> 4) as usize, (c[1] & 15) as usize))
                    .collect();
            }
            0xC4 => {
                let mut q = 0;
                while q < s.len() {
                    let id = s[q];
                    let c = &s[q + 1..q + 17];
                    let t: usize = c.iter().map(|&x| x as usize).sum();
                    let tb = table(c, &s[q + 17..q + 17 + t]);
                    if id >> 4 == 0 {
                        i.dc[(id & 15) as usize] = tb
                    } else {
                        i.ac[(id & 15) as usize] = tb
                    }
                    q += 17 + t;
                }
            }
            0xDA => {
                i.sel = s[1..1 + 2 * s[0] as usize]
                    .chunks(2)
                    .map(|c| ((c[1] >> 4) as usize, (c[1] & 15) as usize))
                    .collect();
                i.data = p + 2 + n;
                return i;
            }
            _ => {}
        }
        p += 2 + n;
    }
}
fn unstuff(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(b.len() + 16);
    let mut p = 0;
    loop {
        let n = memchr::memchr(0xFF, &b[p..]).unwrap_or(b.len() - p);
        out.extend_from_slice(&b[p..p + n]);
        p += n;
        if p + 1 >= b.len() || b[p + 1] != 0 {
            break;
        }
        out.push(0xFF);
        p += 2;
    }
    out.extend([0; 16]);
    out
}

/// Skipping `keep`: coefficients at or past this zigzag position are parsed but not stored.
#[inline(always)]
fn decode(b: &[u8]) -> (u64, usize, i64) {
    let info = parse(b);
    let d = unstuff(&b[info.data..]);
    let (hm, vm) = (
        info.comps.iter().map(|c| c.1).max().unwrap(),
        info.comps.iter().map(|c| c.2).max().unwrap(),
    );
    let mcus = info.w.div_ceil(8 * hm) * info.h.div_ceil(8 * vm);
    let (mut buf, mut bits, mut p) = (0u64, 0u32, 0usize);
    let mut check = 0u64;
    let mut coefs = 0usize;
    let mut dcsum = 0i64;
    let mut pred = [0i32; 4];
    let mut block = [0i16; 64];
    macro_rules! refill {
        () => {{
            // SAFETY (prototype): p is clamped so the 8 bytes are inside `d`.
            let v = u64::from_be(unsafe {
                d.as_ptr()
                    .add(p.min(d.len() - 8))
                    .cast::<u64>()
                    .read_unaligned()
            });
            buf |= v >> bits;
            p += ((63 - bits) >> 3) as usize;
            bits |= 56;
        }};
    }
    macro_rules! sym {
        ($t:expr) => {{
            let mut e = unsafe { *$t.fast.get_unchecked((buf >> (64 - L)) as usize) };
            if e == 0 {
                e = unsafe { *$t.slow.get_unchecked((buf >> 48) as usize) };
            }
            let clen = e >> 8 & 31;
            let size = e >> 13 & 15;
            // value bits, sign extended the JPEG way, without branches; size 0 gives 0
            let x = buf << clen;
            let neg = ((x as i64 >> 63) as u64) ^ u64::MAX;
            let v = ((x >> 1) >> (63 - size)) as i32 + ((neg as i32) & ((-1i32 << size) + 1));
            let t = e & 255;
            buf <<= t;
            bits -= t;
            (v, e >> 17)
        }};
    }
    for _ in 0..mcus {
        for (ci, c) in info.comps.iter().enumerate() {
            let (dc, ac) = (&info.dc[info.sel[ci].0], &info.ac[info.sel[ci].1]);
            for _ in 0..c.1 * c.2 {
                block = [0; 64];
                refill!();
                let (v, _) = sym!(dc);
                pred[ci] += v;
                block[0] = pred[ci] as i16;
                dcsum += pred[ci] as i64;
                let mut pos = 0usize;
                loop {
                    let (v, adv) = sym!(ac);
                    pos += adv as usize;
                    if pos >= 64 {
                        break;
                    }
                    unsafe {
                        *block.get_unchecked_mut((ZZ[pos] & 63) as usize) = v as i16;
                    }
                    coefs += 1;
                    refill!();
                    if pos == 63 {
                        break;
                    }
                }
                black_box(&block);
                check = check.wrapping_mul(31).wrapping_add(block[1] as u64);
            }
        }
    }
    black_box(check);
    let used = p * 8 - bits as usize;
    let total = (d.len() - 16) * 8;
    assert!(
        total >= used && total - used < 8,
        "did not end at the end: used {used} of {total}"
    );
    (check, coefs, dcsum)
}
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn decode_bmi(b: &[u8]) -> (u64, usize, i64) {
    decode(b)
}

const ZT: [u8; 208] = {
    let mut t = [64u8; 208];
    let mut i = 0;
    while i < 64 {
        t[i] = ZZ[i];
        i += 1;
    }
    t
};
/// Two symbols per lookup. bits 0-7 total len, 8-15 adv1, 16-23 adv1+adv2, 32-47 v1, 48-63 v2. 0 = does not fit.
fn pairs(t: &Table, l: u32) -> Vec<u64> {
    let one = |x: u32, have: u32| -> Option<(u32, u32, i16)> {
        // x: 16 bits left aligned, `have` valid
        let e = t.slow[x as usize];
        let (tot, c, s, adv) = (e & 255, e >> 8 & 31, e >> 13 & 15, e >> 17);
        if e == 0 || tot > have {
            return None;
        }
        let v = if s == 0 {
            0
        } else {
            let r = (x << c & 0xFFFF) >> (16 - s);
            if r >> (s - 1) == 1 {
                r as i32
            } else {
                r as i32 - (1 << s) + 1
            }
        };
        Some((tot, adv, v as i16))
    };
    (0..1u32 << l)
        .map(|i| {
            let x = i << (16 - l);
            let Some((t1, a1, v1)) = one(x, l) else {
                return 0;
            };
            let (t2, a2, v2) = if a1 >= 64 {
                (0, 0, v1)
            } else {
                one(x << t1 & 0xFFFF, l - t1).unwrap_or((0, 0, v1))
            };
            (t1 + t2) as u64
                | (t1 as u64) << 24
                | (a1 as u64) << 8
                | ((a1 + a2) as u64) << 16
                | (v1 as u16 as u64) << 32
                | (v2 as u16 as u64) << 48
        })
        .collect()
}

/// MODE 0: refill every 2 symbols. 1: refill when low. 2: pairs, refill each lookup. 3: pairs, refill when low.
#[inline(always)]
fn decode2<const MODE: u32, const PL: u32>(b: &[u8]) -> (u64, usize, i64) {
    let info = parse(b);
    let d = unstuff(&b[info.data..]);
    let pt: Vec<Vec<u64>> = info
        .ac
        .iter()
        .map(|t| {
            if MODE >= 2 && !t.slow.is_empty() {
                pairs(t, PL)
            } else {
                vec![]
            }
        })
        .collect();
    let (hm, vm) = (
        info.comps.iter().map(|c| c.1).max().unwrap(),
        info.comps.iter().map(|c| c.2).max().unwrap(),
    );
    let mcus = info.w.div_ceil(8 * hm) * info.h.div_ceil(8 * vm);
    let (mut buf, mut bits, mut p) = (0u64, 0u32, 0usize);
    let mut check = 0u64;
    let mut dcsum = 0i64;
    let mut pred = [0i32; 4];
    let mut block = [0i16; 80];
    macro_rules! refill {
        () => {{
            let v = u64::from_be(unsafe {
                d.as_ptr()
                    .add(p.min(d.len() - 8))
                    .cast::<u64>()
                    .read_unaligned()
            });
            buf |= v >> bits;
            p += ((63 - bits) >> 3) as usize;
            bits |= 56;
        }};
    }
    macro_rules! sym {
        ($t:expr) => {{
            let mut e = unsafe { *$t.fast.get_unchecked((buf >> (64 - L)) as usize) };
            if e == 0 {
                e = unsafe { *$t.slow.get_unchecked((buf >> 48) as usize) };
            }
            let clen = e >> 8 & 31;
            let size = e >> 13 & 15;
            let x = buf << clen;
            let neg = ((x as i64 >> 63) as u64) ^ u64::MAX;
            let v = ((x >> 1) >> (63 - size)) as i32 + ((neg as i32) & ((-1i32 << size) + 1));
            let t = e & 255;
            buf <<= t;
            bits -= t;
            (v, e >> 17)
        }};
    }
    for _ in 0..mcus {
        for (ci, c) in info.comps.iter().enumerate() {
            let (dc, ac, pr) = (
                &info.dc[info.sel[ci].0],
                &info.ac[info.sel[ci].1],
                &pt[info.sel[ci].1],
            );
            for _ in 0..c.1 * c.2 {
                block[..64].fill(0);
                refill!();
                let (v, _) = sym!(dc);
                pred[ci] += v;
                block[0] = pred[ci] as i16;
                dcsum += pred[ci] as i64;
                let mut pos = 0usize;
                loop {
                    if MODE == 0 || MODE == 2 || bits < 32 {
                        refill!();
                    }
                    if MODE >= 2 {
                        let e = unsafe { *pr.get_unchecked((buf >> (64 - PL)) as usize) };
                        if e != 0 {
                            let (p1, p2) = (
                                pos + (e >> 8 & 255) as usize,
                                pos + (e >> 16 & 255) as usize,
                            );
                            // A full block has no end code: a second symbol would belong to the next one.
                            if p1 == 63 {
                                let t = (e >> 24 & 255) as u32;
                                buf <<= t;
                                bits -= t;
                                block[63] = (e >> 32) as i16;
                                break;
                            }
                            let t = (e & 255) as u32;
                            buf <<= t;
                            bits -= t;
                            unsafe {
                                *block.get_unchecked_mut(*ZT.get_unchecked(p1) as usize) =
                                    (e >> 32) as i16;
                                *block.get_unchecked_mut(*ZT.get_unchecked(p2) as usize) =
                                    (e >> 48) as i16;
                            }
                            pos = p2;
                        } else {
                            let (v, adv) = sym!(ac);
                            pos += adv as usize;
                            unsafe {
                                *block.get_unchecked_mut(*ZT.get_unchecked(pos) as usize) =
                                    v as i16;
                            }
                        }
                        if pos >= 63 {
                            break;
                        }
                    } else {
                        let (v, adv) = sym!(ac);
                        pos += adv as usize;
                        if pos >= 64 {
                            break;
                        }
                        unsafe {
                            *block.get_unchecked_mut(ZZ[pos] as usize) = v as i16;
                        }
                        if pos == 63 {
                            break;
                        }
                        if MODE == 0 {
                            let (v, adv) = sym!(ac);
                            pos += adv as usize;
                            if pos >= 64 {
                                break;
                            }
                            unsafe {
                                *block.get_unchecked_mut(ZZ[pos] as usize) = v as i16;
                            }
                            if pos == 63 {
                                break;
                            }
                        }
                    }
                }
                black_box(&block);
                check = check.wrapping_mul(31).wrapping_add(block[1] as u64);
                for &v in &block[..64] {
                    if CHECK {
                        check = check.wrapping_mul(1099511628211).wrapping_add(v as u64);
                    }
                }
            }
        }
    }
    let used = p * 8 - bits as usize;
    let total = (d.len() - 16) * 8;
    assert!(total >= used && total - used < 8, "used {used} of {total}");
    (check, 0, dcsum)
}
/// MODE 0: refill every 2 symbols. 1: refill when low. 2: pairs, refill each lookup. 3: pairs, refill when low.
#[inline(always)]
fn decode3<const MODE: u32, const PL: u32, const N: usize>(b: &[u8]) -> Vec<Vec<u8>> {
    let info = parse(b);
    let d = unstuff(&b[info.data..]);
    let pt: Vec<Vec<u64>> = info
        .ac
        .iter()
        .map(|t| {
            if MODE >= 2 && !t.slow.is_empty() {
                pairs(t, PL)
            } else {
                vec![]
            }
        })
        .collect();
    let (hm, vm) = (
        info.comps.iter().map(|c| c.1).max().unwrap(),
        info.comps.iter().map(|c| c.2).max().unwrap(),
    );
    let mcus = info.w.div_ceil(8 * hm) * info.h.div_ceil(8 * vm);
    let (mut buf, mut bits, mut p) = (0u64, 0u32, 0usize);
    let mut check = 0u64;
    let mut dcsum = 0i64;
    let mut pred = [0i32; 4];
    let mut block = [0i16; 80];
    let mcx = info.w.div_ceil(8 * hm);
    // one strip per component, reused: streaming, like the real thing
    let mut strips: Vec<Vec<u8>> = info
        .comps
        .iter()
        .map(|c| vec![0u8; mcx * c.1 * N * c.2 * N])
        .collect();
    let q: Vec<[i32; 64]> = quant(b, info.comps.len());
    macro_rules! refill {
        () => {{
            let v = u64::from_be(unsafe {
                d.as_ptr()
                    .add(p.min(d.len() - 8))
                    .cast::<u64>()
                    .read_unaligned()
            });
            buf |= v >> bits;
            p += ((63 - bits) >> 3) as usize;
            bits |= 56;
        }};
    }
    macro_rules! sym {
        ($t:expr) => {{
            let mut e = unsafe { *$t.fast.get_unchecked((buf >> (64 - L)) as usize) };
            if e == 0 {
                e = unsafe { *$t.slow.get_unchecked((buf >> 48) as usize) };
            }
            let clen = e >> 8 & 31;
            let size = e >> 13 & 15;
            let x = buf << clen;
            let neg = ((x as i64 >> 63) as u64) ^ u64::MAX;
            let v = ((x >> 1) >> (63 - size)) as i32 + ((neg as i32) & ((-1i32 << size) + 1));
            let t = e & 255;
            buf <<= t;
            bits -= t;
            (v, e >> 17)
        }};
    }
    for m in 0..mcus {
        let mx = m % mcx;
        if mx == 0 && m > 0 {
            black_box(&strips);
        }
        for (ci, c) in info.comps.iter().enumerate() {
            let (dc, ac, pr) = (
                &info.dc[info.sel[ci].0],
                &info.ac[info.sel[ci].1],
                &pt[info.sel[ci].1],
            );
            for bi in 0..c.1 * c.2 {
                block[..64].fill(0);
                refill!();
                let (v, _) = sym!(dc);
                pred[ci] += v;
                block[0] = pred[ci] as i16;
                dcsum += pred[ci] as i64;
                let mut pos = 0usize;
                loop {
                    if MODE == 0 || MODE == 2 || bits < 32 {
                        refill!();
                    }
                    if MODE >= 2 {
                        let e = unsafe { *pr.get_unchecked((buf >> (64 - PL)) as usize) };
                        if e != 0 {
                            let (p1, p2) = (
                                pos + (e >> 8 & 255) as usize,
                                pos + (e >> 16 & 255) as usize,
                            );
                            // A full block has no end code: a second symbol would belong to the next one.
                            if p1 == 63 {
                                let t = (e >> 24 & 255) as u32;
                                buf <<= t;
                                bits -= t;
                                block[63] = (e >> 32) as i16;
                                break;
                            }
                            let t = (e & 255) as u32;
                            buf <<= t;
                            bits -= t;
                            unsafe {
                                *block.get_unchecked_mut(*ZT.get_unchecked(p1) as usize) =
                                    (e >> 32) as i16;
                                *block.get_unchecked_mut(*ZT.get_unchecked(p2) as usize) =
                                    (e >> 48) as i16;
                            }
                            pos = p2;
                        } else {
                            let (v, adv) = sym!(ac);
                            pos += adv as usize;
                            unsafe {
                                *block.get_unchecked_mut(*ZT.get_unchecked(pos) as usize) =
                                    v as i16;
                            }
                        }
                        if pos >= 63 {
                            break;
                        }
                    } else {
                        let (v, adv) = sym!(ac);
                        pos += adv as usize;
                        if pos >= 64 {
                            break;
                        }
                        unsafe {
                            *block.get_unchecked_mut(ZZ[pos] as usize) = v as i16;
                        }
                        if pos == 63 {
                            break;
                        }
                        if MODE == 0 {
                            let (v, adv) = sym!(ac);
                            pos += adv as usize;
                            if pos >= 64 {
                                break;
                            }
                            unsafe {
                                *block.get_unchecked_mut(ZZ[pos] as usize) = v as i16;
                            }
                            if pos == 63 {
                                break;
                            }
                        }
                    }
                }
                let stride = mcx * c.1 * N;
                let off = (bi / c.1) * N * stride + (mx * c.1 + bi % c.1) * N;
                idct::<N>(&block, &q[ci], &mut strips[ci][off..], stride);
            }
        }
    }
    let used = p * 8 - bits as usize;
    let total = (d.len() - 16) * 8;
    assert!(total >= used && total - used < 8, "used {used} of {total}");
    black_box((check, dcsum));
    strips
}

fn quant(b: &[u8], n: usize) -> Vec<[i32; 64]> {
    let mut t = [[1i32; 64]; 4];
    let mut ids = vec![0usize; n];
    let mut p = 2;
    loop {
        let (m, l) = (b[p + 1], (b[p + 2] as usize) << 8 | b[p + 3] as usize);
        let s = &b[p + 4..p + 2 + l];
        if m == 0xDB {
            for c in s.chunks(65) {
                for k in 0..64 {
                    t[(c[0] & 15) as usize][ZZ[k] as usize] = c[1 + k] as i32;
                }
            }
        }
        if m == 0xC0 {
            for (k, c) in s[6..].chunks(3).enumerate() {
                ids[k] = c[2] as usize;
            }
        }
        if m == 0xDA {
            return ids.iter().map(|&i| t[i]).collect();
        }
        p += 2 + l;
    }
}
#[inline(always)]
fn idct<const N: usize>(b: &[i16; 80], q: &[i32; 64], out: &mut [u8], stride: usize) {
    let c = |i: usize| b[i] as i32 * q[i];
    let px = |v: i32| (v + 128).clamp(0, 255) as u8;
    match N {
        1 => out[0] = px((c(0) + 4) >> 3),
        2 => {
            // low 2x2 of the 8x8 DCT; cos(pi/4)*sqrt(2)*cos-weights fold to these constants
            let (a, h, v, d) = (c(0) * 1024, c(1) * 1024, c(8) * 1024, c(9) * 1024);
            let (s, t, u, w) = (a + h, a - h, v + d, v - d);
            out[0] = px((s + u + 4096) >> 13);
            out[1] = px((t + w + 4096) >> 13);
            out[stride] = px((s - u + 4096) >> 13);
            out[stride + 1] = px((t - w + 4096) >> 13);
        }
        _ => {
            // 4x4: C1=cos(pi/8)*sqrt2, C3=sin(pi/8)*sqrt2, 12 bits
            const A: i32 = 5352;
            const B: i32 = 2217;
            let mut t = [[0i32; 4]; 4];
            for x in 0..4 {
                let (p, q_, r, s) = (c(x), c(8 + x), c(16 + x), c(24 + x));
                let (e, f) = ((p + r) << 12, (p - r) << 12);
                let (g, h) = (q_ * A + s * B, q_ * B - s * A);
                t[0][x] = (e + g) >> 9;
                t[1][x] = (f + h) >> 9;
                t[2][x] = (f - h) >> 9;
                t[3][x] = (e - g) >> 9;
            }
            for y in 0..4 {
                let [p, q_, r, s] = t[y];
                let (e, f) = ((p + r) << 12, (p - r) << 12);
                let (g, h) = (q_ * A + s * B, q_ * B - s * A);
                let o = &mut out[y * stride..y * stride + 4];
                let k = |v: i32| px((v + (1 << 17)) >> 18);
                o[0] = k(e + g);
                o[1] = k(f + h);
                o[2] = k(f - h);
                o[3] = k(e - g);
            }
        }
    }
}
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn d3<const N: usize>(b: &[u8]) -> Vec<Vec<u8>> {
    decode3::<3, 11, N>(b)
}
const CHECK: bool = false;
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn d2<const M: u32, const P: u32>(b: &[u8]) -> (u64, usize, i64) {
    decode2::<M, P>(b)
}

fn time(name: &str, mut f: impl FnMut()) {
    std::thread::sleep(std::time::Duration::from_millis(300));
    let mut t: Vec<f64> = (0..9)
        .map(|_| {
            let s = Instant::now();
            f();
            s.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(f64::total_cmp);
    println!("  {name:44} {:.1} ms", t[4]);
}
fn main() {
    for path in std::env::args().skip(1) {
        println!("{path}");
        let data = std::fs::read(&path).unwrap();
        let i = parse(&data);
        time("bulk unstuff alone", || {
            black_box(unstuff(&data[i.data..]));
        });
        time("prototype: entropy decode, plain", || {
            black_box(decode(&data));
        });
        time("prototype: entropy decode, BMI2", || {
            black_box(unsafe { decode_bmi(&data) });
        });
        let want = decode(&data);
        macro_rules! v {
            ($n:expr, $m:expr, $p:expr) => {{
                let g = unsafe { d2::<$m, $p>(&data) };
                assert_eq!((g.0, g.2), (want.0, want.2));
                time($n, || {
                    black_box(unsafe { d2::<$m, $p>(&data) });
                });
            }};
        }
        v!("one symbol, refill every 2", 0, 11);
        v!("one symbol, refill when low", 1, 11);
        v!("pairs 10 bit, always refill", 2, 10);
        v!("pairs 11 bit, always refill", 2, 11);
        v!("pairs 12 bit, always refill", 2, 12);
        v!("pairs 11 bit, refill when low", 3, 11);
        v!("pairs 12 bit, refill when low", 3, 12);
        time("decode at 1/8, streaming", || {
            black_box(unsafe { d3::<1>(&data) });
        });
        time("decode at 1/4, streaming", || {
            black_box(unsafe { d3::<2>(&data) });
        });
        time("decode at 1/2, streaming", || {
            black_box(unsafe { d3::<4>(&data) });
        });
        let (_, n, dc) = decode(&data);
        println!("  ({n} AC coefficients, dc sum {dc})");
        time("zune raw planes (entropy + IDCT)", || {
            let mut d = JpegDecoder::new(ZCursor::new(&data));
            d.decode_headers().unwrap();
            let mut raw = d.raw_output();
            let n = raw.num_components().unwrap();
            let l = raw.layout().unwrap();
            let st: Vec<usize> = l[..n].iter().map(|p| p.stride).collect();
            let mut s: Vec<Vec<u8>> = l[..n]
                .iter()
                .map(|p| vec![0; p.stride * p.vertical_sampling_factor * 8])
                .collect();
            let mut pl: Vec<&mut [u8]> = s.iter_mut().map(Vec::as_mut_slice).collect();
            while let RawImcuRowStatus::RowReady { .. } =
                raw.decode_next_imcu_row(&mut pl, &st).unwrap()
            {}
        });
        if false {
            black_box(libjpeg_turbo_rs::decompress_raw(&data).is_ok());
        }
        //time("libjpeg-turbo-rs raw planes (whole image)", || { black_box(libjpeg_turbo_rs::decompress_raw(&data).unwrap()); });
        if false {
            black_box(libjpeg_turbo_rs::decompress_raw(&data).is_ok());
        }
        //time("libjpeg-turbo-rs RGB", || { black_box(libjpeg_turbo_rs::decompress_to(&data, libjpeg_turbo_rs::PixelFormat::Rgb).unwrap()); });
    }
}
