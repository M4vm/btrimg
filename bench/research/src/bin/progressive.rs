//! Throwaway: progressive decode keeping only needed coefficients + a non-zero mask per block.
//! Valid files only, not safe for untrusted input.
#![allow(dead_code)]
#[path = "../../../../src/idct.rs"]
mod idct;
use std::{arch::x86_64::*, hint::black_box, time::Instant};
use zune_core::bytestream::ZCursor;
use zune_jpeg::{JpegDecoder, RawImcuRowStatus};
const ZZ: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];
struct Comp {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    wb: usize,
    bw: usize,
    bh: usize,
    mask: Vec<u64>,
    coef: Vec<i16>,
}
struct Out {
    planes: Vec<(Vec<u8>, usize)>,
    mem: usize,
}
struct Bits<'a> {
    d: &'a [u8],
    buf: u64,
    n: u32,
    p: usize,
}
impl Bits<'_> {
    #[inline(always)]
    fn refill(&mut self) {
        let v = u64::from_be(unsafe {
            self.d
                .as_ptr()
                .add(self.p.min(self.d.len() - 8))
                .cast::<u64>()
                .read_unaligned()
        });
        self.buf |= v >> self.n;
        self.p += ((63 - self.n) >> 3) as usize;
        self.n |= 56;
    }
    #[inline(always)]
    fn skip(&mut self, n: u32) {
        self.buf <<= n;
        self.n -= n;
    }
    #[inline(always)]
    fn low(&mut self) {
        if self.n < 32 {
            self.refill()
        }
    }
    /// n <= 32, enough loaded
    #[inline(always)]
    fn take(&mut self, n: u32) -> u64 {
        let v = (self.buf >> 1) >> (63 - n);
        self.skip(n);
        v
    }
    #[inline(always)]
    fn many(&mut self, n: u32) -> u64 {
        if n > 32 {
            self.low();
            let a = self.take(n - 32);
            self.refill();
            a << 32 | self.take(32)
        } else {
            self.low();
            self.take(n)
        }
    }
}
/// 16-bit direct table for simplicity plus an 10-bit front: len | sym<<8
struct Tab {
    f: Vec<u16>,
    s: Vec<u16>,
}
fn tab(c: &[u8], v: &[u8]) -> Tab {
    let mut s = vec![0u16; 65536];
    let (mut code, mut k) = (0usize, 0);
    for l in 1..=16 {
        for _ in 0..c[l - 1] {
            let a = code << (16 - l);
            s[a..a + (1 << (16 - l))].fill(l as u16 | (v[k] as u16) << 8);
            k += 1;
            code += 1;
        }
        code <<= 1;
    }
    Tab {
        f: (0..1024)
            .map(|i| {
                let e = s[i << 6];
                if e & 255 <= 10 {
                    e
                } else {
                    0
                }
            })
            .collect(),
        s,
    }
}
impl Tab {
    #[inline(always)]
    fn get(&self, b: &mut Bits) -> u32 {
        let mut e = unsafe { *self.f.get_unchecked((b.buf >> 54) as usize) };
        if e == 0 {
            e = unsafe { *self.s.get_unchecked((b.buf >> 48) as usize) }
        }
        b.skip((e & 255) as u32);
        (e >> 8) as u32
    }
}
fn unstuff(b: &[u8]) -> (Vec<u8>, usize) {
    let mut out = Vec::with_capacity(1 << 20);
    let mut p = 0;
    loop {
        let n = memchr::memchr(0xFF, &b[p..]).unwrap();
        out.extend_from_slice(&b[p..p + n]);
        p += n;
        if b[p + 1] != 0 {
            break;
        }
        out.push(0xFF);
        p += 2;
    }
    out.extend([0; 16]);
    (out, p)
}
#[inline(always)]
fn ext(v: u64, s: u32) -> i32 {
    let v = v as i32;
    if v < 1 << (s - 1) {
        v - (1 << s) + 1
    } else {
        v
    }
}

#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn ac<const N: usize>(
    b: &mut Bits,
    t: &Tab,
    c: &mut Comp,
    slot: &[u8; 64],
    need: u64,
    ss: u32,
    se: u32,
    ah: u32,
    al: u32,
) {
    let band = (!0u64 << ss) & (!0u64 >> (63 - se));
    let mut eob = 0u32;
    let p1 = 1i16 << al;
    for y in 0..c.bh {
        for x in 0..c.bw {
            let i = y * c.wb + x;
            let m = c.mask.get_unchecked_mut(i);
            let co = c.coef.as_mut_ptr().add(i * N);
            if ah == 0 {
                if eob > 0 {
                    eob -= 1;
                    continue;
                }
                let mut k = ss;
                loop {
                    b.low();
                    let rs = t.get(b);
                    let (r, s) = (rs >> 4, rs & 15);
                    if s == 0 {
                        if r < 15 {
                            eob = (1 << r) - 1 + b.take(r) as u32;
                            break;
                        }
                        k += 16;
                        if k > se {
                            break;
                        }
                        continue;
                    }
                    k += r;
                    let v = ext(b.take(s), s) << al;
                    let k2 = k & 63;
                    *m |= 1 << k2;
                    let sl = *slot.get_unchecked(k2 as usize) as usize;
                    if sl < N {
                        *co.add(sl) = v as i16;
                    }
                    k += 1;
                    if k > se {
                        break;
                    }
                }
            } else {
                let old = *m & band;
                let mut k = ss;
                let fix = |b: &mut Bits, h: u64| {
                    let n = h.count_ones();
                    if n == 0 {
                        return;
                    }
                    let v = b.many(n);
                    if h & need == 0 {
                        return;
                    }
                    let mut set = _pdep_u64((v << (64 - n)).reverse_bits(), h) & need;
                    while set != 0 {
                        let q = co.add(*slot.get_unchecked(set.trailing_zeros() as usize) as usize);
                        *q += if *q >= 0 { p1 } else { -p1 };
                        set &= set - 1;
                    }
                };
                if eob > 0 {
                    eob -= 1;
                    fix(b, old);
                    continue;
                }
                loop {
                    b.low();
                    let rs = t.get(b);
                    let (r, s) = (rs >> 4, rs & 15);
                    let rest = !0u64 << k;
                    if s == 0 && r < 15 {
                        eob = (1 << r) - 1 + b.take(r) as u32;
                        fix(b, old & rest);
                        break;
                    }
                    let neg = s != 0 && b.take(1) == 0;
                    let to = _pdep_u64(1 << r, !old & band & rest).trailing_zeros();
                    fix(b, old & rest & !(u64::MAX.checked_shl(to).unwrap_or(0)));
                    if s != 0 && to < 64 {
                        *m |= 1 << to;
                        let sl = *slot.get_unchecked(to as usize) as usize;
                        if sl < N {
                            *co.add(sl) = if neg { -p1 } else { p1 };
                        }
                    }
                    k = to + 1;
                    if k > se {
                        break;
                    }
                }
            }
        }
    }
}
/// `skip`: leave out the final AC refinement
fn decode<const N: usize>(
    d: &[u8],
    size: usize,
    skip: bool,
    times: &mut Vec<(String, f64)>,
) -> Out {
    let mut slot = [255u8; 64];
    let mut need = 0u64;
    for z in 0..64 {
        let (r, c) = (ZZ[z] as usize / 8, ZZ[z] as usize % 8);
        if r < size && c < size {
            slot[z] = (r * size + c) as u8;
            need |= 1 << z;
        }
    }
    let (mut dc, mut acs): (Vec<Option<Tab>>, Vec<Option<Tab>>) = (
        (0..4).map(|_| None).collect(),
        (0..4).map(|_| None).collect(),
    );
    let mut q = [[1u16; 64]; 4];
    let mut cs: Vec<Comp> = vec![];
    let (mut mx, mut my) = (0, 0);
    let mut p = 2;
    loop {
        let m = d[p + 1];
        if m == 0xD9 {
            break;
        }
        let n = (d[p + 2] as usize) << 8 | d[p + 3] as usize;
        let s = &d[p + 4..p + 2 + n];
        p += 2 + n;
        match m {
            0xDB => {
                for c in s.chunks(65) {
                    for z in 0..64 {
                        q[(c[0] & 15) as usize][ZZ[z] as usize] = c[1 + z] as u16;
                    }
                }
            }
            0xC4 => {
                let mut o = 0;
                while o < s.len() {
                    let id = s[o];
                    let c = &s[o + 1..o + 17];
                    let t: usize = c.iter().map(|&x| x as usize).sum();
                    let tb = tab(c, &s[o + 17..o + 17 + t]);
                    (if id >> 4 == 0 { &mut dc } else { &mut acs })[(id & 15) as usize] = Some(tb);
                    o += 17 + t;
                }
            }
            0xC2 => {
                let (h, w) = (
                    (s[1] as usize) << 8 | s[2] as usize,
                    (s[3] as usize) << 8 | s[4] as usize,
                );
                let f: Vec<_> = s[6..]
                    .chunks(3)
                    .map(|c| {
                        (
                            c[0],
                            (c[1] >> 4) as usize,
                            (c[1] & 15) as usize,
                            c[2] as usize,
                        )
                    })
                    .collect();
                let (hm, vm) = (
                    f.iter().map(|c| c.1).max().unwrap(),
                    f.iter().map(|c| c.2).max().unwrap(),
                );
                mx = w.div_ceil(8 * hm);
                my = h.div_ceil(8 * vm);
                cs = f
                    .iter()
                    .map(|&(id, h_, v, tq)| Comp {
                        id,
                        h: h_,
                        v,
                        tq,
                        wb: mx * h_,
                        bw: (w * h_).div_ceil(hm).div_ceil(8),
                        bh: (h * v).div_ceil(vm).div_ceil(8),
                        mask: vec![0; mx * h_ * my * v],
                        coef: vec![0; mx * h_ * my * v * N],
                    })
                    .collect();
            }
            0xDA => {
                let k = s[0] as usize;
                let (ss, se, ah, al) = (
                    s[1 + 2 * k] as u32,
                    s[2 + 2 * k] as u32,
                    (s[3 + 2 * k] >> 4) as u32,
                    (s[3 + 2 * k] & 15) as u32,
                );
                let st = Instant::now();
                let (u, used) = unstuff(&d[p..]);
                p += used;
                let mut b = Bits {
                    d: &u,
                    buf: 0,
                    n: 0,
                    p: 0,
                };
                let sel: Vec<(usize, usize, usize)> = (0..k)
                    .map(|i| {
                        (
                            cs.iter().position(|c| c.id == s[1 + 2 * i]).unwrap(),
                            (s[2 + 2 * i] >> 4) as usize,
                            (s[2 + 2 * i] & 15) as usize,
                        )
                    })
                    .collect();
                if ss == 0 {
                    let mut pred = [0i32; 4];
                    for r in 0..my {
                        for x in 0..mx {
                            for &(ci, t, _) in &sel {
                                let c = &mut cs[ci];
                                for v in 0..c.v {
                                    for h in 0..c.h {
                                        b.low();
                                        let i = (r * c.v + v) * c.wb + x * c.h + h;
                                        if ah == 0 {
                                            let z = dc[t].as_ref().unwrap().get(&mut b);
                                            if z > 0 {
                                                pred[ci] += ext(b.take(z), z);
                                            }
                                            c.coef[i * N] = (pred[ci] << al) as i16;
                                        } else {
                                            c.coef[i * N] |= (b.take(1) as i16) << al;
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if !(skip && ah == 1) && size > 1 {
                    let (ci, _, t) = sel[0];
                    unsafe {
                        ac::<N>(
                            &mut b,
                            acs[t].as_ref().unwrap(),
                            &mut cs[ci],
                            &slot,
                            need,
                            ss,
                            se,
                            ah,
                            al,
                        )
                    }
                }
                if ss == 0 || size > 1 && !(skip && ah == 1) {
                    let (used, tot) = (b.p * 8 - b.n as usize, (u.len() - 16) * 8);
                    assert!(
                        tot >= used && tot - used < 8,
                        "scan {ss}-{se} {ah}->{al}: {used} of {tot}"
                    );
                }
                times.push((
                    format!("{k} comp {ss}-{se} {ah}->{al} {} KB", used / 1024),
                    st.elapsed().as_secs_f64() * 1e3,
                ));
            }
            _ => {}
        }
    }
    let st = Instant::now();
    let mem = cs.iter().map(|c| c.mask.len() * 8 + c.coef.len() * 2).sum();
    let planes = cs
        .iter()
        .map(|c| {
            let stride = c.wb * size;
            let mut o = vec![0u8; stride * c.v * size];
            let rows = c.mask.len() / c.wb;
            let keep = size == 8 || KEEP.load(std::sync::atomic::Ordering::Relaxed);
            let mut all = vec![];
            for r in 0..rows {
                let base = r % c.v * size * stride;
                unsafe { row::<N>(c, &q[c.tq], r, size, &mut o[base..], stride) }
                if r % c.v == c.v - 1 {
                    if keep {
                        all.extend_from_slice(&o)
                    } else {
                        black_box(&o);
                    }
                }
            }
            (all, stride)
        })
        .collect();
    times.push(("inverse transform".into(), st.elapsed().as_secs_f64() * 1e3));
    Out { planes, mem }
}
static KEEP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn row<const N: usize>(
    c: &Comp,
    q: &[u16; 64],
    r: usize,
    size: usize,
    o: &mut [u8],
    stride: usize,
) {
    for x in 0..c.wb {
        let i = r * c.wb + x;
        let co = &c.coef[i * N..i * N + N];
        let last = 63 - (c.mask[i] | 1).leading_zeros() as usize;
        let mut b = [0i16; 64];
        for y in 0..size {
            b[y * 8..y * 8 + size].copy_from_slice(&co[y * size..y * size + size]);
        }
        idct::idct::<true>(&b, q, last, size, &mut o[x * size..], stride);
    }
}
fn main() {
    for f in std::env::args().skip(1) {
        let d = std::fs::read(&f).unwrap();
        println!("== {f}");
        // correctness against zune
        let t = Instant::now();
        let mut z = JpegDecoder::new(ZCursor::new(&d));
        z.decode_headers().unwrap();
        let mut raw = z.raw_output();
        let n = raw.num_components().unwrap();
        let l = raw.layout().unwrap();
        let st: Vec<usize> = l[..n].iter().map(|p| p.stride).collect();
        let mut s: Vec<Vec<u8>> = l[..n]
            .iter()
            .map(|p| vec![0; p.stride * p.vertical_sampling_factor * 8])
            .collect();
        let mut zp: Vec<Vec<u8>> = vec![vec![]; n];
        loop {
            let mut pl: Vec<&mut [u8]> = s.iter_mut().map(|v| &mut v[..]).collect();
            let RawImcuRowStatus::RowReady { rows_written } =
                raw.decode_next_imcu_row(&mut pl, &st).unwrap()
            else {
                break;
            };
            for i in 0..n {
                zp[i].extend_from_slice(&s[i][..rows_written[i] * st[i]]);
            }
        }
        println!("zune {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        let full = decode::<64>(&d, 8, false, &mut vec![]);
        let mut worst = 0;
        for i in 0..n {
            let (o, w) = &full.planes[i];
            for y in 0..l[i].height {
                for x in 0..l[i].width {
                    worst = worst.max(o[y * w + x].abs_diff(zp[i][y * st[i] + x]));
                }
            }
        }
        println!("largest difference from zune at full size: {worst}");
        macro_rules! t {
            ($n:literal, $s:literal, $k:expr) => {{
                let mut best: Option<(f64, Vec<(String, f64)>, usize)> = None;
                let mut v = vec![];
                for _ in 0..7 {
                    let mut tt = vec![];
                    let s = Instant::now();
                    let o = decode::<$n>(&d, $s, $k, &mut tt);
                    let e = s.elapsed().as_secs_f64() * 1e3;
                    v.push(e);
                    if best.as_ref().is_none_or(|b| e < b.0) {
                        best = Some((e, tt, o.mem));
                    }
                }
                v.sort_by(f64::total_cmp);
                let b = best.unwrap();
                println!(
                    "{}/8 size{}: median {:.0} ms, {} MB",
                    $s,
                    if $k { ", last refinement left out" } else { "" },
                    v[3],
                    b.2 >> 20
                );
                if !$k && ($s == 8 || $s == 2) {
                    for (n, t) in b.1 {
                        println!("     {t:6.1} ms  {n}");
                    }
                }
            }};
        }
        t!(64, 8, false);
        t!(16, 4, false);
        t!(4, 2, false);
        t!(1, 1, false);
        t!(4, 2, true);
        t!(1, 1, true);
        KEEP.store(true, std::sync::atomic::Ordering::Relaxed);
        let a = decode::<4>(&d, 2, false, &mut vec![]);
        let b = decode::<4>(&d, 2, true, &mut vec![]);
        KEEP.store(false, std::sync::atomic::Ordering::Relaxed);
        for i in 0..n {
            let e: f64 = a.planes[i]
                .0
                .iter()
                .zip(&b.planes[i].0)
                .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
                .sum();
            println!(
                "quality without the last refinement, 1/4 size, plane {i}: {:.1} dB",
                10.0 * (65025.0 * a.planes[i].0.len() as f64 / e).log10()
            );
        }
    }
}
