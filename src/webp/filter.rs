//! Smooths the edges between blocks, as every VP8 decoder has to do in exactly
//! the same way.

/// How to filter a macroblock.
#[derive(Clone, Copy, Default)]
pub(super) struct Strength {
    /// Zero for no filter.
    pub limit: i16,
    pub inner_limit: i16,
    /// More difference than this next to an edge means there is real detail.
    pub detail: i16,
    /// Whether to filter between its 4x4 blocks too.
    pub inside: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// Only looks at two pixels on each side.
    Simple,
    Macroblock,
    Inside,
}

/// The same pixel for all places along an edge. Each operation is a loop of its
/// own, which compilers turn into vector instructions more easily.
#[derive(Clone, Copy)]
struct Lane<const N: usize>([i16; N]);

impl<const N: usize> Lane<N> {
    #[inline(always)]
    fn map(self, f: impl Fn(i16) -> i16) -> Self {
        let mut out = self;
        for v in &mut out.0 {
            *v = f(*v);
        }
        out
    }

    #[inline(always)]
    fn with(self, other: Self, f: impl Fn(i16, i16) -> i16) -> Self {
        let mut out = self;
        for (v, &o) in out.0.iter_mut().zip(&other.0) {
            *v = f(*v, o);
        }
        out
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        self.with(other, |a, b| a + b)
    }

    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        self.with(other, |a, b| a - b)
    }

    #[inline(always)]
    fn apart(self, other: Self) -> Self {
        self.sub(other).map(i16::abs)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        self.with(other, i16::max)
    }

    /// All bits set where it is over `limit`, or none.
    #[inline(always)]
    fn over(self, limit: i16) -> Self {
        self.map(|v| -i16::from(v > limit))
    }

    #[inline(always)]
    fn and(self, mask: Self) -> Self {
        self.with(mask, |a, m| a & m)
    }

    #[inline(always)]
    fn and_not(self, mask: Self) -> Self {
        self.with(mask, |a, m| a & !m)
    }

    #[inline(always)]
    fn clamp(self, low: i16, high: i16) -> Self {
        self.map(|v| v.max(low).min(high))
    }
}

/// Filters `N` places along an edge. `across` steps over it, and `pos` is just
/// after it.
#[inline(always)]
fn edge<const N: usize>(
    pixels: &mut [u8],
    pos: usize,
    (across, along): (usize, usize),
    kind: Kind,
    limit: i16,
    s: &Strength,
) {
    let mut lanes = [Lane([0i16; N]); 8];
    let start = pos - 4 * across;
    if along == 1 {
        for (k, lane) in lanes.iter_mut().enumerate() {
            let from = &pixels[start + k * across..][..N];
            for (v, &p) in lane.0.iter_mut().zip(from) {
                *v = p.into();
            }
        }
    } else {
        for i in 0..N {
            let from = &pixels[start + i * along..][..8];
            for (lane, &p) in lanes.iter_mut().zip(from) {
                lane.0[i] = p.into();
            }
        }
    }
    let [p3, p2, p1, p0, q0, q1, q2, q3] = lanes;
    let (step_p, step_q) = (p1.apart(p0), q1.apart(q0));
    let steep = p0.apart(q0).map(|v| 4 * v).add(p1.apart(q1));
    // Where to leave everything as it is.
    let mut skip = steep.over(2 * limit + 1);
    let steps = step_p.max(step_q);
    if kind != Kind::Simple {
        let rough = steps
            .max(p3.apart(p2))
            .max(p2.apart(p1))
            .max(q3.apart(q2))
            .max(q2.apart(q1));
        skip = skip.with(rough.over(s.inner_limit), |a, b| a | b);
    }
    if skip.0 == [-1; N] {
        return;
    }
    let difference = q0.sub(p0).map(|v| 3 * v);
    let with_outer = difference.add(p1.sub(q1).clamp(-128, 127)).and_not(skip);
    // What to add before the edge and take away after it.
    let near = |a: Lane<N>| {
        (
            a.map(|v| (v + 3) >> 3).clamp(-16, 15),
            a.map(|v| (v + 4) >> 3).clamp(-16, 15),
        )
    };
    let pixel = |v: Lane<N>| v.clamp(0, 255);
    let new = match kind {
        Kind::Simple => {
            let (p_near, q_near) = near(with_outer);
            [p2, p1, pixel(p0.add(p_near)), pixel(q0.sub(q_near)), q1, q2]
        }
        Kind::Macroblock => {
            let detail = steps.over(s.detail);
            let (p_near, q_near) = near(with_outer.and(detail));
            let a = with_outer.clamp(-128, 127).and_not(detail);
            let share = |n: i16| a.map(|v| (n * v + 63) >> 7);
            let (a1, a2, a3) = (share(27), share(18), share(9));
            [
                pixel(p2.add(a3)),
                pixel(p1.add(a2)),
                pixel(p0.add(a1).add(p_near)),
                pixel(q0.sub(a1).sub(q_near)),
                pixel(q1.sub(a2)),
                pixel(q2.sub(a3)),
            ]
        }
        Kind::Inside => {
            let detail = steps.over(s.detail);
            let a = with_outer
                .and(detail)
                .add(difference.and_not(skip).and_not(detail));
            let (p_near, q_near) = near(a);
            // Rounded, and nothing where there is detail.
            let next = q_near.map(|v| (v + 1) >> 1).and_not(detail);
            [
                p2,
                pixel(p1.add(next)),
                pixel(p0.add(p_near)),
                pixel(q0.sub(q_near)),
                pixel(q1.sub(next)),
                q2,
            ]
        }
    };
    if along == 1 {
        for (k, lane) in new.iter().enumerate() {
            let to = &mut pixels[start + (k + 1) * across..][..N];
            for (p, &v) in to.iter_mut().zip(&lane.0) {
                *p = v as u8;
            }
        }
    } else {
        for i in 0..N {
            let to = &mut pixels[start + i * along + 1..][..6];
            for (p, lane) in to.iter_mut().zip(&new) {
                *p = lane.0[i] as u8;
            }
        }
    }
}

/// Filters all edges of the `N` pixels wide block at `pos` of a plane.
#[inline(always)]
pub(super) fn block<const N: usize>(
    pixels: &mut [u8],
    pos: usize,
    stride: usize,
    simple: bool,
    (has_left, has_above): (bool, bool),
    s: &Strength,
) {
    let (outer, inner) = if simple {
        (Kind::Simple, Kind::Simple)
    } else {
        (Kind::Macroblock, Kind::Inside)
    };
    if has_left {
        edge::<N>(pixels, pos, (1, stride), outer, s.limit + 4, s);
    }
    if s.inside {
        for x in (4..N).step_by(4) {
            edge::<N>(pixels, pos + x, (1, stride), inner, s.limit, s);
        }
    }
    if has_above {
        edge::<N>(pixels, pos, (stride, 1), outer, s.limit + 4, s);
    }
    if s.inside {
        for y in (4..N).step_by(4) {
            edge::<N>(pixels, pos + y * stride, (stride, 1), inner, s.limit, s);
        }
    }
}
